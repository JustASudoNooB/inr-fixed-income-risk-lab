"""Tests for the portfolio module.

Property-based tests focusing on aggregation correctness, persistence
round-trips, and the relationship between face-value and market-value weights.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.curve import NSSParams
from src.db import get_connection
from src.pricing import FixedCouponBond, price_bond
from src.portfolio import (
    Holding,
    Portfolio,
    define_default_portfolio,
    define_barbell_portfolio,
    load_portfolio,
    save_portfolio,
)


def _flat_curve(yield_pct: float) -> NSSParams:
    """Build a flat NSS curve at the given yield (in %)."""
    return NSSParams(
        beta0=yield_pct, beta1=0.0, beta2=0.0, beta3=0.0,
        lam1=1.5, lam2=6.0,
        obs_date=date(2024, 1, 1),
        rmse_bps=0.0, max_resid_bps=0.0, n_tenors_used=11, fit_status="OK",
    )


def _simple_portfolio() -> Portfolio:
    """A two-holding portfolio for testing aggregation arithmetic."""
    return Portfolio(
        name="TEST_PORTFOLIO",
        holdings=[
            Holding(
                instrument_id="BOND_A",
                bond=FixedCouponBond(coupon_pct=7.0, maturity_years=5.0),
                notional_inr=50_00_00_000,  # ₹50 Cr face
                weight_target_pct=50.0,
            ),
            Holding(
                instrument_id="BOND_B",
                bond=FixedCouponBond(coupon_pct=7.0, maturity_years=10.0),
                notional_inr=50_00_00_000,  # ₹50 Cr face
                weight_target_pct=50.0,
            ),
        ],
    )


# =====================================================================
# Aggregation tests
# =====================================================================

def test_portfolio_mv_equals_sum_of_holdings():
    """Portfolio market value must equal the sum of individual holding MVs."""
    portfolio = _simple_portfolio()
    curve = _flat_curve(7.0)
    total_mv = portfolio.market_value(curve)
    individual_sum = sum(h.market_value(curve) for h in portfolio.holdings)
    assert abs(total_mv - individual_sum) < 1e-6


def test_portfolio_mv_close_to_face_when_coupons_near_yield():
    """When all bonds have coupon ≈ curve yield, MV should be close to face.

    Note: with continuous compounding, "coupon = continuously-compounded zero
    rate" is NOT the par condition (the continuous-equivalent semi-annual rate
    of 7% c.c. is actually 7.12% s.a.). So a 7% semi-annual bond at a 7% c.c.
    zero rate trades ~70 bps of price below par. This test just confirms the
    portfolio MV is in the right ballpark — the precise par-bond test lives in
    test_pricing.py where it belongs.
    """
    portfolio = _simple_portfolio()  # 7% s.a. coupons
    curve = _flat_curve(7.0)         # 7% c.c. flat curve
    total_mv = portfolio.market_value(curve)
    total_face = portfolio.total_face_notional
    # Within 1% — captures the right ballpark without being misleading.
    rel_diff = abs(total_mv - total_face) / total_face
    assert rel_diff < 0.01


def test_face_weights_sum_to_100():
    """Face-value weights across all holdings must sum to 100%."""
    portfolio = _simple_portfolio()
    curve = _flat_curve(7.0)
    df = portfolio.holdings_with_pv(curve)
    assert abs(df["face_weight_pct"].sum() - 100.0) < 1e-6


def test_mv_weights_sum_to_100():
    """Market-value weights across all holdings must sum to 100%."""
    portfolio = _simple_portfolio()
    curve = _flat_curve(7.0)
    df = portfolio.holdings_with_pv(curve)
    assert abs(df["mv_weight_pct"].sum() - 100.0) < 1e-6


def test_premium_bonds_have_higher_mv_than_face_weight():
    """A bond trading at a premium has mv_weight > face_weight, all else equal."""
    # Build a portfolio where one bond is at premium and one is at discount.
    portfolio = Portfolio(
        name="MIXED",
        holdings=[
            Holding(
                instrument_id="PREMIUM_BOND",
                bond=FixedCouponBond(coupon_pct=9.0, maturity_years=10.0),
                notional_inr=50_00_00_000,
                weight_target_pct=50.0,
            ),
            Holding(
                instrument_id="DISCOUNT_BOND",
                bond=FixedCouponBond(coupon_pct=5.0, maturity_years=10.0),
                notional_inr=50_00_00_000,
                weight_target_pct=50.0,
            ),
        ],
    )
    curve = _flat_curve(7.0)
    df = portfolio.holdings_with_pv(curve)

    premium = df[df["instrument_id"] == "PREMIUM_BOND"].iloc[0]
    discount = df[df["instrument_id"] == "DISCOUNT_BOND"].iloc[0]

    # Premium bond: dirty price > 100, so mv weight > face weight.
    assert premium["dirty_price"] > 100
    assert premium["mv_weight_pct"] > premium["face_weight_pct"]
    # Discount bond: dirty price < 100, so mv weight < face weight.
    assert discount["dirty_price"] < 100
    assert discount["mv_weight_pct"] < discount["face_weight_pct"]


# =====================================================================
# Persistence tests
# =====================================================================

def test_save_and_load_roundtrip(tmp_path, monkeypatch):
    """Saving and reloading a portfolio must preserve all fields."""
    # Use a temporary DB so we don't pollute the real one.
    test_db = tmp_path / "test.db"
    monkeypatch.setattr("src.db.DB_PATH", test_db)

    original = _simple_portfolio()
    save_portfolio(original)

    loaded = load_portfolio(original.name)
    assert loaded.name == original.name
    assert len(loaded.holdings) == len(original.holdings)

    for h_orig, h_loaded in zip(original.holdings, loaded.holdings):
        assert h_loaded.instrument_id == h_orig.instrument_id
        assert h_loaded.bond.coupon_pct == h_orig.bond.coupon_pct
        assert h_loaded.bond.maturity_years == h_orig.bond.maturity_years
        assert h_loaded.notional_inr == h_orig.notional_inr
        assert h_loaded.weight_target_pct == h_orig.weight_target_pct


def test_save_is_idempotent(tmp_path, monkeypatch):
    """Saving the same portfolio twice should not duplicate holdings."""
    test_db = tmp_path / "test.db"
    monkeypatch.setattr("src.db.DB_PATH", test_db)

    portfolio = _simple_portfolio()
    save_portfolio(portfolio)
    save_portfolio(portfolio)  # save again

    loaded = load_portfolio(portfolio.name)
    assert len(loaded.holdings) == 2  # not 4


def test_save_overwrites_existing(tmp_path, monkeypatch):
    """Saving a portfolio with new holdings should replace the old ones."""
    test_db = tmp_path / "test.db"
    monkeypatch.setattr("src.db.DB_PATH", test_db)

    p1 = _simple_portfolio()
    save_portfolio(p1)

    # Now save a portfolio with the same name but only one holding.
    p2 = Portfolio(
        name="TEST_PORTFOLIO",
        holdings=[
            Holding(
                instrument_id="BOND_C",
                bond=FixedCouponBond(coupon_pct=8.0, maturity_years=7.0),
                notional_inr=100_00_00_000,
                weight_target_pct=100.0,
            ),
        ],
    )
    save_portfolio(p2)

    loaded = load_portfolio("TEST_PORTFOLIO")
    assert len(loaded.holdings) == 1
    assert loaded.holdings[0].instrument_id == "BOND_C"


def test_load_nonexistent_portfolio_raises():
    """Trying to load a portfolio that doesn't exist must raise."""
    with pytest.raises(ValueError, match="No portfolio named"):
        load_portfolio("DOES_NOT_EXIST")


# =====================================================================
# Default portfolios
# =====================================================================

def test_default_portfolio_weights_match_spec():
    """The default ₹100 Cr portfolio must have weights 25/35/20/20."""
    portfolio = define_default_portfolio()
    weights = [h.weight_target_pct for h in portfolio.holdings]
    assert weights == [25.0, 35.0, 20.0, 20.0]
    assert sum(weights) == 100.0


def test_default_portfolio_total_notional():
    """The default portfolio totals to ₹100 Cr."""
    portfolio = define_default_portfolio()
    assert portfolio.total_face_notional == 100_00_00_000


def test_default_portfolio_long_duration_tilt():
    """The default portfolio has 40% in 15Y+30Y (long duration tilt)."""
    portfolio = define_default_portfolio()
    long_weight = sum(
        h.weight_target_pct for h in portfolio.holdings
        if h.bond.maturity_years >= 15.0
    )
    assert long_weight == 40.0


def test_barbell_portfolio_has_short_and_long_concentration():
    """The barbell should have most weight in short (2Y) and long (30Y), light belly."""
    portfolio = define_barbell_portfolio()
    short_weight = sum(
        h.weight_target_pct for h in portfolio.holdings
        if h.bond.maturity_years <= 5.0
    )
    long_weight = sum(
        h.weight_target_pct for h in portfolio.holdings
        if h.bond.maturity_years >= 20.0
    )
    assert short_weight >= 30.0  # significant short end
    assert long_weight >= 50.0   # significant long end


def test_summary_weighted_avgs_are_consistent():
    """Weighted average maturity should be a weighted sum of tenors."""
    portfolio = define_default_portfolio()
    curve = _flat_curve(6.5)
    summary = portfolio.summary(curve)
    df = portfolio.holdings_with_pv(curve)

    # Recompute manually using market-value weights.
    expected_avg_mat = (df["tenor_years"] * df["mv_weight_pct"]).sum() / 100.0
    assert abs(summary["weighted_avg_maturity_years"] - expected_avg_mat) < 1e-6
