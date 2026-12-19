"""Tests for the rate-risk and KRD module.

The most important test in this file is test_krd_sum_check — if it fails,
the KRD bump implementation is wrong and every downstream stress/hedge result
is broken.

Other tests check:
  - Triangular bump shape: full magnitude at center, linear falloff, zero
    outside the support region.
  - PV01 sign convention: positive for long bond positions.
  - Modified duration matches Macaulay duration under continuous compounding.
  - Convexity is strictly positive for fixed-coupon bonds.
  - Portfolio-level aggregation is consistent with holding-level sums.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.curve import NSSParams
from src.pricing import FixedCouponBond
from src.risk import (
    KEY_TENORS,
    bond_convexity,
    bond_krd_profile,
    bond_modified_duration,
    bond_pv01,
    cashflow_krd_money,
    cashflow_krd_profile,
    cashflow_modified_duration,
    cashflow_pv01,
    key_rate_triangular_bump,
    krd_sum_check,
    net_krd_money,
    parallel_shifted_rates,
    portfolio_krd_money,
    portfolio_krd_profile,
    portfolio_modified_duration,
    portfolio_pv01,
)


def _flat_curve(yield_pct: float) -> NSSParams:
    return NSSParams(
        beta0=yield_pct, beta1=0.0, beta2=0.0, beta3=0.0,
        lam1=1.5, lam2=6.0,
        obs_date=date(2024, 1, 1),
        rmse_bps=0.0, max_resid_bps=0.0, n_tenors_used=11, fit_status="OK",
    )


# =====================================================================
# Triangular bump shape
# =====================================================================

def test_triangular_bump_full_at_center():
    """At tau = key_tenor, the bump must equal shift_bps/100."""
    bump = key_rate_triangular_bump(np.array([10.0]), key_tenor=10.0, shift_bps=100)
    assert abs(bump[0] - 1.0) < 1e-10  # 100 bps = 1.0%


def test_triangular_bump_zero_outside_support():
    """At adjacent key tenors and beyond, the bump must be zero."""
    # KRD bump at 10Y. Adjacent keys are 7Y and 15Y.
    bump = key_rate_triangular_bump(
        np.array([7.0, 15.0, 5.0, 2.0]),
        key_tenor=10.0, shift_bps=100,
    )
    assert np.allclose(bump, 0)


def test_triangular_bump_linear_interpolation():
    """At the midpoint between key_tenor and an adjacent key, the bump is half."""
    # 10Y center, 7Y is the left neighbor. Midpoint at 8.5Y should be 50%.
    bump = key_rate_triangular_bump(np.array([8.5]), key_tenor=10.0, shift_bps=100)
    expected = 0.5  # 50bps = 0.5%
    assert abs(bump[0] - expected) < 1e-10


def test_triangular_bump_first_tenor_flat_left():
    """At the shortest key tenor (2Y), the bump extends flat to the left."""
    bump = key_rate_triangular_bump(
        np.array([0.5, 1.0, 1.5, 2.0]),
        key_tenor=2.0, shift_bps=100,
    )
    # All four (including 2Y itself) should be at full magnitude.
    assert np.allclose(bump, 1.0)


def test_triangular_bump_last_tenor_flat_right():
    """At the longest key tenor (30Y), the bump extends flat to the right."""
    bump = key_rate_triangular_bump(
        np.array([30.0, 35.0, 50.0]),
        key_tenor=30.0, shift_bps=100,
    )
    assert np.allclose(bump, 1.0)


def test_triangular_bump_rejects_non_key_tenor():
    """Calling with a key_tenor not in the set must raise."""
    with pytest.raises(ValueError, match="not in key_tenor_set"):
        key_rate_triangular_bump(np.array([5.0]), key_tenor=8.5, shift_bps=100)


# =====================================================================
# Parallel-shift sensitivities
# =====================================================================

def test_pv01_sign_for_long_bond():
    """Positive PV01 for a long bond position (PV rises when yields fall)."""
    bond = FixedCouponBond(coupon_pct=7.0, maturity_years=10.0)
    curve = _flat_curve(7.0)
    pv01 = bond_pv01(bond, curve, notional_inr=1e7)  # ₹1 Cr notional
    assert pv01 > 0, f"Long bond PV01 should be positive, got {pv01}"


def test_pv01_scales_with_notional():
    """PV01 on ₹10 Cr should be 10x PV01 on ₹1 Cr."""
    bond = FixedCouponBond(coupon_pct=7.0, maturity_years=10.0)
    curve = _flat_curve(7.0)
    pv01_1cr = bond_pv01(bond, curve, notional_inr=1e7)
    pv01_10cr = bond_pv01(bond, curve, notional_inr=1e8)
    assert abs(pv01_10cr / pv01_1cr - 10.0) < 0.001


def test_modified_duration_in_sensible_range():
    """10Y semi-annual bond at 7% has Macaulay duration around 7-7.5 years.
    Under continuous compounding modified = Macaulay."""
    bond = FixedCouponBond(coupon_pct=7.0, maturity_years=10.0)
    curve = _flat_curve(7.0)
    mod_dur = bond_modified_duration(bond, curve)
    assert 6.5 < mod_dur < 7.5, f"10Y 7% bond mod duration {mod_dur} outside expected range"


def test_modified_duration_grows_with_maturity():
    """Longer bond -> higher modified duration."""
    curve = _flat_curve(7.0)
    durations = []
    for mat in [2.0, 5.0, 10.0, 20.0, 30.0]:
        bond = FixedCouponBond(coupon_pct=7.0, maturity_years=mat)
        durations.append(bond_modified_duration(bond, curve))
    # Strictly increasing
    assert durations == sorted(durations)


def test_convexity_positive_for_fixed_coupon():
    """A fixed-coupon bond must have positive convexity."""
    bond = FixedCouponBond(coupon_pct=7.0, maturity_years=10.0)
    curve = _flat_curve(7.0)
    conv = bond_convexity(bond, curve)
    assert conv > 0, f"Convexity must be > 0 for fixed-coupon bond, got {conv}"


# =====================================================================
# THE CRITICAL TEST: KRD sum check
# =====================================================================

def test_krd_sum_check_for_single_bond():
    """Sum of KRDs across all key tenors must equal modified duration to <2%.

    If this fails, the KRD bump methodology is broken.
    """
    bond = FixedCouponBond(coupon_pct=7.0, maturity_years=10.0)
    curve = _flat_curve(7.0)
    krds = bond_krd_profile(bond, curve)
    mod_dur = bond_modified_duration(bond, curve)
    passed, rel_err = krd_sum_check(krds, mod_dur, tolerance=0.02)
    assert passed, f"KRD sum check failed: sum={sum(krds.values()):.4f}, mod_dur={mod_dur:.4f}, rel_err={rel_err*100:.2f}%"


def test_krd_sum_check_holds_across_maturities():
    """The sum-check should hold for any reasonable bond on any reasonable curve."""
    curve = _flat_curve(6.5)
    for mat in [2.0, 5.0, 10.0, 15.0, 30.0]:
        for coupon in [5.0, 7.0, 9.0]:
            bond = FixedCouponBond(coupon_pct=coupon, maturity_years=mat)
            krds = bond_krd_profile(bond, curve)
            mod_dur = bond_modified_duration(bond, curve)
            passed, rel_err = krd_sum_check(krds, mod_dur, tolerance=0.02)
            assert passed, (
                f"KRD sum check failed for coupon={coupon}, mat={mat}: "
                f"sum={sum(krds.values()):.4f}, mod_dur={mod_dur:.4f}, "
                f"rel_err={rel_err*100:.2f}%"
            )


def test_krd_concentration_at_maturity_tenor():
    """A bond's KRD should be largest at the key tenor closest to its maturity."""
    bond = FixedCouponBond(coupon_pct=7.0, maturity_years=10.0)
    curve = _flat_curve(7.0)
    krds = bond_krd_profile(bond, curve)
    # The 10Y key should have the highest KRD for a 10Y bond.
    max_tenor = max(krds, key=krds.get)
    assert max_tenor == 10.0, (
        f"10Y bond max KRD should be at 10Y, got at {max_tenor}; profile={krds}"
    )


# =====================================================================
# Portfolio aggregation
# =====================================================================

def test_portfolio_pv01_is_sum_of_holdings():
    """Portfolio PV01 must equal the sum of holding PV01s."""
    from src.portfolio import define_default_portfolio
    portfolio = define_default_portfolio()
    curve = _flat_curve(6.5)
    total_pv01 = portfolio_pv01(portfolio, curve)
    sum_pv01 = sum(bond_pv01(h.bond, curve, h.notional_inr) for h in portfolio.holdings)
    assert abs(total_pv01 - sum_pv01) < 1e-3


def test_portfolio_modified_duration_mv_weighted():
    """Portfolio modified duration is the MV-weighted average of holding durations."""
    from src.portfolio import define_default_portfolio
    portfolio = define_default_portfolio()
    curve = _flat_curve(6.5)
    port_dur = portfolio_modified_duration(portfolio, curve)
    # Recompute by hand: sum(D_i * MV_i) / sum(MV_i)
    total_mv = 0.0
    weighted = 0.0
    for h in portfolio.holdings:
        d = bond_modified_duration(h.bond, curve)
        mv = h.market_value(curve)
        weighted += d * mv
        total_mv += mv
    expected = weighted / total_mv
    assert abs(port_dur - expected) < 1e-6


def test_portfolio_krd_sum_equals_portfolio_duration():
    """Portfolio KRD sum must equal portfolio modified duration."""
    from src.portfolio import define_default_portfolio
    portfolio = define_default_portfolio()
    curve = _flat_curve(6.5)
    krds = portfolio_krd_profile(portfolio, curve)
    mod_dur = portfolio_modified_duration(portfolio, curve)
    passed, rel_err = krd_sum_check(krds, mod_dur, tolerance=0.02)
    assert passed, f"Portfolio KRD sum check failed: rel_err={rel_err*100:.2f}%"


def test_portfolio_money_krd_sum_equals_total_pv01():
    """Sum of money KRDs (per bp) must equal total PV01 (per bp)."""
    from src.portfolio import define_default_portfolio
    portfolio = define_default_portfolio()
    curve = _flat_curve(6.5)
    krd_money = portfolio_krd_money(portfolio, curve)
    pv01 = portfolio_pv01(portfolio, curve)
    krd_sum = sum(krd_money.values())
    rel_err = abs(krd_sum - pv01) / abs(pv01)
    assert rel_err < 0.02, (
        f"Money KRD sum mismatch with PV01: sum={krd_sum:.0f}, pv01={pv01:.0f}, "
        f"rel_err={rel_err*100:.2f}%"
    )


# =====================================================================
# Liability and net (A - L)
# =====================================================================

def test_liability_krd_sum_equals_liability_duration():
    """Same property must hold for liability cashflows."""
    from src.liabilities import (
        define_default_liabilities, load_liability_cashflows,
        DEFAULT_LIABILITY_SPEC,
    )
    define_default_liabilities()
    times, amounts = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)
    curve = _flat_curve(6.5)
    krds = cashflow_krd_profile(times, amounts, curve)
    mod_dur = cashflow_modified_duration(times, amounts, curve)
    passed, rel_err = krd_sum_check(krds, mod_dur, tolerance=0.02)
    assert passed, f"Liability KRD sum check failed: rel_err={rel_err*100:.2f}%"


def test_net_money_krd_sign_pattern():
    """For our default setup (D_A < D_L), net money KRDs should be:
       - POSITIVE at short tenors (assets dominate),
       - NEGATIVE at long tenors (liabilities dominate)."""
    from src.portfolio import define_default_portfolio
    from src.liabilities import (
        define_default_liabilities, load_liability_cashflows,
        DEFAULT_LIABILITY_SPEC,
    )
    portfolio = define_default_portfolio()
    define_default_liabilities()
    times, amounts = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)
    curve = _flat_curve(6.5)
    net = net_krd_money(portfolio, times, amounts, curve)
    # 2Y net should be positive, 30Y should be negative.
    assert net[2.0] > 0, f"2Y net money KRD should be positive, got {net[2.0]}"
    assert net[30.0] < 0, f"30Y net money KRD should be negative, got {net[30.0]}"


def test_parallel_shift_function():
    """Parallel shift applies uniformly across all tenors."""
    curve = _flat_curve(6.5)
    tenors = np.array([0.5, 5.0, 10.0, 30.0])
    base = parallel_shifted_rates(curve, 0, tenors)
    shifted = parallel_shifted_rates(curve, 100, tenors)  # +100bps
    diff = shifted - base
    assert np.allclose(diff, 1.0)  # +1% everywhere
