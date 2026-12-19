"""Tests for key-rate convexity.

The test that carries the module is test_ladder_residual_is_explained_by_convexity:
it checks that an independent second-order calculation reproduces the residual
left by the first-order hedge. If that holds, the hedge really is first-order
neutral and the leftover really is curvature.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.convexity import (
    cashflow_convexity,
    cashflow_key_rate_convexity,
    cashflow_key_rate_convexity_money,
    convexity_cross_term,
    convexity_pnl,
    net_key_rate_convexity_money,
    portfolio_key_rate_convexity_money,
)
from src.curve import NSSParams
from src.pricing import FixedCouponBond, generate_cashflows
from src.risk import KEY_TENORS


def _flat_curve(y: float) -> NSSParams:
    return NSSParams(
        beta0=y, beta1=0.0, beta2=0.0, beta3=0.0, lam1=1.5, lam2=6.0,
        obs_date=date(2024, 1, 1), rmse_bps=0.0, max_resid_bps=0.0,
        n_tenors_used=11, fit_status="OK",
    )


@pytest.fixture(scope="module")
def world():
    from src.portfolio import define_default_portfolio
    from src.liabilities import (
        define_default_liabilities, load_liability_cashflows, DEFAULT_LIABILITY_SPEC,
    )
    curve = _flat_curve(6.5)
    portfolio = define_default_portfolio()
    define_default_liabilities(reference_curve=curve)
    lt, la = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)
    return portfolio, lt, la, curve


# =====================================================================
# Basic properties
# =====================================================================

def test_convexity_positive_for_fixed_cashflows():
    """Any stream of fixed positive cash flows has positive convexity."""
    curve = _flat_curve(6.5)
    times, amounts = generate_cashflows(FixedCouponBond(coupon_pct=7.0, maturity_years=10.0))
    assert cashflow_convexity(times, amounts, curve) > 0


def test_convexity_rises_with_maturity():
    """Convexity grows roughly with the square of time, so longer means more."""
    curve = _flat_curve(6.5)
    vals = []
    for mat in (2.0, 5.0, 10.0, 20.0, 30.0):
        t, a = generate_cashflows(FixedCouponBond(coupon_pct=7.0, maturity_years=mat))
        vals.append(cashflow_convexity(t, a, curve))
    assert vals == sorted(vals)


def test_key_rate_convexity_peaks_near_maturity():
    """A 10Y bond should carry most of its curvature in the 10Y bucket."""
    curve = _flat_curve(6.5)
    t, a = generate_cashflows(FixedCouponBond(coupon_pct=7.0, maturity_years=10.0))
    krc = cashflow_key_rate_convexity(t, a, curve)
    assert max(krc, key=krc.get) == 10.0


def test_money_convexity_scales_with_size():
    """Doubling the cash flows doubles money convexity, leaving the ratio alone.

    Tenors beyond the bond's maturity are skipped: their triangular bumps never
    touch its cash flows, so the convexity there is exactly zero.
    """
    curve = _flat_curve(6.5)
    t, a = generate_cashflows(FixedCouponBond(coupon_pct=7.0, maturity_years=10.0))
    one = cashflow_key_rate_convexity_money(t, a, curve)
    two = cashflow_key_rate_convexity_money(t, a * 2, curve)
    compared = 0
    for k in KEY_TENORS:
        if abs(one[k]) < 1e-6:
            continue
        assert abs(two[k] / one[k] - 2.0) < 1e-6
        compared += 1
    assert compared >= 3, "expected several tenors with non-zero convexity"


def test_convexity_is_zero_beyond_maturity():
    """A 10Y bond carries no curvature in the 30Y bucket."""
    curve = _flat_curve(6.5)
    t, a = generate_cashflows(FixedCouponBond(coupon_pct=7.0, maturity_years=10.0))
    krc = cashflow_key_rate_convexity_money(t, a, curve)
    assert abs(krc[30.0]) < 1e-6


def test_convexity_pnl_is_quadratic_in_the_shock():
    """Doubling the shock quadruples the second-order P&L."""
    c = 1e10
    assert abs(convexity_pnl(c, 200) / convexity_pnl(c, 100) - 4.0) < 1e-9


def test_convexity_pnl_sign_follows_exposure():
    """Positive convexity gains under a shock of either sign; negative loses."""
    assert convexity_pnl(+1e10, 100) > 0
    assert convexity_pnl(-1e10, 100) < 0
    assert convexity_pnl(-1e10, 100) == convexity_pnl(-1e10, -100)


# =====================================================================
# Book level
# =====================================================================

def test_liability_more_convex_than_assets_at_long_end(world):
    """Net convexity should be negative where the annuity payments sit."""
    portfolio, lt, la, curve = world
    net = net_key_rate_convexity_money(portfolio, lt, la, curve)
    assert net[15.0] < 0
    assert net[30.0] < 0


def test_asset_convexity_all_positive(world):
    """A long-only bond book cannot have negative convexity at any tenor."""
    portfolio, _, _, curve = world
    krc = portfolio_key_rate_convexity_money(portfolio, curve)
    assert all(v > 0 for v in krc.values())


def test_key_rate_convexities_do_not_sum_to_total(world):
    """Documented limitation: the diagonal misses the cross-partials.

    Unlike key-rate durations, which sum to modified duration exactly, key-rate
    convexities fall short of total convexity. This test pins the behaviour so
    nobody later 'fixes' it into a false identity.
    """
    _, lt, la, curve = world
    x = convexity_cross_term(lt, la, curve)
    assert x["cross_term"] > 0
    assert 0.1 < x["cross_term_share"] < 0.6


# =====================================================================
# The point of the module
# =====================================================================

def test_ladder_residual_is_explained_by_convexity(world):
    """After a first-order hedge, what remains should be second-order.

    Two independent routes to the same number:
      1. full revaluation of the hedged book under a parallel 100bp shock
      2. 0.5 * C * dy^2 from the convexity of book plus hedge

    They should agree closely, and the up and down residuals should be nearly
    equal, because convexity is symmetric while a first-order gap is not.
    """
    from src.hedge import swap_value
    from src.ladder import size_krd_matched_ladder, run_ladder_stress
    from src.risk import portfolio_pv01, cashflow_pv01
    from src.stress import build_scenario_suite, SCENARIO_TENORS
    from src.convexity import _pv_base

    portfolio, lt, la, curve = world
    ladder = size_krd_matched_ladder(portfolio, lt, la, curve)
    df = run_ladder_stress(portfolio, lt, la, curve, build_scenario_suite(), ladder)

    up = df[df.scenario_id == "PARALLEL_UP_100"].iloc[0]["net_pnl_hedged"]
    dn = df[df.scenario_id == "PARALLEL_DN_100"].iloc[0]["net_pnl_hedged"]

    # Symmetry: convexity hits both directions the same way.
    assert abs(up - dn) < 0.15e7, (
        f"Residual is antisymmetric ({up/1e7:+.3f} vs {dn/1e7:+.3f}), which points "
        "to a leftover first-order exposure rather than convexity"
    )

    # Magnitude: predict it from convexity alone.
    bump = 25.0
    dy = bump / 10000.0

    def money_conv(times, amounts):
        return cashflow_convexity(times, amounts, curve, bump) * _pv_base(times, amounts, curve)

    total = 0.0
    for h in portfolio.holdings:
        t, a = generate_cashflows(h.bond)
        total += money_conv(t, a * (h.notional_inr / h.bond.face_value))
    total -= money_conv(lt, la)

    for s in ladder.swaps:
        v0 = swap_value(s, curve, None)
        u = swap_value(s, curve, {float(t): bump for t in SCENARIO_TENORS})
        d = swap_value(s, curve, {float(t): -bump for t in SCENARIO_TENORS})
        total += (u + d - 2 * v0) / dy ** 2

    predicted = convexity_pnl(total, 100.0)
    assert abs(predicted - up) < 0.15e7, (
        f"Convexity predicts {predicted/1e7:+.3f} Cr but revaluation gives {up/1e7:+.3f} Cr"
    )
