"""Tests for the hedge overlay module.

Property-based tests:
  1. Par swap rate makes swap value ~zero at inception.
  2. Receiver swap has positive PV01 (gains on rate fall); payer negative.
  3. Hedge sizing drives net PV01 to ~zero.
  4. Hedge collapses parallel-scenario P&L but leaves non-parallel residual.
  5. Hedge effectiveness is high (parallel-dominated) but < 100% (basis risk).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.curve import NSSParams
from src.hedge import (
    OISSwap,
    par_swap_rate,
    swap_value,
    swap_pv01,
    size_hedge_to_neutralize_pv01,
    run_hedged_stress,
    hedge_effectiveness,
)
from src.stress import build_scenario_suite


def _flat_curve(yield_pct: float) -> NSSParams:
    return NSSParams(
        beta0=yield_pct, beta1=0.0, beta2=0.0, beta3=0.0,
        lam1=1.5, lam2=6.0, obs_date=date(2024, 1, 1),
        rmse_bps=0.0, max_resid_bps=0.0, n_tenors_used=11, fit_status="OK",
    )


# =====================================================================
# Swap pricing
# =====================================================================

def test_par_swap_rate_makes_zero_value_at_inception():
    """A swap priced at the par rate must have value ~0 at inception."""
    curve = _flat_curve(6.5)
    par = par_swap_rate(10.0, curve)
    swap = OISSwap(tenor_years=10.0, notional_inr=1e9, fixed_rate_pct=par, is_receiver=True)
    val = swap_value(swap, curve)
    # Value should be tiny relative to notional.
    assert abs(val) / swap.notional_inr < 1e-6, f"Par swap value {val} not ~0"


def test_par_swap_rate_near_curve_level():
    """For a flat 6.5% curve, the par swap rate should be close to 6.5%."""
    curve = _flat_curve(6.5)
    par = par_swap_rate(10.0, curve)
    # Continuous vs swap-rate convention means it won't be exactly 6.5, but close.
    assert 6.3 < par < 6.7, f"Par rate {par} far from curve level"


def test_receiver_swap_positive_pv01():
    """Receiver swap (long duration) gains when rates fall -> positive PV01."""
    curve = _flat_curve(6.5)
    par = par_swap_rate(10.0, curve)
    swap = OISSwap(tenor_years=10.0, notional_inr=1e9, fixed_rate_pct=par, is_receiver=True)
    assert swap_pv01(swap, curve) > 0


def test_payer_swap_negative_pv01():
    """Payer swap gains when rates rise -> negative PV01 (in gain-on-fall convention)."""
    curve = _flat_curve(6.5)
    par = par_swap_rate(10.0, curve)
    swap = OISSwap(tenor_years=10.0, notional_inr=1e9, fixed_rate_pct=par, is_receiver=False)
    assert swap_pv01(swap, curve) < 0


def test_receiver_and_payer_pv01_are_opposite():
    """Receiver and payer of the same swap have equal-and-opposite PV01."""
    curve = _flat_curve(6.5)
    par = par_swap_rate(10.0, curve)
    rec = OISSwap(tenor_years=10.0, notional_inr=1e9, fixed_rate_pct=par, is_receiver=True)
    pay = OISSwap(tenor_years=10.0, notional_inr=1e9, fixed_rate_pct=par, is_receiver=False)
    assert abs(swap_pv01(rec, curve) + swap_pv01(pay, curve)) < 1e-3


def test_longer_swap_higher_pv01():
    """A 30Y swap should have higher PV01 than a 5Y swap (same notional)."""
    curve = _flat_curve(6.5)
    par5 = par_swap_rate(5.0, curve)
    par30 = par_swap_rate(30.0, curve)
    s5 = OISSwap(tenor_years=5.0, notional_inr=1e9, fixed_rate_pct=par5, is_receiver=True)
    s30 = OISSwap(tenor_years=30.0, notional_inr=1e9, fixed_rate_pct=par30, is_receiver=True)
    assert swap_pv01(s30, curve) > swap_pv01(s5, curve)


# =====================================================================
# Hedge sizing
# =====================================================================

def test_hedge_neutralizes_net_pv01():
    """Sizing a hedge to a negative net PV01 should zero the total PV01."""
    curve = _flat_curve(6.5)
    net_pv01 = -9.29e5  # book loses Rs 9.29 L/bp on rate fall
    hedge = size_hedge_to_neutralize_pv01(net_pv01, curve, hedge_tenor=10.0)
    total = net_pv01 + swap_pv01(hedge.swap, curve)
    assert abs(total) < 1e-2, f"Net PV01 after hedge {total} not ~0"


def test_hedge_for_negative_net_pv01_is_receiver():
    """A book that loses on rate falls needs a RECEIVER swap to hedge."""
    curve = _flat_curve(6.5)
    net_pv01 = -9.29e5
    hedge = size_hedge_to_neutralize_pv01(net_pv01, curve)
    assert hedge.swap.is_receiver


# =====================================================================
# Hedged stress & effectiveness
# =====================================================================

@pytest.fixture(scope="module")
def hedged_run():
    from src.portfolio import define_default_portfolio
    from src.liabilities import define_default_liabilities, load_liability_cashflows, DEFAULT_LIABILITY_SPEC
    from src.risk import portfolio_pv01, cashflow_pv01

    curve = _flat_curve(6.5)
    portfolio = define_default_portfolio()
    define_default_liabilities(reference_curve=curve)
    lt, la = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)

    net_pv01 = portfolio_pv01(portfolio, curve) - cashflow_pv01(lt, la, curve)
    hedge = size_hedge_to_neutralize_pv01(net_pv01, curve, hedge_tenor=10.0)
    suite = build_scenario_suite()
    df = run_hedged_stress(portfolio, lt, la, curve, suite, hedge)
    return df


def test_hedge_collapses_parallel_scenarios(hedged_run):
    """Parallel scenarios should be near-zero after hedging."""
    df = hedged_run
    up = df[df["scenario_id"] == "PARALLEL_UP_100"].iloc[0]
    dn = df[df["scenario_id"] == "PARALLEL_DN_100"].iloc[0]
    # Hedged parallel net should be much smaller than unhedged.
    assert abs(up["net_pnl_hedged"]) < abs(up["net_pnl"]) * 0.25
    assert abs(dn["net_pnl_hedged"]) < abs(dn["net_pnl"]) * 0.25


def test_hedge_leaves_nonparallel_residual(hedged_run):
    """Steepener/flattener residual should remain substantial (basis risk)."""
    df = hedged_run
    steep = df[df["scenario_id"] == "STEEPENER"].iloc[0]
    # The single 10Y swap barely touches the steepener — residual stays large.
    assert abs(steep["net_pnl_hedged"]) > abs(steep["net_pnl"]) * 0.5


def test_single_swap_is_weak_once_curvature_is_included(hedged_run):
    """A single 10Y swap scores well on a parallel-dominated scenario set and
    poorly once curvature and long-end shocks are added.

    This test used to assert 60-99% variance reduction, which held while the
    suite was mostly parallel shifts. Adding BUTTERFLY and LONG_END_100 dropped
    it sharply, which is the honest number: a hedge at one point on the
    curve cannot see shocks that happen elsewhere.

    Pinned as a range rather than a point so the test documents the weakness
    instead of merely tracking it.
    """
    eff = hedge_effectiveness(hedged_run)
    assert 0.30 < eff["variance_reduction"] < 0.90, (
        f"Expected a weak single-swap hedge on the full suite, got "
        f"{eff['variance_reduction']*100:.1f}%"
    )


def test_single_swap_can_amplify_a_butterfly(hedged_run):
    """On a curvature shock the single swap makes the exposure worse, not better.

    Worth a test of its own: it is the clearest evidence that matching total
    rate sensitivity is not the same as reducing risk.
    """
    df = hedged_run
    row = df[df.scenario_id == "BUTTERFLY"]
    if row.empty:
        pytest.skip("butterfly not in this suite")
    r = row.iloc[0]
    assert abs(r["net_pnl_hedged"]) > abs(r["net_pnl"]), (
        "expected the single swap to amplify the butterfly, got "
        f"{r['net_pnl']/1e7:+.2f} -> {r['net_pnl_hedged']/1e7:+.2f} Cr"
    )


def test_hedged_std_lower_than_unhedged(hedged_run):
    eff = hedge_effectiveness(hedged_run)
    assert eff["std_hedged"] < eff["std_unhedged"]


def test_net_hedged_equals_net_plus_hedge_pnl(hedged_run):
    """net_pnl_hedged must equal net_pnl + hedge_pnl exactly."""
    df = hedged_run
    for _, r in df.iterrows():
        assert abs(r["net_pnl_hedged"] - (r["net_pnl"] + r["hedge_pnl"])) < 1e-3
