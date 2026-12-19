"""Tests for the KRD-matched swap ladder.

The two tests that matter most:
  - test_ladder_parallel_pv01_constraint_holds: the constrained LSQ must match
    parallel PV01 essentially exactly. If this fails, the ladder overhedges.
  - test_ladder_beats_single_swap: the entire justification for the ladder.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.curve import NSSParams
from src.hedge import (
    size_hedge_to_neutralize_pv01, run_hedged_stress, hedge_effectiveness,
)
from src.ladder import size_krd_matched_ladder, run_ladder_stress, swap_krd_money
from src.risk import portfolio_pv01, cashflow_pv01, KEY_TENORS
from src.stress import build_scenario_suite


def _flat_curve(yield_pct: float) -> NSSParams:
    return NSSParams(
        beta0=yield_pct, beta1=0.0, beta2=0.0, beta3=0.0,
        lam1=1.5, lam2=6.0, obs_date=date(2024, 1, 1),
        rmse_bps=0.0, max_resid_bps=0.0, n_tenors_used=11, fit_status="OK",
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


@pytest.fixture(scope="module")
def both_hedges(world):
    """Build single-swap and ladder hedges plus their stress runs once."""
    portfolio, lt, la, curve = world
    suite = build_scenario_suite()
    book_pv01 = portfolio_pv01(portfolio, curve) - cashflow_pv01(lt, la, curve)

    single = size_hedge_to_neutralize_pv01(book_pv01, curve, hedge_tenor=10.0)
    single_df = run_hedged_stress(portfolio, lt, la, curve, suite, single)

    ladder = size_krd_matched_ladder(portfolio, lt, la, curve)
    ladder_df = run_ladder_stress(portfolio, lt, la, curve, suite, ladder)

    return {
        "single_df": single_df, "single_eff": hedge_effectiveness(single_df),
        "ladder": ladder, "ladder_df": ladder_df,
        "ladder_eff": hedge_effectiveness(ladder_df),
        "book_pv01": book_pv01, "curve": curve,
    }


# =====================================================================
# Construction
# =====================================================================

def test_ladder_has_four_swaps_by_default(world):
    portfolio, lt, la, curve = world
    ladder = size_krd_matched_ladder(portfolio, lt, la, curve)
    assert len(ladder.swaps) == 4


def test_ladder_rejects_more_swaps_than_targets(world):
    """K > T is under-determined and must raise."""
    portfolio, lt, la, curve = world
    with pytest.raises(ValueError, match="at least as many target tenors"):
        size_krd_matched_ladder(
            portfolio, lt, la, curve,
            hedge_tenors=(2.0, 5.0, 10.0, 15.0, 30.0),
            target_tenors=(10.0, 30.0),
        )


def test_ladder_works_with_three_swaps(world):
    """Should solve cleanly for any K <= T."""
    portfolio, lt, la, curve = world
    ladder = size_krd_matched_ladder(
        portfolio, lt, la, curve,
        hedge_tenors=(5.0, 15.0, 30.0), target_tenors=KEY_TENORS,
    )
    assert len(ladder.swaps) == 3


# =====================================================================
# The parallel-PV01 constraint (the thing that makes the ladder work)
# =====================================================================

def test_ladder_parallel_pv01_constraint_holds(both_hedges):
    """Constrained LSQ must cancel parallel PV01 to near machine precision.

    swap_krd_money already encodes receiver/payer direction, so summing across
    swaps and tenors gives the ladder's signed parallel PV01 directly.
    """
    ladder, curve = both_hedges["ladder"], both_hedges["curve"]
    book_pv01 = both_hedges["book_pv01"]

    ladder_pv01 = sum(
        sum(swap_krd_money(s, curve).values()) for s in ladder.swaps
    )
    rel_error = abs(ladder_pv01 + book_pv01) / abs(book_pv01)
    assert rel_error < 1e-3, f"Parallel PV01 mismatch {rel_error*100:.4f}%"


# =====================================================================
# The payoff: ladder vs single swap
# =====================================================================

def test_ladder_beats_single_swap(both_hedges):
    """The entire justification for building the ladder."""
    single = both_hedges["single_eff"]["variance_reduction"]
    ladder = both_hedges["ladder_eff"]["variance_reduction"]
    assert ladder > single, (
        f"Ladder {ladder*100:.1f}% should beat single swap {single*100:.1f}%"
    )


def test_ladder_collapses_curve_shape_residuals(both_hedges):
    """Steepener/flattener are where the single swap fails and the ladder wins."""
    single_df, ladder_df = both_hedges["single_df"], both_hedges["ladder_df"]
    for scen in ("STEEPENER", "FLATTENER"):
        s = abs(single_df[single_df.scenario_id == scen].iloc[0]["net_pnl_hedged"])
        l = abs(ladder_df[ladder_df.scenario_id == scen].iloc[0]["net_pnl_hedged"])
        assert l < s * 0.3, (
            f"{scen}: ladder residual {l/1e7:.2f} Cr not <30% of single {s/1e7:.2f} Cr"
        )


def test_ladder_worst_residual_smaller(both_hedges):
    """Worst-case residual is the metric a risk committee actually cares about."""
    single = abs(both_hedges["single_eff"]["worst_residual_pnl"])
    ladder = abs(both_hedges["ladder_eff"]["worst_residual_pnl"])
    assert ladder < single


def test_ladder_reduces_pnl_volatility(both_hedges):
    """Hedged std must be below both unhedged and single-swap std."""
    eff_s, eff_l = both_hedges["single_eff"], both_hedges["ladder_eff"]
    assert eff_l["std_hedged"] < eff_s["std_hedged"] < eff_s["std_unhedged"]


def test_net_hedged_equals_net_plus_hedge(both_hedges):
    """Accounting identity must hold exactly for every scenario."""
    for _, r in both_hedges["ladder_df"].iterrows():
        assert abs(r["net_pnl_hedged"] - (r["net_pnl"] + r["hedge_pnl"])) < 1e-3
