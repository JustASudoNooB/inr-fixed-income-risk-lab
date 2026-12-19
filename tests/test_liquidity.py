"""Tests for collateral adequacy and liquidity coverage."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.curve import NSSParams
from src.liquidity import (
    BASE_HAIRCUTS,
    STRESS_HAIRCUT_MULTIPLE,
    assess_collateral,
    assess_liquidity,
    eligible_collateral,
    haircut_for_maturity,
    liability_outflows_within,
    run_collateral_suite,
    variation_margin_required,
)
from src.stress import SCENARIO_TENORS, build_scenario_suite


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
    from src.ladder import size_krd_matched_ladder
    curve = _flat_curve(6.5)
    portfolio = define_default_portfolio()
    define_default_liabilities(reference_curve=curve)
    lt, la = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)
    ladder = size_krd_matched_ladder(portfolio, lt, la, curve)
    return portfolio, lt, la, curve, ladder


# =====================================================================
# Haircuts
# =====================================================================

def test_haircut_rises_with_maturity():
    """A longer bond can move further before a counterparty can sell it."""
    hs = [haircut_for_maturity(m) for m in (0.5, 3.0, 8.0, 15.0, 30.0)]
    assert hs == sorted(hs)


def test_stress_widens_every_haircut():
    for m in (0.5, 3.0, 8.0, 15.0, 30.0):
        assert haircut_for_maturity(m, stressed=True) == pytest.approx(
            haircut_for_maturity(m) * STRESS_HAIRCUT_MULTIPLE
        )


def test_haircut_never_exceeds_one():
    """A haircut above 100% would imply negative collateral value."""
    assert haircut_for_maturity(50.0, stressed=True) <= 1.0


def test_haircut_beyond_schedule_uses_widest_band():
    assert haircut_for_maturity(999.0) == max(BASE_HAIRCUTS.values())


# =====================================================================
# Collateral value
# =====================================================================

def test_collateral_is_worth_less_than_market_value(world):
    portfolio, _, _, curve, _ = world
    c = eligible_collateral(portfolio, curve)
    assert c["collateral_value"] < c["gross_market_value"]
    assert c["haircut_cost"] > 0


def test_stressed_haircuts_reduce_collateral(world):
    portfolio, _, _, curve, _ = world
    normal = eligible_collateral(portfolio, curve)["collateral_value"]
    stressed = eligible_collateral(portfolio, curve, stressed_haircuts=True)["collateral_value"]
    assert stressed < normal


def test_rate_rise_reduces_collateral_value(world):
    """The assets pledged reprice under the same shock that triggers the call."""
    portfolio, _, _, curve, _ = world
    base = eligible_collateral(portfolio, curve)["collateral_value"]
    up = eligible_collateral(portfolio, curve,
                             {float(t): 100.0 for t in SCENARIO_TENORS})["collateral_value"]
    assert up < base


# =====================================================================
# Margin
# =====================================================================

def test_margin_is_zero_when_the_hedge_gains(world):
    """A gain is not an obligation; only losses require posting."""
    _, _, _, curve, ladder = world
    down = {float(t): -100.0 for t in SCENARIO_TENORS}
    up = {float(t): +100.0 for t in SCENARIO_TENORS}
    m_down = variation_margin_required(ladder.swaps, curve, down)
    m_up = variation_margin_required(ladder.swaps, curve, up)
    assert min(m_down, m_up) == 0.0
    assert max(m_down, m_up) > 0.0


def test_margin_is_never_negative(world):
    _, _, _, curve, ladder = world
    for bps in (-200, -50, 0, 50, 200):
        shocks = {float(t): float(bps) for t in SCENARIO_TENORS}
        assert variation_margin_required(ladder.swaps, curve, shocks) >= 0.0


def test_no_hedge_means_no_margin(world):
    _, _, _, curve, _ = world
    shocks = {float(t): 100.0 for t in SCENARIO_TENORS}
    assert variation_margin_required([], curve, shocks) == 0.0


# =====================================================================
# Coverage
# =====================================================================

def test_coverage_falls_when_haircuts_widen(world):
    """Pro-cyclicality: collateral is worth less exactly when more is demanded."""
    portfolio, _, _, curve, ladder = world
    shocks = {float(t): 100.0 for t in SCENARIO_TENORS}
    normal = assess_collateral(portfolio, curve, ladder.swaps, "UP", shocks, False)
    eroded = assess_collateral(portfolio, curve, ladder.swaps, "UP", shocks, True)
    assert eroded.coverage_ratio < normal.coverage_ratio
    assert eroded.margin_required == pytest.approx(normal.margin_required)


def test_coverage_is_infinite_with_no_margin_call(world):
    portfolio, _, _, curve, ladder = world
    down = {float(t): -100.0 for t in SCENARIO_TENORS}
    pos = assess_collateral(portfolio, curve, ladder.swaps, "DOWN", down)
    if pos.margin_required == 0.0:
        assert np.isinf(pos.coverage_ratio)


def test_unlevered_book_covers_every_scenario(world):
    """The headline finding: a fully funded book meets all calls, even eroded."""
    portfolio, lt, la, curve, ladder = world
    df = run_collateral_suite(portfolio, lt, la, curve, ladder.swaps,
                              build_scenario_suite(), stressed_haircuts=True)
    assert df["collateral_coverage"].min() > 1.0


# =====================================================================
# Liquidity
# =====================================================================

def test_deferred_liabilities_have_no_near_term_outflow(world):
    """A 5-year deferred annuity pays nothing in the next 30 days.

    The point of the test: near-term liquidity risk for a hedged deferred book
    comes from the hedge, not from the policyholders.
    """
    _, lt, la, _, _ = world
    assert liability_outflows_within(lt, la, 30.0 / 365.0) == 0.0


def test_liquidity_outflow_is_margin_driven(world):
    portfolio, lt, la, curve, ladder = world
    shocks = {float(t): 100.0 for t in SCENARIO_TENORS}
    l = assess_liquidity(portfolio, lt, la, curve, ladder.swaps, "UP", shocks)
    assert l.margin_outflow > 0
    assert l.liability_outflow == 0.0
    assert l.net_outflows == pytest.approx(l.margin_outflow)


def test_liquidity_passes_when_cover_exceeds_the_floor(world):
    portfolio, lt, la, curve, ladder = world
    shocks = {float(t): 100.0 for t in SCENARIO_TENORS}
    assert assess_liquidity(portfolio, lt, la, curve, ladder.swaps, "UP", shocks).passes


def test_suite_covers_every_scenario(world):
    portfolio, lt, la, curve, ladder = world
    suite = build_scenario_suite()
    df = run_collateral_suite(portfolio, lt, la, curve, ladder.swaps, suite)
    assert set(df["scenario_id"]) == set(suite.keys())


# =====================================================================
# The GFC scenario this module was built alongside
# =====================================================================

def test_gfc_is_a_rate_fall_not_a_rate_rise():
    """In India the 2008 crisis meant aggressive RBI easing, not a sell-off."""
    suite = build_scenario_suite()
    assert all(v < 0 for v in suite["GFC_2008"]["shocks"].values())


def test_gfc_front_end_falls_hardest():
    """A bull steepener: the policy-sensitive end moves most."""
    shocks = build_scenario_suite()["GFC_2008"]["shocks"]
    assert shocks[0.25] < shocks[30.0]


def test_gfc_and_taper_pull_in_opposite_directions():
    """Both are historical, and they stress opposite sides of the balance sheet."""
    suite = build_scenario_suite()
    assert suite["GFC_2008"]["shocks"][10.0] < 0 < suite["TAPER_TANTRUM_2013"]["shocks"][10.0]
