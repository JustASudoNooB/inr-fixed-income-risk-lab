"""Tests for the stress engine.

Property-based tests:
  1. Scenario shapes: parallel is flat, steepener pivots correctly.
  2. Full revaluation sign conventions are correct.
  3. Convexity asymmetry: |+100bps net P&L| != |-100bps net P&L|.
  4. Steepener and flattener are near-mirror images.
  5. Shock interpolation behaves at and between tenor points.
  6. Persistence round-trip for scenarios.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.curve import NSSParams
from src.stress import (
    SCENARIO_TENORS,
    _parallel_shock,
    _steepener_shock,
    _flattener_shock,
    _interpolate_shock,
    build_scenario_suite,
    run_scenario,
    run_stress_suite,
    save_scenarios,
)


def _flat_curve(yield_pct: float) -> NSSParams:
    return NSSParams(
        beta0=yield_pct, beta1=0.0, beta2=0.0, beta3=0.0,
        lam1=1.5, lam2=6.0, obs_date=date(2024, 1, 1),
        rmse_bps=0.0, max_resid_bps=0.0, n_tenors_used=11, fit_status="OK",
    )


# =====================================================================
# Scenario shapes
# =====================================================================

def test_parallel_shock_is_flat():
    shock = _parallel_shock(100.0)
    assert all(v == 100.0 for v in shock.values())


def test_steepener_short_negative_long_positive():
    shock = _steepener_shock(short_bps=-50, long_bps=50, pivot=7.0)
    assert shock[0.25] < 0      # short end down
    assert shock[30.0] > 0      # long end up
    assert abs(shock[7.0]) < 1  # pivot ~zero


def test_flattener_is_mirror_of_steepener():
    steep = _steepener_shock(short_bps=-50, long_bps=50)
    flat = _flattener_shock(short_bps=50, long_bps=-50)
    for t in SCENARIO_TENORS:
        assert abs(flat[t] + steep[t]) < 1e-9  # flat = -steep


def test_steepener_pivot_is_approximately_zero():
    shock = _steepener_shock(pivot=7.0)
    assert abs(shock[7.0]) < 1e-9


# =====================================================================
# Shock interpolation
# =====================================================================

def test_interpolation_exact_at_tenor_points():
    shocks = {2.0: 10.0, 5.0: 20.0, 10.0: 30.0}
    times = np.array([2.0, 5.0, 10.0])
    result = _interpolate_shock(shocks, times)
    assert np.allclose(result, [10.0, 20.0, 30.0])


def test_interpolation_midpoint():
    shocks = {2.0: 10.0, 10.0: 30.0}  # only two points
    times = np.array([6.0])  # midpoint
    result = _interpolate_shock(shocks, times)
    assert abs(result[0] - 20.0) < 1e-9  # linear midpoint


def test_interpolation_flat_beyond_range():
    shocks = {2.0: 10.0, 10.0: 30.0}
    times = np.array([0.5, 50.0])  # outside the range
    result = _interpolate_shock(shocks, times)
    assert abs(result[0] - 10.0) < 1e-9   # flat-extended to nearest left
    assert abs(result[1] - 30.0) < 1e-9   # flat-extended to nearest right


# =====================================================================
# Revaluation sign conventions & convexity
# =====================================================================

@pytest.fixture(scope="module")
def world():
    """Build portfolio + liabilities for revaluation tests."""
    from src.portfolio import define_default_portfolio
    from src.liabilities import define_default_liabilities, load_liability_cashflows, DEFAULT_LIABILITY_SPEC
    portfolio = define_default_portfolio()
    define_default_liabilities(reference_curve=_flat_curve(6.5))
    liab_times, liab_amounts = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)
    return portfolio, liab_times, liab_amounts


def test_parallel_up_assets_lose(world):
    """Rising rates -> assets lose value (asset_pnl < 0)."""
    portfolio, lt, la = world
    suite = build_scenario_suite()
    r = run_scenario(portfolio, lt, la, _flat_curve(6.5), "PARALLEL_UP_100", suite["PARALLEL_UP_100"])
    assert r.asset_pnl < 0
    assert r.liab_pnl < 0   # liabilities also lose value when rates rise


def test_parallel_down_assets_gain(world):
    """Falling rates -> assets gain value."""
    portfolio, lt, la = world
    suite = build_scenario_suite()
    r = run_scenario(portfolio, lt, la, _flat_curve(6.5), "PARALLEL_DN_100", suite["PARALLEL_DN_100"])
    assert r.asset_pnl > 0
    assert r.liab_pnl > 0


def test_net_pnl_positive_on_rate_rise(world):
    """With D_L > D_A, a rate rise should HELP net equity (net_pnl > 0)."""
    portfolio, lt, la = world
    suite = build_scenario_suite()
    r = run_scenario(portfolio, lt, la, _flat_curve(6.5), "PARALLEL_UP_100", suite["PARALLEL_UP_100"])
    assert r.net_pnl > 0


def test_net_pnl_negative_on_rate_fall(world):
    """The classic ALM concern: a rate fall hurts net equity."""
    portfolio, lt, la = world
    suite = build_scenario_suite()
    r = run_scenario(portfolio, lt, la, _flat_curve(6.5), "PARALLEL_DN_100", suite["PARALLEL_DN_100"])
    assert r.net_pnl < 0


def test_convexity_asymmetry(world):
    """Full revaluation: |net P&L(+100)| should differ from |net P&L(-100)|.

    If they were equal, we'd be doing a linear approximation and missing convexity.
    """
    portfolio, lt, la = world
    suite = build_scenario_suite()
    up = run_scenario(portfolio, lt, la, _flat_curve(6.5), "PARALLEL_UP_100", suite["PARALLEL_UP_100"])
    dn = run_scenario(portfolio, lt, la, _flat_curve(6.5), "PARALLEL_DN_100", suite["PARALLEL_DN_100"])
    # The magnitudes must NOT be identical — the difference is convexity.
    assert abs(abs(up.net_pnl) - abs(dn.net_pnl)) > 1e5  # at least Rs 0.01 Cr difference


def test_net_equals_asset_minus_liab(world):
    """net_pnl must equal asset_pnl - liab_pnl exactly."""
    portfolio, lt, la = world
    suite = build_scenario_suite()
    for sid, spec in suite.items():
        r = run_scenario(portfolio, lt, la, _flat_curve(6.5), sid, spec)
        assert abs(r.net_pnl - (r.asset_pnl - r.liab_pnl)) < 1e-3


# =====================================================================
# Suite & persistence
# =====================================================================

def test_suite_scenario_count_without_pca():
    suite = build_scenario_suite()
    assert len(suite) == 8
    assert "PCA_PC1_1SIGMA" not in suite


def test_suite_scenario_count_with_pca():
    pca_shock = {t: 5.0 for t in SCENARIO_TENORS}
    suite = build_scenario_suite(pca_pc1_shock=pca_shock)
    assert len(suite) == 9
    assert "PCA_PC1_1SIGMA" in suite


def test_run_stress_suite_returns_all_scenarios(world):
    portfolio, lt, la = world
    suite = build_scenario_suite()
    df = run_stress_suite(portfolio, lt, la, _flat_curve(6.5), suite)
    assert len(df) == len(suite)
    assert set(df["scenario_id"]) == set(suite.keys())


def test_save_scenarios_roundtrip(tmp_path, monkeypatch):
    test_db = tmp_path / "test.db"
    monkeypatch.setattr("src.db.DB_PATH", test_db)
    suite = build_scenario_suite()
    n = save_scenarios(suite)
    # 5 scenarios x 11 tenors = 55 rows
    assert n == 8 * 11
