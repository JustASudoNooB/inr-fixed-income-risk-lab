"""Stress testing engine.

Takes a scenario (a set of tenor-by-tenor yield shocks), applies it to the NSS
curve via full revaluation, and produces asset / liability / net P&L. Runs the
full scenario suite and produces the stress matrix an ALM analyst would put in
front of a risk committee.

Design choices:
  - Scenarios live in the scenario_definitions table (data, not code), so adding
    a new scenario is a row insert.
  - FULL REVALUATION, not duration approximation. We reprice every cashflow on
    the shocked curve. This captures convexity — the asymmetry between +100bps
    and -100bps P&L IS the convexity, and we want to show it.
  - Shocks are applied to the zero curve at each cashflow time by interpolating
    the scenario's tenor-by-tenor shocks (same linear interpolation philosophy
    as the KRD bumps).

Scenario suite:
  PARALLEL_UP_100, PARALLEL_DN_100 : parametric parallel shifts
  STEEPENER, FLATTENER             : parametric curve-shape shocks
  TAPER_TANTRUM_2013               : historical (representative magnitudes)
  PCA_PC1_1SIGMA                   : statistical (level factor, from PCA module)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from src.curve import NSSParams, nss_yield
from src.db import get_connection, initialize_schema
from src.pricing import generate_cashflows

logger = logging.getLogger(__name__)


# Tenors at which scenario shocks are defined. Shocks at intermediate cashflow
# times are linearly interpolated from these points.
SCENARIO_TENORS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])


# =====================================================================
# Scenario definitions
# =====================================================================

def _parallel_shock(bps: float) -> dict[float, float]:
    """All tenors shocked by the same amount."""
    return {float(t): float(bps) for t in SCENARIO_TENORS}


def _steepener_shock(short_bps: float = -50.0, long_bps: float = +50.0,
                     pivot: float = 7.0) -> dict[float, float]:
    """Short end down, long end up, linear through the pivot tenor.

    A steepener: long rates rise relative to short rates. Models, e.g., a market
    pricing in higher long-run inflation / term premium while the central bank
    holds the front end.
    """
    shock = {}
    for t in SCENARIO_TENORS:
        if t <= pivot:
            # Linear from short_bps at the shortest tenor to 0 at the pivot
            frac = (pivot - t) / (pivot - SCENARIO_TENORS[0])
            shock[float(t)] = float(short_bps * frac)
        else:
            # Linear from 0 at the pivot to long_bps at the longest tenor
            frac = (t - pivot) / (SCENARIO_TENORS[-1] - pivot)
            shock[float(t)] = float(long_bps * frac)
    return shock


def _flattener_shock(short_bps: float = +50.0, long_bps: float = -50.0,
                     pivot: float = 7.0) -> dict[float, float]:
    """Short end up, long end down — the mirror of a steepener.

    Models, e.g., a hiking cycle where the front end repriced up while long rates
    fall on recession fears (a classic bear-flattener / recession signal).
    """
    return _steepener_shock(short_bps=short_bps, long_bps=long_bps, pivot=pivot)


def _taper_tantrum_shock() -> dict[float, float]:
    """Representative 2013 Taper Tantrum shape.

    The May-Sep 2013 episode: INR rates sold off violently as the Fed signalled
    QE tapering and RBI defended the rupee with front-end tightening. The shape
    was an aggressive bear-flattener — short end moved most, long end least.

    These are REPRESENTATIVE magnitudes calibrated to the episode's broad shape,
    not exact historical tick data. Documented as such.
    """
    return {
        0.25: 175.0, 0.5: 165.0, 1.0: 150.0, 2.0: 130.0, 3.0: 120.0,
        5.0: 105.0, 7.0: 95.0, 10.0: 85.0, 15.0: 78.0, 20.0: 75.0, 30.0: 72.0,
    }


def _butterfly_shock(belly_bps: float = +60.0, wings_bps: float = -30.0,
                     belly_lo: float = 5.0, belly_hi: float = 10.0) -> dict[float, float]:
    """Belly up, both wings down.

    A butterfly is the third principal component of curve movement (curvature),
    and it is the shape that most cleanly separates a good hedge from a lucky
    one: it has almost no parallel component, so a hedge sized only on total
    rate sensitivity is blind to it and can even amplify it.
    """
    return {
        float(t): float(belly_bps if belly_lo <= t <= belly_hi else wings_bps)
        for t in SCENARIO_TENORS
    }


def _long_end_shock(bps: float = +100.0, from_tenor: float = 20.0) -> dict[float, float]:
    """Only the long end moves.

    Included because it is the honest stress case for a bucketed hedge: a shock
    concentrated inside one bucket does not match the triangular bump the ladder
    was solved on, so some residual survives by construction.
    """
    return {float(t): float(bps if t >= from_tenor else 0.0) for t in SCENARIO_TENORS}


def _gfc_2008_shock() -> dict[float, float]:
    """Representative Oct 2008 - Jan 2009 collapse in INR rates.

    The global financial crisis is often assumed to mean rates up. In India it
    meant the opposite: the RBI cut the repo rate from 9% to 4.75% over a few
    months and the 10Y G-Sec fell roughly 300bp, with the front end falling
    hardest. It is a violent bull steepener.

    This matters for a book whose liabilities outlast its assets, because a
    sharp fall in rates is its worst case, not its best. Taper Tantrum (rates
    sharply up) flatters this balance sheet; the GFC does the opposite, which is
    why both belong in the suite.

    Magnitudes are representative of the episode's shape rather than exact
    historical quotes.
    """
    return {
        0.25: -400.0, 0.5: -390.0, 1.0: -375.0, 2.0: -350.0, 3.0: -330.0,
        5.0: -310.0, 7.0: -300.0, 10.0: -295.0, 15.0: -260.0, 20.0: -235.0,
        30.0: -210.0,
    }


def build_scenario_suite(pca_pc1_shock: dict[float, float] = None) -> dict[str, dict]:
    """Build the full scenario suite.

    Args:
        pca_pc1_shock: optional dict {tenor: bps} for the PCA PC1 scenario.
                       If None, the PCA scenario is omitted (e.g., in tests that
                       don't want to depend on fitted PCA).

    Returns:
        dict {scenario_id: {"type": str, "description": str, "shocks": {tenor: bps}}}
    """
    suite = {
        "PARALLEL_UP_100": {
            "type": "PARAMETRIC",
            "description": "Parallel +100bps across all tenors",
            "shocks": _parallel_shock(+100.0),
        },
        "PARALLEL_DN_100": {
            "type": "PARAMETRIC",
            "description": "Parallel -100bps across all tenors",
            "shocks": _parallel_shock(-100.0),
        },
        "STEEPENER": {
            "type": "PARAMETRIC",
            "description": "Bear steepener: short -50bps, long +50bps, pivot 7Y",
            "shocks": _steepener_shock(),
        },
        "FLATTENER": {
            "type": "PARAMETRIC",
            "description": "Bear flattener: short +50bps, long -50bps, pivot 7Y",
            "shocks": _flattener_shock(),
        },
        "BUTTERFLY": {
            "type": "PARAMETRIC",
            "description": "Curvature shock: belly +60bps, wings -30bps",
            "shocks": _butterfly_shock(),
        },
        "LONG_END_100": {
            "type": "PARAMETRIC",
            "description": "20Y and beyond +100bps, rest unchanged",
            "shocks": _long_end_shock(),
        },
        "TAPER_TANTRUM_2013": {
            "type": "HISTORICAL",
            "description": "Representative 2013 Taper Tantrum bear-flattener",
            "shocks": _taper_tantrum_shock(),
        },
        "GFC_2008": {
            "type": "HISTORICAL",
            "description": "Representative 2008-09 crisis bull steepener, RBI easing cycle",
            "shocks": _gfc_2008_shock(),
        },
    }
    if pca_pc1_shock is not None:
        suite["PCA_PC1_1SIGMA"] = {
            "type": "PCA",
            "description": "1-sigma move along PC1 (level factor)",
            "shocks": {float(k): float(v) for k, v in pca_pc1_shock.items()},
        }
    return suite


def save_scenarios(suite: dict[str, dict]) -> int:
    """Persist the scenario suite to scenario_definitions. Overwrites by scenario_id."""
    initialize_schema()
    n = 0
    with get_connection() as conn:
        for scenario_id, spec in suite.items():
            conn.execute("DELETE FROM scenario_definitions WHERE scenario_id = ?", (scenario_id,))
            rows = [
                (scenario_id, float(tenor), float(bps), spec["type"], spec["description"])
                for tenor, bps in spec["shocks"].items()
            ]
            conn.executemany(
                """
                INSERT INTO scenario_definitions
                    (scenario_id, tenor_years, shock_bps, scenario_type, description)
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            n += len(rows)
    return n


# =====================================================================
# Shock application — interpolate scenario shocks to cashflow times
# =====================================================================

def _interpolate_shock(shocks: dict[float, float], times: np.ndarray) -> np.ndarray:
    """Linearly interpolate tenor-by-tenor shocks (in bps) to arbitrary times.

    Beyond the defined range, the shock is held flat at the nearest endpoint.
    Returns shocks in bps at each requested time.
    """
    tenors = np.array(sorted(shocks.keys()))
    shock_vals = np.array([shocks[t] for t in tenors])
    # np.interp holds endpoints flat outside the range, which is what we want.
    return np.interp(times, tenors, shock_vals)


def _pv_on_shocked_curve(
    times: np.ndarray, amounts: np.ndarray, curve: NSSParams, shocks: dict[float, float],
) -> float:
    """PV of a cashflow stream after applying scenario shocks to the zero curve."""
    base_rates_pct = nss_yield(times, curve)
    shock_bps = _interpolate_shock(shocks, times)
    shocked_rates_pct = base_rates_pct + shock_bps / 100.0
    df = np.exp(-shocked_rates_pct * times / 100.0)
    return float(np.sum(amounts * df))


# =====================================================================
# Revaluation
# =====================================================================

@dataclass(frozen=True)
class ScenarioResult:
    """P&L result for one scenario on one portfolio + liability book."""
    scenario_id: str
    scenario_type: str
    description: str
    asset_pv_base: float
    asset_pv_shocked: float
    asset_pnl: float
    liab_pv_base: float
    liab_pv_shocked: float
    liab_pnl: float
    net_pnl: float


def _asset_pv(portfolio, curve: NSSParams, shocks: dict[float, float] = None) -> float:
    """Total asset PV; if shocks given, on the shocked curve."""
    total = 0.0
    for h in portfolio.holdings:
        times, amounts = generate_cashflows(h.bond)
        scale = h.notional_inr / h.bond.face_value
        amounts_scaled = amounts * scale
        if shocks is None:
            base_rates = nss_yield(times, curve)
            df = np.exp(-base_rates * times / 100.0)
            total += float(np.sum(amounts_scaled * df))
        else:
            total += _pv_on_shocked_curve(times, amounts_scaled, curve, shocks)
    return total


def run_scenario(
    portfolio,
    liab_times: np.ndarray,
    liab_amounts: np.ndarray,
    curve: NSSParams,
    scenario_id: str,
    spec: dict,
) -> ScenarioResult:
    """Run one scenario via full revaluation.

    Sign conventions:
      - asset_pnl  = asset_pv_shocked - asset_pv_base  (gain if assets rise)
      - liab_pnl   = liab_pv_shocked - liab_pv_base    (liability value change)
      - net_pnl    = asset_pnl - liab_pnl              (equity P&L)
        Net equity rises if assets gain more than liabilities, or if liabilities
        fall more than assets.
    """
    shocks = spec["shocks"]

    asset_base = _asset_pv(portfolio, curve, shocks=None)
    asset_shocked = _asset_pv(portfolio, curve, shocks=shocks)
    asset_pnl = asset_shocked - asset_base

    liab_base = _pv_on_shocked_curve(liab_times, liab_amounts, curve, {t: 0.0 for t in SCENARIO_TENORS})
    liab_shocked = _pv_on_shocked_curve(liab_times, liab_amounts, curve, shocks)
    liab_pnl = liab_shocked - liab_base

    net_pnl = asset_pnl - liab_pnl

    return ScenarioResult(
        scenario_id=scenario_id,
        scenario_type=spec["type"],
        description=spec["description"],
        asset_pv_base=asset_base,
        asset_pv_shocked=asset_shocked,
        asset_pnl=asset_pnl,
        liab_pv_base=liab_base,
        liab_pv_shocked=liab_shocked,
        liab_pnl=liab_pnl,
        net_pnl=net_pnl,
    )


def run_stress_suite(
    portfolio,
    liab_times: np.ndarray,
    liab_amounts: np.ndarray,
    curve: NSSParams,
    suite: dict[str, dict],
) -> pd.DataFrame:
    """Run all scenarios and return a tidy results DataFrame."""
    results = []
    for scenario_id, spec in suite.items():
        r = run_scenario(portfolio, liab_times, liab_amounts, curve, scenario_id, spec)
        results.append({
            "scenario_id": r.scenario_id,
            "type": r.scenario_type,
            "description": r.description,
            "asset_pnl": r.asset_pnl,
            "liab_pnl": r.liab_pnl,
            "net_pnl": r.net_pnl,
        })
    return pd.DataFrame(results)


def save_stress_outputs(
    df: pd.DataFrame, portfolio_name: str, liability_book: str,
    curve_date, run_id: int = 1,
) -> int:
    """Persist stress results to scenario_outputs."""
    initialize_schema()
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM scenario_outputs WHERE run_id = ? AND portfolio_name = ?",
            (run_id, portfolio_name),
        )
        rows = []
        for _, r in df.iterrows():
            rows.append((
                run_id, r["scenario_id"], portfolio_name, liability_book, str(curve_date),
                0.0, 0.0, float(r["asset_pnl"]),  # base/shocked PVs omitted in tidy df; store pnl
                0.0, 0.0, float(r["liab_pnl"]),
                float(r["net_pnl"]),
            ))
        conn.executemany(
            """
            INSERT INTO scenario_outputs
                (run_id, scenario_id, portfolio_name, liability_book, base_curve_date,
                 asset_pv_base, asset_pv_shocked, asset_pnl,
                 liab_pv_base, liab_pv_shocked, liab_pnl, net_pnl)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    from src.portfolio import load_portfolio, define_default_portfolio
    from src.liabilities import (
        define_default_liabilities, load_liability_cashflows, DEFAULT_LIABILITY_SPEC,
    )
    from src.pca import load_daily_changes, run_pca, pca_factor_shock

    # Build the world
    define_default_portfolio()
    define_default_liabilities()
    portfolio = load_portfolio("BASE_100CR")
    liab_times, liab_amounts = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)

    # Latest curve
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1").fetchone()
    obs_date_val = row["obs_date"]
    if isinstance(obs_date_val, str):
        obs_date_val = date.fromisoformat(obs_date_val)
    p = NSSParams(
        beta0=row["beta0"], beta1=row["beta1"], beta2=row["beta2"], beta3=row["beta3"],
        lam1=row["lam1"], lam2=row["lam2"], obs_date=obs_date_val,
        rmse_bps=row["rmse_bps"], max_resid_bps=row["max_resid_bps"],
        n_tenors_used=row["n_tenors_used"], fit_status=row["fit_status"],
    )

    # PCA PC1 shock
    changes = load_daily_changes()
    pca_result = run_pca(changes, n_components=3)
    pc1_shock = pca_factor_shock(pca_result, component_index=0, n_sigma=1.0)

    # Build & save scenarios
    suite = build_scenario_suite(pca_pc1_shock=pc1_shock)
    n_saved = save_scenarios(suite)
    print(f"Saved {n_saved} scenario shock rows across {len(suite)} scenarios.\n")

    # Run the suite
    df = run_stress_suite(portfolio, liab_times, liab_amounts, p, suite)
    save_stress_outputs(df, "BASE_100CR", DEFAULT_LIABILITY_SPEC.name, p.obs_date)

    print(f"STRESS TEST RESULTS  (curve date {p.obs_date}, all values in INR Cr)")
    print("=" * 78)
    print(f"{'Scenario':<22}{'Type':<12}{'Asset P&L':>13}{'Liab P&L':>13}{'Net P&L':>13}")
    print("-" * 78)
    for _, r in df.iterrows():
        print(f"{r['scenario_id']:<22}{r['type']:<12}"
              f"{r['asset_pnl']/1e7:>13.3f}{r['liab_pnl']/1e7:>13.3f}{r['net_pnl']/1e7:>13.3f}")
    print("=" * 78)
    print("\nInterpretation:")
    print("  - Net P&L positive = equity gains under that scenario.")
    print("  - With D_L > D_A, rate RISES help equity, rate FALLS hurt it.")
    print("  - Compare PARALLEL_UP_100 vs PARALLEL_DN_100: the asymmetry is convexity.")
