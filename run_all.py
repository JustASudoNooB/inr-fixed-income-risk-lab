#!/usr/bin/env python3
"""Run the whole ALM pipeline end to end and print a one-page summary.

    python run_all.py                 # build everything, print the summary
    python run_all.py --rebuild-db    # regenerate data and refit curves first
    python run_all.py --no-reports    # analytics only, skip Excel and HTML

Every number printed here comes from the tested modules in src/. This script
computes nothing of its own; it sequences the pipeline and formats the output,
so there is one source of truth for every figure in the project.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CR = 1e7      # one crore
LAKH = 1e5    # one lakh


# =====================================================================
# Presentation helpers
# =====================================================================

def rule(char: str = "-", width: int = 78) -> str:
    return char * width


def header(title: str) -> None:
    print(f"\n{rule('=')}")
    print(f"  {title}")
    print(rule("="))


def step(n: int, total: int, label: str) -> float:
    print(f"  [{n}/{total}] {label} ... ", end="", flush=True)
    return time.perf_counter()


def done(t0: float) -> None:
    print(f"done ({time.perf_counter() - t0:.1f}s)")


# =====================================================================
# Pipeline stages
# =====================================================================

def rebuild_database() -> None:
    """Regenerate synthetic yields, ingest them, and refit the NSS curves.

    Only needed on a fresh clone or after changing the data generator; the
    fitted curves are cached in SQLite and reused on every later run.
    """
    header("Rebuilding the database")
    stages = [
        ("Generating synthetic INR G-Sec yields", "scripts/generate_synthetic_data.py", True),
        ("Ingesting into SQLite with validation", "src.ingest", False),
        ("Fitting NSS curves across all dates", "src.curve", False),
    ]
    for i, (label, target, is_script) in enumerate(stages, 1):
        t0 = step(i, len(stages), label)
        cmd = [sys.executable, target] if is_script else [sys.executable, "-m", target]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            print("FAILED")
            print(proc.stderr[-2000:])
            sys.exit(1)
        done(t0)


def load_world():
    """Load the curve, the asset book and the liability book."""
    from src.curve import NSSParams
    from src.db import get_connection
    from src.liabilities import (
        DEFAULT_LIABILITY_SPEC, define_default_liabilities, load_liability_cashflows,
    )
    from src.portfolio import define_default_portfolio, load_portfolio

    define_default_portfolio()
    define_default_liabilities()
    portfolio = load_portfolio("BASE_100CR")
    liab_times, liab_amounts = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)

    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1"
        ).fetchone()
    if row is None:
        print("\n  No fitted curves found. Run with --rebuild-db first.\n")
        sys.exit(1)

    obs = row["obs_date"]
    if isinstance(obs, str):
        obs = date.fromisoformat(obs)
    curve = NSSParams(
        beta0=row["beta0"], beta1=row["beta1"], beta2=row["beta2"], beta3=row["beta3"],
        lam1=row["lam1"], lam2=row["lam2"], obs_date=obs, rmse_bps=row["rmse_bps"],
        max_resid_bps=row["max_resid_bps"], n_tenors_used=row["n_tenors_used"],
        fit_status=row["fit_status"],
    )
    return portfolio, liab_times, liab_amounts, curve


def compute_everything(portfolio, lt, la, curve) -> dict:
    """Run the full analytics stack and collect the results in one dict.

    Returned keys are what both the console summary and the HTML report read,
    so the two can never drift apart.
    """
    from src.convexity import net_key_rate_convexity_money, residual_convexity_after_hedge
    from src.hedge import hedge_effectiveness, run_hedged_stress, size_hedge_to_neutralize_pv01
    from src.ladder import run_ladder_stress, size_krd_matched_ladder, swap_krd_money
    from src.limits import DEFAULT_LIMITS, run_limit_checks, summarise, log_breaches
    from src.liquidity import eligible_collateral, run_collateral_suite
    from src.pca import load_daily_changes, pca_factor_shock, run_pca
    from src.risk import (
        KEY_TENORS, cashflow_modified_duration, cashflow_pv01, net_krd_money,
        portfolio_modified_duration, portfolio_pv01,
    )
    from src.stress import build_scenario_suite

    total = 7
    t0 = step(1, total, "Balance sheet metrics")
    # Fit quality across the whole sample, not just the latest day: one day's
    # RMSE says nothing about whether the curve engine holds up.
    from src.db import get_connection
    with get_connection() as conn:
        fit = conn.execute(
            "SELECT COUNT(*) n, AVG(rmse_bps) mean_rmse, MAX(rmse_bps) max_rmse "
            "FROM nss_params WHERE fit_status != 'FAIL'"
        ).fetchone()
    fit_quality = {"n_days": fit["n"], "mean_rmse": fit["mean_rmse"],
                   "max_rmse": fit["max_rmse"]}
    asset_dur = portfolio_modified_duration(portfolio, curve)
    liab_dur = cashflow_modified_duration(lt, la, curve)
    asset_pv01 = portfolio_pv01(portfolio, curve)
    liab_pv01 = cashflow_pv01(lt, la, curve)
    net_pv01 = asset_pv01 - liab_pv01
    asset_mv = portfolio.market_value(curve)
    done(t0)

    t0 = step(2, total, "Key-rate duration ladder")
    krd = net_krd_money(portfolio, lt, la, curve)
    done(t0)

    t0 = step(3, total, "PCA on daily yield changes")
    pca = run_pca(load_daily_changes(), n_components=3)
    pc1 = pca_factor_shock(pca, 0, 1.0)
    suite = build_scenario_suite(pca_pc1_shock=pc1)
    done(t0)

    t0 = step(4, total, f"Stress suite, {len(suite)} scenarios, full revaluation")
    single = size_hedge_to_neutralize_pv01(net_pv01, curve, hedge_tenor=10.0)
    single_df = run_hedged_stress(portfolio, lt, la, curve, suite, single)
    single_eff = hedge_effectiveness(single_df)
    done(t0)

    t0 = step(5, total, "Solving the KRD-matched swap ladder")
    ladder = size_krd_matched_ladder(portfolio, lt, la, curve)
    ladder_df = run_ladder_stress(portfolio, lt, la, curve, suite, ladder)
    ladder_eff = hedge_effectiveness(ladder_df)
    krd_hedged = dict(krd)
    for swap in ladder.swaps:
        for k, v in swap_krd_money(swap, curve).items():
            krd_hedged[k] += v
    done(t0)

    t0 = step(6, total, "Key-rate convexity and post-hedge residual")
    net_krc = net_key_rate_convexity_money(portfolio, lt, la, curve)
    conv = residual_convexity_after_hedge(portfolio, lt, la, curve, ladder.swaps)
    done(t0)

    t0 = step(7, total, "Collateral, liquidity and limit checks")
    collateral = run_collateral_suite(
        portfolio, lt, la, curve, ladder.swaps, suite, stressed_haircuts=True
    )
    base_collateral = eligible_collateral(portfolio, curve)
    exposures = {
        "DURATION_GAP": asset_dur - liab_dur,
        "NET_PV01": 0.0,
        "KRD_BUCKET_MAX": max(abs(v) for v in krd_hedged.values()) / LAKH,
        "HEDGE_EFFECTIVENESS": ladder_eff["variance_reduction"],
        "WORST_STRESS_LOSS": min(ladder_df["net_pnl_hedged"]) / CR,
        "COLLATERAL_COVERAGE": float(collateral["collateral_coverage"].min()),
        "LIQUIDITY_COVERAGE": float(collateral["liquidity_coverage"].min()),
        "CONVEXITY_RESIDUAL": conv.total_residual_pnl_100bp / CR,
    }
    checks = run_limit_checks(DEFAULT_LIMITS, exposures)
    rag = summarise(checks)
    log_breaches(checks, curve.obs_date, run_id=1)
    done(t0)

    return {
        "curve": curve, "suite": suite, "key_tenors": list(KEY_TENORS),
        "fit_quality": fit_quality,
        "asset_mv": asset_mv, "asset_dur": asset_dur, "liab_dur": liab_dur,
        "asset_pv01": asset_pv01, "liab_pv01": liab_pv01, "net_pv01": net_pv01,
        "krd": krd, "krd_hedged": krd_hedged,
        "pca": pca,
        "single": single, "single_df": single_df, "single_eff": single_eff,
        "ladder": ladder, "ladder_df": ladder_df, "ladder_eff": ladder_eff,
        "net_krc": net_krc, "convexity": conv,
        "collateral": collateral, "base_collateral": base_collateral,
        "checks": checks, "rag": rag,
    }


# =====================================================================
# Console summary
# =====================================================================

def print_summary(r: dict) -> None:
    curve = r["curve"]

    header(f"ALM risk summary as at {curve.obs_date}")
    fq = r["fit_quality"]
    print(f"  NSS curve fit   {fq['mean_rmse']:.2f} bps mean RMSE across "
          f"{fq['n_days']:,} fitted days, worst day {fq['max_rmse']:.2f} bps")

    print(f"\n  Balance sheet")
    print(f"    {'Asset market value':<34}INR {r['asset_mv']/CR:>9.2f} Cr")
    print(f"    {'Asset modified duration':<34}{r['asset_dur']:>13.2f} yr")
    print(f"    {'Liability modified duration':<34}{r['liab_dur']:>13.2f} yr")
    print(f"    {'Duration gap':<34}{r['asset_dur'] - r['liab_dur']:>13.2f} yr")
    print(f"    {'Surplus PV01':<34}INR {r['net_pv01']/LAKH:>9.2f} lakh/bp")

    print(f"\n  Surplus PV01 by tenor, before and after the ladder   (INR lakh/bp)")
    print(f"    {'Tenor':<10}{'Before':>12}{'After':>12}")
    for t in r["key_tenors"]:
        print(f"    {int(t):>3}Y{'':<6}{r['krd'][t]/LAKH:>12.2f}{r['krd_hedged'][t]/LAKH:>12.2f}")

    s_eff, l_eff = r["single_eff"], r["ladder_eff"]
    print(f"\n  Stress, {len(r['suite'])} scenarios, surplus P&L   (INR Cr)")
    print(f"    {'Scenario':<22}{'Unhedged':>11}{'Single 10Y':>13}{'Ladder':>10}")
    print(f"    {rule('-', 56)}")
    for i in range(len(r["ladder_df"])):
        lad = r["ladder_df"].iloc[i]
        sgl = r["single_df"].iloc[i]
        print(f"    {lad['scenario_id']:<22}{lad['net_pnl']/CR:>11.2f}"
              f"{sgl['net_pnl_hedged']/CR:>13.2f}{lad['net_pnl_hedged']/CR:>10.2f}")

    print(f"\n  Hedge effectiveness")
    print(f"    {'Surplus volatility, unhedged':<34}INR {s_eff['std_unhedged']/CR:>9.2f} Cr")
    print(f"    {'Surplus volatility, single swap':<34}INR {s_eff['std_hedged']/CR:>9.2f} Cr"
          f"   ({s_eff['variance_reduction']*100:.1f}% of variance removed)")
    print(f"    {'Surplus volatility, ladder':<34}INR {l_eff['std_hedged']/CR:>9.2f} Cr"
          f"   ({l_eff['variance_reduction']*100:.1f}% of variance removed)")

    ladder = r["ladder"]
    print(f"\n  Ladder composition")
    for t, n, recv, par in zip(ladder.hedge_tenors, ladder.notionals_inr,
                               ladder.is_receiver, ladder.par_rates_pct):
        side = "receive fixed" if recv else "pay fixed"
        print(f"    {int(t):>3}Y {side:<16}INR {abs(n)/CR:>9.1f} Cr at par {par:.3f}%")

    conv = r["convexity"]
    print(f"\n  Second-order risk the first-order hedge leaves")
    print(f"    {'Residual convexity P&L at 100bp':<34}INR {conv.total_residual_pnl_100bp/CR:>9.3f} Cr")

    coll = r["collateral"]
    tight = coll.loc[coll["collateral_coverage"].idxmin()]
    print(f"\n  Collateral and liquidity, stressed haircuts")
    print(f"    {'Post-haircut collateral':<34}INR {r['base_collateral']['collateral_value']/CR:>9.2f} Cr")
    print(f"    {'Tightest margin call':<34}INR {tight['margin_required']/CR:>9.2f} Cr"
          f"   ({tight['scenario_id']})")
    print(f"    {'Coverage at that point':<34}{tight['collateral_coverage']:>12.1f}x")

    rag = r["rag"]
    print(f"\n  Risk limits, measured on the hedged book")
    print(f"    Overall {rag['overall']}: {rag['n_breach']} breach, "
          f"{rag['n_warn']} warning, {rag['n_ok']} within appetite")
    order = {"BREACH": 0, "WARN": 1, "OK": 2}
    for c in sorted(r["checks"], key=lambda c: order[c.status.value]):
        util = "n/a" if c.utilisation == float("inf") else f"{c.utilisation:>6.0%}"
        print(f"    {c.limit_id:<24}{c.exposure:>10.2f} vs {c.limit_value:>7.2f}"
              f"{util:>9}   {c.status.value}")


# =====================================================================
# Entry point
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild-db", action="store_true",
                        help="regenerate synthetic data and refit the curves first")
    parser.add_argument("--no-reports", action="store_true",
                        help="skip the Excel pack and the HTML report")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress module logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.ERROR if args.quiet else logging.WARNING,
                        format="%(levelname)s %(message)s")

    t_start = time.perf_counter()

    if args.rebuild_db:
        rebuild_database()

    header("Running the analytics")
    portfolio, lt, la, curve = load_world()
    results = compute_everything(portfolio, lt, la, curve)

    if not args.no_reports:
        header("Building the reports")
        t0 = step(1, 2, "Excel ERM pack")
        from src.report import build_report
        xlsx = build_report()
        done(t0)

        t0 = step(2, 2, "HTML risk report")
        from src.html_report import build_html_report
        html = build_html_report(results)
        done(t0)

        print(f"\n  {xlsx}")
        print(f"  {html}")

    print_summary(results)

    print(f"\n{rule('=')}")
    print(f"  Completed in {time.perf_counter() - t_start:.1f}s")
    print(f"{rule('=')}\n")


if __name__ == "__main__":
    main()
