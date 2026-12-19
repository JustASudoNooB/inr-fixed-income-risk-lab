"""Collateral adequacy and liquidity coverage under stress.

Why this sits alongside the hedge modules
-----------------------------------------
A swap overlay is not free of consequences once it is on. Swaps are margined:
when rates move against the hedge the position owes variation margin, in cash or
eligible securities, usually the next business day. So the act of hedging
converts market risk into a liquidity obligation.

That obligation is largest in exactly the scenarios the hedge was bought for. A
book can be perfectly hedged on a mark-to-market basis and still fail, if it
cannot find the collateral on the day the margin call lands.

This module measures three things:

    collateral adequacy   eligible assets after haircut, against margin owed
    collateral erosion    the same, with haircuts widening as they do in a crisis
    liquidity coverage    liquid assets against 30-day net outflows, LCR-style

Conventions
-----------
Haircuts rise with maturity, because a longer bond can lose more before a
counterparty can liquidate it. The levels here follow the shape of standard
central-bank and CCP schedules rather than any single published table, and they
widen in stress, which is the pro-cyclicality that makes collateral risk bite.

A coverage ratio of 1.0 means assets exactly meet the obligation. Below 1.0 is a
shortfall. The convention matches Basel's LCR, where 100% is the floor rather
than a comfortable place to sit.

What this is not
----------------
Not a full LCR calculation. Basel's LCR has run-off factors by deposit and
counterparty type, caps on Level 2 assets, and treatment of inflows that has no
analogue in an insurance investment book. What is modelled here is the part that
matters for an ALM hedge programme: can the book fund its margin calls without
selling the assets that back its liabilities.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.curve import NSSParams, nss_yield
from src.pricing import generate_cashflows
from src.stress import SCENARIO_TENORS, _interpolate_shock

logger = logging.getLogger(__name__)


# =====================================================================
# Haircut schedule
# =====================================================================

# Maturity bucket upper bound -> haircut in normal conditions.
BASE_HAIRCUTS: dict[float, float] = {
    1.0: 0.005,
    5.0: 0.020,
    10.0: 0.040,
    20.0: 0.060,
    100.0: 0.080,
}

# Multiplier applied to every haircut in a collateral-erosion scenario. Haircuts
# widening when markets fall is the pro-cyclical part: the collateral is worth
# less precisely when more of it is demanded.
STRESS_HAIRCUT_MULTIPLE = 2.0


def haircut_for_maturity(maturity_years: float, stressed: bool = False) -> float:
    """Haircut applied to a bond of the given remaining maturity."""
    for upper in sorted(BASE_HAIRCUTS):
        if maturity_years <= upper:
            h = BASE_HAIRCUTS[upper]
            break
    else:
        h = max(BASE_HAIRCUTS.values())
    return min(h * (STRESS_HAIRCUT_MULTIPLE if stressed else 1.0), 1.0)


# =====================================================================
# Collateral value
# =====================================================================

def _bond_mv(bond, notional_inr: float, curve: NSSParams, shocks: dict | None = None) -> float:
    times, amounts = generate_cashflows(bond)
    scaled = amounts * (notional_inr / bond.face_value)
    rates = nss_yield(times, curve)
    if shocks is not None:
        rates = rates + _interpolate_shock(shocks, times) / 100.0
    return float(np.sum(scaled * np.exp(-rates * times / 100.0)))


def eligible_collateral(
    portfolio,
    curve: NSSParams,
    shocks: dict | None = None,
    stressed_haircuts: bool = False,
) -> dict:
    """Post-haircut value of the bond portfolio as collateral.

    Returns the market value, the haircut taken, and the value a counterparty
    would actually advance against it.
    """
    gross = 0.0
    after = 0.0
    by_holding = []
    for h in portfolio.holdings:
        mv = _bond_mv(h.bond, h.notional_inr, curve, shocks)
        hc = haircut_for_maturity(h.bond.maturity_years, stressed_haircuts)
        gross += mv
        after += mv * (1.0 - hc)
        by_holding.append({
            "instrument": h.instrument_id,
            "maturity_years": h.bond.maturity_years,
            "market_value": mv,
            "haircut": hc,
            "collateral_value": mv * (1.0 - hc),
        })
    return {
        "gross_market_value": gross,
        "collateral_value": after,
        "haircut_cost": gross - after,
        "effective_haircut": (gross - after) / gross if gross else 0.0,
        "by_holding": by_holding,
    }


# =====================================================================
# Margin on the hedge
# =====================================================================

def variation_margin_required(hedge_swaps: Sequence, curve: NSSParams, shocks: dict) -> float:
    """Collateral the hedge would owe under a scenario.

    Variation margin tracks mark-to-market. A loss on the swap position is
    margin the book must post; a gain is margin it receives. Only losses create
    an obligation, so gains are floored at zero rather than netted across
    counterparties, which is the conservative reading.
    """
    from src.hedge import swap_value

    pnl = 0.0
    for swap in hedge_swaps:
        pnl += swap_value(swap, curve, shocks) - swap_value(swap, curve, None)
    return max(-pnl, 0.0)


# =====================================================================
# Adequacy and coverage
# =====================================================================

@dataclass(frozen=True)
class CollateralPosition:
    scenario_id: str
    margin_required: float
    collateral_available: float
    coverage_ratio: float
    surplus_or_shortfall: float
    effective_haircut: float
    stressed_haircuts: bool


def assess_collateral(
    portfolio,
    curve: NSSParams,
    hedge_swaps: Sequence,
    scenario_id: str,
    shocks: dict,
    stressed_haircuts: bool = False,
) -> CollateralPosition:
    """Can the book meet its margin call under this scenario?

    Both sides move together: the scenario that generates the margin call also
    reprices the assets pledged against it, and in an erosion scenario widens the
    haircut on top. All three effects are applied.
    """
    margin = variation_margin_required(hedge_swaps, curve, shocks)
    coll = eligible_collateral(portfolio, curve, shocks, stressed_haircuts)
    avail = coll["collateral_value"]
    ratio = (avail / margin) if margin > 0 else float("inf")
    return CollateralPosition(
        scenario_id=scenario_id,
        margin_required=margin,
        collateral_available=avail,
        coverage_ratio=ratio,
        surplus_or_shortfall=avail - margin,
        effective_haircut=coll["effective_haircut"],
        stressed_haircuts=stressed_haircuts,
    )


def liability_outflows_within(liab_times: np.ndarray, liab_amounts: np.ndarray,
                              horizon_years: float = 30.0 / 365.0) -> float:
    """Liability payments falling due inside the horizon, undiscounted.

    For a deferred annuity this is usually zero, which is the point: the
    near-term liquidity risk of a hedged deferred book comes from the hedge, not
    from the policyholders.
    """
    return float(np.sum(liab_amounts[liab_times <= horizon_years]))


@dataclass(frozen=True)
class LiquidityCoverage:
    scenario_id: str
    liquid_assets: float
    margin_outflow: float
    liability_outflow: float
    net_outflows: float
    coverage_ratio: float
    passes: bool


def assess_liquidity(
    portfolio,
    liab_times: np.ndarray,
    liab_amounts: np.ndarray,
    curve: NSSParams,
    hedge_swaps: Sequence,
    scenario_id: str,
    shocks: dict,
    stressed_haircuts: bool = False,
    horizon_years: float = 30.0 / 365.0,
    minimum_ratio: float = 1.0,
) -> LiquidityCoverage:
    """LCR-style coverage over a 30-day horizon under a scenario.

    Liquid assets are the post-haircut bond portfolio. Net outflows are the
    margin call plus any liability payments falling due in the window.
    """
    coll = eligible_collateral(portfolio, curve, shocks, stressed_haircuts)
    margin = variation_margin_required(hedge_swaps, curve, shocks)
    liab_out = liability_outflows_within(liab_times, liab_amounts, horizon_years)
    net_out = margin + liab_out
    ratio = (coll["collateral_value"] / net_out) if net_out > 0 else float("inf")
    return LiquidityCoverage(
        scenario_id=scenario_id,
        liquid_assets=coll["collateral_value"],
        margin_outflow=margin,
        liability_outflow=liab_out,
        net_outflows=net_out,
        coverage_ratio=ratio,
        passes=ratio >= minimum_ratio,
    )


def run_collateral_suite(
    portfolio,
    liab_times: np.ndarray,
    liab_amounts: np.ndarray,
    curve: NSSParams,
    hedge_swaps: Sequence,
    suite: dict,
    stressed_haircuts: bool = False,
) -> "pd.DataFrame":
    """Collateral and liquidity position across every scenario."""
    import pandas as pd

    rows = []
    for sid, spec in suite.items():
        c = assess_collateral(portfolio, curve, hedge_swaps, sid, spec["shocks"], stressed_haircuts)
        l = assess_liquidity(portfolio, liab_times, liab_amounts, curve, hedge_swaps,
                             sid, spec["shocks"], stressed_haircuts)
        rows.append({
            "scenario_id": sid,
            "margin_required": c.margin_required,
            "collateral_available": c.collateral_available,
            "collateral_coverage": c.coverage_ratio,
            "liquidity_coverage": l.coverage_ratio,
            "effective_haircut": c.effective_haircut,
            "passes": l.passes,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    from datetime import date
    from src.db import get_connection
    from src.portfolio import load_portfolio, define_default_portfolio
    from src.liabilities import (
        define_default_liabilities, load_liability_cashflows, DEFAULT_LIABILITY_SPEC,
    )
    from src.pca import load_daily_changes, run_pca, pca_factor_shock
    from src.stress import build_scenario_suite
    from src.ladder import size_krd_matched_ladder

    define_default_portfolio(); define_default_liabilities()
    portfolio = load_portfolio("BASE_100CR")
    lt, la = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)

    with get_connection() as conn:
        row = conn.execute("SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1").fetchone()
    obs = row["obs_date"]
    if isinstance(obs, str):
        obs = date.fromisoformat(obs)
    p = NSSParams(
        beta0=row["beta0"], beta1=row["beta1"], beta2=row["beta2"], beta3=row["beta3"],
        lam1=row["lam1"], lam2=row["lam2"], obs_date=obs, rmse_bps=row["rmse_bps"],
        max_resid_bps=row["max_resid_bps"], n_tenors_used=row["n_tenors_used"],
        fit_status=row["fit_status"],
    )

    suite = build_scenario_suite(
        pca_pc1_shock=pca_factor_shock(run_pca(load_daily_changes(), 3), 0, 1.0)
    )
    ladder = size_krd_matched_ladder(portfolio, lt, la, p)

    base = eligible_collateral(portfolio, p)
    print("COLLATERAL BASE POSITION")
    print("=" * 72)
    print(f"  Gross market value      INR {base['gross_market_value']/1e7:>8.2f} Cr")
    print(f"  Value after haircut     INR {base['collateral_value']/1e7:>8.2f} Cr")
    print(f"  Effective haircut       {base['effective_haircut']:>11.2%}")

    for stressed in (False, True):
        label = "STRESSED HAIRCUTS (erosion)" if stressed else "NORMAL HAIRCUTS"
        df = run_collateral_suite(portfolio, lt, la, p, ladder.swaps, suite, stressed)
        print(f"\n{label}")
        print("=" * 72)
        print(f"{'Scenario':<20}{'Margin (Cr)':>13}{'Collateral (Cr)':>18}{'Coverage':>11}{'LCR':>9}")
        print("-" * 72)
        for _, r in df.iterrows():
            cov = "n/a" if np.isinf(r["collateral_coverage"]) else f"{r['collateral_coverage']:.1f}x"
            lcr = "n/a" if np.isinf(r["liquidity_coverage"]) else f"{r['liquidity_coverage']:.1f}x"
            print(f"{r['scenario_id']:<20}{r['margin_required']/1e7:>13.2f}"
                  f"{r['collateral_available']/1e7:>18.2f}{cov:>11}{lcr:>9}")
        worst = df.loc[df["collateral_coverage"].idxmin()]
        print(f"\n  Tightest: {worst['scenario_id']} at "
              f"{worst['collateral_coverage']:.1f}x cover on a "
              f"INR {worst['margin_required']/1e7:.2f} Cr call")
