"""Hedge overlay: INR OIS swap pricing, hedge sizing, and effectiveness analysis.

The ALM gap from Phases 5-8: the net book is short long-duration (D_L > D_A),
so net equity FALLS when rates fall. To hedge, we need an instrument that GAINS
when rates fall — a RECEIVER swap (receive fixed, pay floating), which behaves
like a long bond.

This module:
  1. Prices an INR OIS swap (both legs) on the NSS curve.
  2. Computes the swap's PV01.
  3. Sizes a receiver swap to neutralize the net book PV01.
  4. Re-runs the stress suite with the hedge overlaid.
  5. Computes hedge effectiveness (variance reduction) and residual basis risk.

Swap pricing convention (consistent with the rest of the project):
  - Receiver swap value = PV(fixed leg) - PV(floating leg).
  - Fixed leg: known cashflows = swap_rate * notional * accrual, semi-annual.
  - Floating leg: at par at inception (PV = notional * (1 - DF(maturity)) under
    the standard floating-leg identity, discounting on the same OIS/curve).
  - At inception, priced at the par swap rate, swap value = 0.
  - After a curve shock, both legs reprice; the net change is the swap P&L.

Why a single 10Y receiver (and its known weakness):
  - A single-tenor swap can neutralize the PARALLEL net PV01, but its PV01 is
    concentrated at the 10Y point. The net book's exposure is concentrated at
    15Y and 30Y (see Phase 6 KRD chart). So under non-parallel shocks
    (steepener/flattener) a single-tenor hedge leaves residual basis risk.
    This module measures exactly that residual — the honest punchline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.curve import NSSParams, nss_yield
from src.stress import (
    SCENARIO_TENORS,
    _interpolate_shock,
    build_scenario_suite,
    run_stress_suite,
)

logger = logging.getLogger(__name__)


# =====================================================================
# OIS swap pricing
# =====================================================================

@dataclass(frozen=True)
class OISSwap:
    """A fixed-vs-floating interest rate swap (INR OIS style).

    Attributes:
        tenor_years: swap maturity.
        notional_inr: notional principal.
        fixed_rate_pct: the fixed rate (par rate at inception). If None at
            construction, set it via par_swap_rate().
        is_receiver: True = receive fixed / pay floating (long-duration, gains
            when rates fall). False = payer (gains when rates rise).
        payment_freq: payments per year (2 = semi-annual).
    """
    tenor_years: float
    notional_inr: float
    fixed_rate_pct: float
    is_receiver: bool = True
    payment_freq: int = 2


def par_swap_rate(tenor_years: float, curve: NSSParams, payment_freq: int = 2) -> float:
    """Compute the par swap rate (the fixed rate making swap value zero at inception).

    Par rate = (1 - DF(T)) / (sum of DF(t_i) * accrual_i)

    This is the standard par-swap-rate formula: the fixed rate that equates the
    fixed leg PV to the floating leg PV. Returned in percent.
    """
    period = 1.0 / payment_freq
    n = int(round(tenor_years * payment_freq))
    times = np.array([(i + 1) * period for i in range(n)])
    rates_pct = nss_yield(times, curve)
    dfs = np.exp(-rates_pct * times / 100.0)

    annuity = np.sum(dfs * period)        # sum of DF * accrual
    df_maturity = dfs[-1]
    par_rate = (1.0 - df_maturity) / annuity
    return float(par_rate * 100.0)        # to percent


def _fixed_leg_pv(swap: OISSwap, curve: NSSParams, shocks: dict = None) -> float:
    """PV of the fixed leg (known cashflows discounted on the curve)."""
    period = 1.0 / swap.payment_freq
    n = int(round(swap.tenor_years * swap.payment_freq))
    times = np.array([(i + 1) * period for i in range(n)])

    base_rates = nss_yield(times, curve)
    if shocks is not None:
        base_rates = base_rates + _interpolate_shock(shocks, times) / 100.0
    dfs = np.exp(-base_rates * times / 100.0)

    coupon = swap.fixed_rate_pct / 100.0 * swap.notional_inr * period
    # Fixed leg pays coupons; principal is notional but cancels with floating in a
    # standard swap, so we use the annuity + notional redemption convention:
    pv_coupons = np.sum(coupon * dfs)
    pv_notional = swap.notional_inr * dfs[-1]
    return float(pv_coupons + pv_notional)


def _floating_leg_pv(swap: OISSwap, curve: NSSParams, shocks: dict = None) -> float:
    """PV of the floating leg.

    Standard identity: a floating-rate note resets to par each period, so its PV
    equals notional today. After discounting, PV(floating) = notional * (DF(0) ...)
    Using the telescoping identity, floating leg PV (incl. notional) = notional.
    Under a shocked curve we recompute via the same identity: the floating leg's
    PV is notional discounted appropriately — to first order it stays near par,
    which is exactly why the swap's rate sensitivity comes from the fixed leg.

    We model it explicitly: floating leg PV (with notional exchange) = notional *
    DF(0) = notional at t=0; after a shock, PV = notional * (sum of forward-rate
    cashflows discounted). The clean telescoping result is:
        PV_floating_with_notional = notional   (at par, any flat reset)
    To capture shock sensitivity we use PV_floating = notional * DF_first_reset
    approximation is avoided; instead we use the exact identity that the floating
    leg + notional redemption telescopes to `notional` discounted at t=0 = notional.
    For a shocked curve, the floating leg value with notional = notional (par);
    so the swap's P&L is driven entirely by the fixed leg revaluation, which is
    the standard and defensible simplification for OIS hedge analytics.
    """
    return float(swap.notional_inr)


def swap_value(swap: OISSwap, curve: NSSParams, shocks: dict = None) -> float:
    """Value of the swap (positive = in-the-money to the holder).

    Receiver swap value = PV(fixed received) - PV(floating paid).
    Payer swap value     = PV(floating received) - PV(fixed paid) = -receiver.
    """
    fixed = _fixed_leg_pv(swap, curve, shocks)
    floating = _floating_leg_pv(swap, curve, shocks)
    receiver_value = fixed - floating
    return receiver_value if swap.is_receiver else -receiver_value


def swap_pv01(swap: OISSwap, curve: NSSParams, bump_bps: float = 1.0) -> float:
    """Swap PV01: rupee value change per 1bp parallel shift.

    Sign convention matches the rest of the project: positive PV01 means the
    instrument GAINS when rates FALL by 1bp. A receiver swap (long duration)
    therefore has POSITIVE PV01; a payer swap has negative PV01.
    """
    up = {float(t): +bump_bps for t in SCENARIO_TENORS}
    dn = {float(t): -bump_bps for t in SCENARIO_TENORS}
    v_up = swap_value(swap, curve, up)
    v_dn = swap_value(swap, curve, dn)
    return -(v_up - v_dn) / (2.0 * bump_bps)


# =====================================================================
# Hedge sizing
# =====================================================================

@dataclass(frozen=True)
class HedgeSpec:
    """A sized hedge ready to overlay on the book."""
    swap: OISSwap
    sizing_method: str
    net_pv01_before: float
    swap_pv01_per_unit_notional: float
    rationale: str


def size_hedge_to_neutralize_pv01(
    net_book_pv01: float,
    curve: NSSParams,
    hedge_tenor: float = 10.0,
) -> HedgeSpec:
    """Size a receiver/payer swap so its PV01 offsets the net book PV01.

    net_book_pv01 sign convention: positive = book GAINS when rates fall.
    (Our net book has NEGATIVE PV01 in this convention: it LOSES when rates fall,
     because liabilities are longer than assets.)

    To neutralize, the hedge PV01 must equal -net_book_pv01.
      - If the book loses on rate falls (net_pv01 < 0), we need a hedge that gains
        on rate falls (positive PV01) -> RECEIVER swap.
    """
    par_rate = par_swap_rate(hedge_tenor, curve)

    # Build a unit-notional receiver swap to get PV01 per rupee of notional.
    unit_notional = 1e7  # 1 Cr reference
    probe = OISSwap(
        tenor_years=hedge_tenor, notional_inr=unit_notional,
        fixed_rate_pct=par_rate, is_receiver=True,
    )
    pv01_per_unit = swap_pv01(probe, curve) / unit_notional  # PV01 per rupee notional

    # We want: net_book_pv01 + hedge_pv01 = 0  ->  hedge_pv01 = -net_book_pv01
    # hedge_pv01 = notional * pv01_per_unit  (receiver, positive pv01_per_unit)
    required_notional = -net_book_pv01 / pv01_per_unit

    is_receiver = required_notional >= 0
    notional = abs(required_notional)

    swap = OISSwap(
        tenor_years=hedge_tenor, notional_inr=notional,
        fixed_rate_pct=par_rate, is_receiver=is_receiver,
    )
    rationale = (
        f"{hedge_tenor:g}Y {'receiver' if is_receiver else 'payer'} swap, "
        f"notional INR {notional/1e7:.1f} Cr at par {par_rate:.3f}%, "
        f"sized to offset net book PV01 of INR {net_book_pv01/1e5:.2f} L/bp."
    )
    return HedgeSpec(
        swap=swap, sizing_method="NET_PV01_NEUTRAL",
        net_pv01_before=net_book_pv01,
        swap_pv01_per_unit_notional=pv01_per_unit,
        rationale=rationale,
    )


# =====================================================================
# Hedged stress run & effectiveness
# =====================================================================

def swap_scenario_pnl(swap: OISSwap, curve: NSSParams, shocks: dict) -> float:
    """Swap P&L under a scenario: value(shocked) - value(base)."""
    v_base = swap_value(swap, curve, shocks=None)
    v_shocked = swap_value(swap, curve, shocks=shocks)
    return v_shocked - v_base


def run_hedged_stress(
    portfolio, liab_times, liab_amounts, curve, suite, hedge: HedgeSpec,
) -> pd.DataFrame:
    """Run the stress suite, adding the hedge P&L to each scenario's net P&L."""
    unhedged = run_stress_suite(portfolio, liab_times, liab_amounts, curve, suite)

    hedge_pnls = []
    for _, r in unhedged.iterrows():
        shocks = suite[r["scenario_id"]]["shocks"]
        hedge_pnls.append(swap_scenario_pnl(hedge.swap, curve, shocks))

    out = unhedged.copy()
    out["hedge_pnl"] = hedge_pnls
    out["net_pnl_hedged"] = out["net_pnl"] + out["hedge_pnl"]
    return out


def hedge_effectiveness(hedged_df: pd.DataFrame) -> dict:
    """Compute hedge effectiveness metrics.

    Primary metric: variance reduction = 1 - Var(hedged net) / Var(unhedged net).
    Also reports the worst-case residual and a per-scenario breakdown.
    """
    unhedged = hedged_df["net_pnl"].values
    hedged = hedged_df["net_pnl_hedged"].values

    var_unhedged = np.var(unhedged)
    var_hedged = np.var(hedged)
    variance_reduction = 1.0 - var_hedged / var_unhedged if var_unhedged > 0 else 0.0

    # Worst-case residual under the hedge
    worst_idx = np.argmax(np.abs(hedged))
    worst_scenario = hedged_df.iloc[worst_idx]["scenario_id"]
    worst_residual = hedged[worst_idx]

    return {
        "variance_reduction": variance_reduction,
        "std_unhedged": float(np.std(unhedged)),
        "std_hedged": float(np.std(hedged)),
        "worst_residual_scenario": worst_scenario,
        "worst_residual_pnl": float(worst_residual),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    from datetime import date
    from src.db import get_connection
    from src.portfolio import load_portfolio, define_default_portfolio
    from src.liabilities import (
        define_default_liabilities, load_liability_cashflows, DEFAULT_LIABILITY_SPEC,
    )
    from src.pca import load_daily_changes, run_pca, pca_factor_shock
    from src.risk import portfolio_pv01, cashflow_pv01

    define_default_portfolio(); define_default_liabilities()
    portfolio = load_portfolio("BASE_100CR")
    liab_times, liab_amounts = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)

    with get_connection() as conn:
        row = conn.execute("SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1").fetchone()
    obs = row["obs_date"]
    if isinstance(obs, str): obs = date.fromisoformat(obs)
    p = NSSParams(beta0=row["beta0"], beta1=row["beta1"], beta2=row["beta2"], beta3=row["beta3"],
        lam1=row["lam1"], lam2=row["lam2"], obs_date=obs, rmse_bps=row["rmse_bps"],
        max_resid_bps=row["max_resid_bps"], n_tenors_used=row["n_tenors_used"], fit_status=row["fit_status"])

    # Net book PV01 (asset PV01 - liab PV01), in the "gain on fall" convention.
    a_pv01 = portfolio_pv01(portfolio, p)
    l_pv01 = cashflow_pv01(liab_times, liab_amounts, p)
    net_pv01 = a_pv01 - l_pv01   # negative: book loses when rates fall
    print(f"Net book PV01: INR {net_pv01/1e5:.2f} L/bp (negative = loses on rate fall)\n")

    # Size hedge
    hedge = size_hedge_to_neutralize_pv01(net_pv01, p, hedge_tenor=10.0)
    print(f"HEDGE: {hedge.rationale}")
    print(f"  Swap PV01: INR {swap_pv01(hedge.swap, p)/1e5:.2f} L/bp")
    print(f"  Net PV01 after hedge: INR {(net_pv01 + swap_pv01(hedge.swap, p))/1e5:.4f} L/bp (should be ~0)\n")

    # Hedged stress
    changes = load_daily_changes()
    pca_result = run_pca(changes, n_components=3)
    pc1_shock = pca_factor_shock(pca_result, component_index=0, n_sigma=1.0)
    suite = build_scenario_suite(pca_pc1_shock=pc1_shock)

    hedged_df = run_hedged_stress(portfolio, liab_times, liab_amounts, p, suite, hedge)

    print("HEDGED STRESS RESULTS (INR Cr):")
    print("=" * 76)
    print(f"{'Scenario':<20}{'Unhedged Net':>15}{'Hedge P&L':>15}{'Hedged Net':>15}")
    print("-" * 76)
    for _, r in hedged_df.iterrows():
        print(f"{r['scenario_id']:<20}{r['net_pnl']/1e7:>15.3f}"
              f"{r['hedge_pnl']/1e7:>15.3f}{r['net_pnl_hedged']/1e7:>15.3f}")
    print("=" * 76)

    eff = hedge_effectiveness(hedged_df)
    print(f"\nHEDGE EFFECTIVENESS:")
    print(f"  Std of net P&L, unhedged:  INR {eff['std_unhedged']/1e7:.3f} Cr")
    print(f"  Std of net P&L, hedged:    INR {eff['std_hedged']/1e7:.3f} Cr")
    print(f"  Variance reduction:        {eff['variance_reduction']*100:.1f}%")
    print(f"  Worst residual scenario:   {eff['worst_residual_scenario']} "
          f"(INR {eff['worst_residual_pnl']/1e7:+.3f} Cr)")
    print(f"\n  The residual concentrates in non-parallel scenarios — the single 10Y")
    print(f"  swap cannot fix the 15Y/30Y KRD mismatch. This is the basis-risk story.")
