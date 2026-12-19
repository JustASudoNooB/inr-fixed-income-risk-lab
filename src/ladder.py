"""KRD-matched swap ladder — the v2 hedge.

Phase 9's single 10Y swap neutralised parallel PV01 but left curve-shape basis
risk, because the net book's exposure is concentrated at 15Y and 30Y while a
10Y swap acts at 10Y. The fix: a LADDER of swaps at the tenors where the
exposure actually lives, each sized so the ladder's combined KRD profile
cancels the book's KRD profile across the whole curve.

Sizing method — constrained least squares:

    minimise  || book_KRD + M @ N ||^2      over notional vector N
    subject to  sum(book_KRD + M @ N) = 0   (exact parallel PV01 match)

where M is the (T x K) matrix of unit-notional swap KRDs at each target tenor,
N is the K-vector of notionals, T = number of KRD target tenors, K = number of
hedge swaps.

Why the constraint matters (learned the hard way):
    An UNCONSTRAINED least-squares fit minimises squared residuals at each
    tenor independently. The SUM of residuals — which is exactly the parallel
    PV01 residual — is not in the objective, so it drifts. In testing, the
    unconstrained ladder overhedged parallel scenarios by ~24% and scored no
    better than the single swap (85.6% vs 85.7% variance reduction).

    Adding the parallel constraint lifts variance reduction to 93.4%. Real ALM
    desks PV01-match first, then KRD-match within that constraint — this is
    that discipline expressed as linear algebra.

Implementation note: the constraint is imposed as a heavily-weighted extra row
in the least-squares system (weight 1e6), which converges to the hard-
constrained solution — verified to match parallel PV01 to 1e-4 % relative error.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from src.curve import NSSParams
from src.hedge import OISSwap, par_swap_rate, swap_value
from src.risk import net_krd_money, key_rate_triangular_bump, KEY_TENORS
from src.stress import SCENARIO_TENORS, run_stress_suite

logger = logging.getLogger(__name__)


# =====================================================================
# Swap KRD
# =====================================================================

def swap_krd_money(
    swap: OISSwap,
    curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
    bump_bps: float = 1.0,
) -> dict[float, float]:
    """Money KRD of a swap at each key tenor: rupee P&L per +1bp at that tenor.

    The bump MUST be the same shape as the one risk.py uses for the book,
    otherwise the two sets of KRDs are measured against different shocks and
    cancelling them leaves a first-order residual.

    That is exactly the bug this replaced. The earlier version put a spike at the
    key tenor and let the scenario grid interpolate it, so a 15Y bump ran
    10Y-15Y-20Y for the swap but 10Y-15Y-30Y for the book. The ladder looked
    PV01-neutral on its own measure while leaving roughly INR 2.4 Cr of
    first-order exposure under a parallel shock - visible as an antisymmetric
    residual (-2.27 Cr up, +2.60 Cr down) where convexity would have been
    symmetric.

    Sign convention: positive means the position gains when that tenor's rate
    falls. Receiver/payer direction is handled inside swap_value, so callers must
    not reapply it.
    """
    krds = {}
    for k in key_tenor_set:
        # Same triangular tent as risk.key_rate_triangular_bump, evaluated on the
        # scenario tenor grid that swap_value interpolates over.
        up_shape = key_rate_triangular_bump(
            SCENARIO_TENORS, float(k), bump_bps, key_tenor_set
        )
        up = {float(t): float(s) * 100.0 for t, s in zip(SCENARIO_TENORS, up_shape)}
        dn = {t: -v for t, v in up.items()}
        v_up = swap_value(swap, curve, up)
        v_dn = swap_value(swap, curve, dn)
        krds[float(k)] = -(v_up - v_dn) / (2.0 * bump_bps)
    return krds


# =====================================================================
# Ladder sizing
# =====================================================================

@dataclass(frozen=True)
class LadderSpec:
    """A solved swap ladder."""
    swaps: list[OISSwap]
    hedge_tenors: tuple[float, ...]
    notionals_inr: tuple[float, ...]   # signed: positive = receiver
    is_receiver: tuple[bool, ...]
    par_rates_pct: tuple[float, ...]
    target_krds: dict[float, float]    # the book KRDs the ladder tries to cancel
    rationale: str


def size_krd_matched_ladder(
    portfolio,
    liab_times: np.ndarray,
    liab_amounts: np.ndarray,
    curve: NSSParams,
    hedge_tenors: Sequence[float] = (5.0, 10.0, 15.0, 30.0),
    target_tenors: Sequence[float] = KEY_TENORS,
) -> LadderSpec:
    """Size a swap ladder so its combined KRDs cancel the net book's KRDs.

    Constrained least squares: minimise per-tenor KRD residual subject to an
    exact parallel-PV01 match. See module docstring for why the constraint is
    essential.

    Default hedge tenors (5Y, 10Y, 15Y, 30Y) cover the belly, the 10Y
    benchmark, and the long end where the liability exposure concentrates.
    """
    hedge_tenors = tuple(float(t) for t in hedge_tenors)
    target_tenors = tuple(float(t) for t in target_tenors)
    K, T = len(hedge_tenors), len(target_tenors)
    if T < K:
        raise ValueError(
            f"Need at least as many target tenors ({T}) as hedge swaps ({K})"
        )

    # Book KRD vector across all target tenors.
    full_net_krd = net_krd_money(portfolio, liab_times, liab_amounts, curve)
    book_krd = np.array([full_net_krd[t] for t in target_tenors])  # (T,)

    # M[i, j] = KRD of swap j at target tenor i, per rupee of notional.
    unit = 1e7  # ₹1 Cr reference notional
    M = np.zeros((T, K))
    par_rates = []
    for j, t_hedge in enumerate(hedge_tenors):
        par = par_swap_rate(t_hedge, curve)
        par_rates.append(par)
        probe = OISSwap(
            tenor_years=t_hedge, notional_inr=unit,
            fixed_rate_pct=par, is_receiver=True,
        )
        probe_krd = swap_krd_money(probe, curve, key_tenor_set=target_tenors)
        for i, t_book in enumerate(target_tenors):
            M[i, j] = probe_krd[t_book] / unit

    # Augmented system: standard rows + heavily-weighted parallel-sum row.
    W = 1e6
    parallel_row = M.sum(axis=0)                       # (K,)
    M_aug = np.vstack([M, W * parallel_row.reshape(1, -1)])   # (T+1, K)
    b_aug = np.concatenate([-book_krd, [-W * book_krd.sum()]])

    notionals, *_ = np.linalg.lstsq(M_aug, b_aug, rcond=None)

    swaps, is_recv = [], []
    for t_hedge, par, n in zip(hedge_tenors, par_rates, notionals):
        receiver = bool(n >= 0)
        swaps.append(OISSwap(
            tenor_years=t_hedge, notional_inr=abs(float(n)),
            fixed_rate_pct=par, is_receiver=receiver,
        ))
        is_recv.append(receiver)

    rationale = (
        f"KRD-matched ladder (constrained LSQ over {T} target tenors): " +
        ", ".join(
            f"{t:g}Y {'recv' if r else 'pay'} INR {abs(n)/1e7:.1f}Cr @ {par:.3f}%"
            for t, n, r, par in zip(hedge_tenors, notionals, is_recv, par_rates)
        )
    )

    return LadderSpec(
        swaps=swaps,
        hedge_tenors=hedge_tenors,
        notionals_inr=tuple(float(n) for n in notionals),
        is_receiver=tuple(is_recv),
        par_rates_pct=tuple(par_rates),
        target_krds={t: float(k) for t, k in zip(target_tenors, book_krd)},
        rationale=rationale,
    )


# =====================================================================
# Stress with ladder overlay
# =====================================================================

def ladder_scenario_pnl(ladder: LadderSpec, curve: NSSParams, shocks: dict) -> float:
    """Total P&L across all swaps in the ladder under a scenario."""
    total = 0.0
    for swap in ladder.swaps:
        total += swap_value(swap, curve, shocks) - swap_value(swap, curve, None)
    return total


def run_ladder_stress(
    portfolio, liab_times, liab_amounts, curve, suite, ladder: LadderSpec,
) -> pd.DataFrame:
    """Run the stress suite with the ladder overlaid."""
    unhedged = run_stress_suite(portfolio, liab_times, liab_amounts, curve, suite)
    pnls = [
        ladder_scenario_pnl(ladder, curve, suite[r["scenario_id"]]["shocks"])
        for _, r in unhedged.iterrows()
    ]
    out = unhedged.copy()
    out["hedge_pnl"] = pnls
    out["net_pnl_hedged"] = out["net_pnl"] + out["hedge_pnl"]
    return out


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
    from src.hedge import (
        size_hedge_to_neutralize_pv01, run_hedged_stress, hedge_effectiveness,
    )
    from src.risk import portfolio_pv01, cashflow_pv01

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

    ladder = size_krd_matched_ladder(portfolio, lt, la, p)
    print("LADDER COMPOSITION")
    print("=" * 72)
    for t, n, r, par in zip(ladder.hedge_tenors, ladder.notionals_inr,
                            ladder.is_receiver, ladder.par_rates_pct):
        print(f"  {t:>4.0f}Y {'receiver' if r else 'payer   '}: "
              f"INR {abs(n)/1e7:>7.2f} Cr at par {par:.3f}%")

    pc1 = pca_factor_shock(run_pca(load_daily_changes(), 3), 0, 1.0)
    suite = build_scenario_suite(pca_pc1_shock=pc1)

    net_pv01 = portfolio_pv01(portfolio, p) - cashflow_pv01(lt, la, p)
    single = size_hedge_to_neutralize_pv01(net_pv01, p, hedge_tenor=10.0)
    single_df = run_hedged_stress(portfolio, lt, la, p, suite, single)
    single_eff = hedge_effectiveness(single_df)

    ladder_df = run_ladder_stress(portfolio, lt, la, p, suite, ladder)
    ladder_eff = hedge_effectiveness(ladder_df)

    print("\nSTRESS COMPARISON (net equity P&L, INR Cr)")
    print("=" * 72)
    print(f"{'Scenario':<22}{'Unhedged':>12}{'Single 10Y':>14}{'Ladder':>12}")
    print("-" * 72)
    for i in range(len(ladder_df)):
        print(f"  {ladder_df.iloc[i]['scenario_id']:<20}"
              f"{ladder_df.iloc[i]['net_pnl']/1e7:>12.3f}"
              f"{single_df.iloc[i]['net_pnl_hedged']/1e7:>14.3f}"
              f"{ladder_df.iloc[i]['net_pnl_hedged']/1e7:>12.3f}")
    print("=" * 72)
    print(f"\nVariance reduction:  single {single_eff['variance_reduction']*100:5.1f}%"
          f"   ladder {ladder_eff['variance_reduction']*100:5.1f}%")
    print(f"Net P&L std (Cr):    unhedged {single_eff['std_unhedged']/1e7:.2f}"
          f"   single {single_eff['std_hedged']/1e7:.2f}"
          f"   ladder {ladder_eff['std_hedged']/1e7:.2f}")
    print(f"Worst residual:      single INR {single_eff['worst_residual_pnl']/1e7:+.2f} Cr"
          f"   ladder INR {ladder_eff['worst_residual_pnl']/1e7:+.2f} Cr")
