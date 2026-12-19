"""Key-rate convexity: the second-order rate risk a duration hedge leaves behind.

Why this module exists
----------------------
Everything in risk.py is first-order. PV01, duration and key-rate duration all
measure the slope of the price/yield relationship. A hedge sized off those
measures is matched to first order and no further.

The ladder in ladder.py matches net PV01 to 1e-4 % and cancels key-rate
durations across six buckets. Yet the parallel +/-100bp scenarios still leave a
residual of roughly INR 2.3-2.6 Cr. That residual is not an error in the hedge.
It is curvature: the second derivative, which the hedge never targeted.

This module measures it.

Definitions
-----------
Effective convexity of a cash-flow stream, from a symmetric revaluation:

    C = [PV(+dy) + PV(-dy) - 2*PV(0)] / (PV(0) * dy^2)

Key-rate convexity applies the same second difference to a triangular bump at a
single key tenor, holding the rest of the curve still - the same bump shape used
for key-rate duration in risk.py, so the two ladders are directly comparable:

    C_k = [PV(+dy at k) + PV(-dy at k) - 2*PV(0)] / (PV(0) * dy^2)

Money convexity drops the division by PV, giving rupees rather than a ratio, and
the second-order P&L contribution of a shock of size dy is:

    P&L_2nd = 0.5 * C_money * dy^2

An honest caveat, worth stating before anyone asks
--------------------------------------------------
Key-rate durations sum to modified duration exactly. Key-rate convexities do
NOT sum to total convexity, because total convexity also contains cross-terms
d2PV/dy_i dy_j between tenors, and the diagonal second derivatives measured here
miss them. The gap is measured and reported by `convexity_cross_term`, rather
than being quietly ignored.

Bump size
---------
Convexity is a second difference, so it is far more sensitive to numerical noise
than duration. A 1bp bump makes the numerator a difference of nearly equal
numbers and the result becomes unstable. 25bp is used throughout - large enough
for a clean signal, small enough that higher-order terms stay negligible.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.curve import NSSParams, nss_yield
from src.pricing import generate_cashflows
from src.risk import KEY_TENORS, key_rate_shifted_rates, parallel_shifted_rates

logger = logging.getLogger(__name__)


# A second difference needs a wider bump than a first difference to stay
# numerically stable. See module docstring.
DEFAULT_CONVEXITY_BUMP_BPS = 25.0


# =====================================================================
# Cash-flow level
# =====================================================================

def _pv_at_rates(times: np.ndarray, amounts: np.ndarray, rates_pct: np.ndarray) -> float:
    return float(np.sum(amounts * np.exp(-rates_pct * times / 100.0)))


def _pv_base(times: np.ndarray, amounts: np.ndarray, curve: NSSParams) -> float:
    return _pv_at_rates(times, amounts, nss_yield(times, curve))


def cashflow_convexity(
    times: np.ndarray,
    amounts: np.ndarray,
    curve: NSSParams,
    bump_bps: float = DEFAULT_CONVEXITY_BUMP_BPS,
) -> float:
    """Total (parallel) effective convexity, as a ratio: (1/PV) * d2PV/dy2.

    Positive for any stream of fixed positive cash flows, and larger the longer
    and more dispersed those cash flows are.
    """
    pv0 = _pv_base(times, amounts, curve)
    pv_up = _pv_at_rates(times, amounts, parallel_shifted_rates(curve, +bump_bps, times))
    pv_dn = _pv_at_rates(times, amounts, parallel_shifted_rates(curve, -bump_bps, times))
    dy = bump_bps / 10000.0
    return (pv_up + pv_dn - 2.0 * pv0) / (pv0 * dy ** 2)


def cashflow_key_rate_convexity(
    times: np.ndarray,
    amounts: np.ndarray,
    curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
    bump_bps: float = DEFAULT_CONVEXITY_BUMP_BPS,
) -> dict[float, float]:
    """Convexity ratio per key tenor, using the same triangular bump as the KRD ladder."""
    pv0 = _pv_base(times, amounts, curve)
    dy = bump_bps / 10000.0
    out = {}
    for k in key_tenor_set:
        up = key_rate_shifted_rates(curve, k, +bump_bps, times, key_tenor_set)
        dn = key_rate_shifted_rates(curve, k, -bump_bps, times, key_tenor_set)
        pv_up = _pv_at_rates(times, amounts, up)
        pv_dn = _pv_at_rates(times, amounts, dn)
        out[float(k)] = (pv_up + pv_dn - 2.0 * pv0) / (pv0 * dy ** 2)
    return out


def cashflow_key_rate_convexity_money(
    times: np.ndarray,
    amounts: np.ndarray,
    curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
    bump_bps: float = DEFAULT_CONVEXITY_BUMP_BPS,
) -> dict[float, float]:
    """Convexity per key tenor in rupees: d2PV/dy2, no division by PV.

    Money convexity is additive across positions, which is what makes it usable
    for a book. The ratio version is not.
    """
    pv0 = _pv_base(times, amounts, curve)
    ratios = cashflow_key_rate_convexity(times, amounts, curve, key_tenor_set, bump_bps)
    return {k: v * pv0 for k, v in ratios.items()}


# =====================================================================
# Portfolio and liability level
# =====================================================================

def portfolio_key_rate_convexity_money(
    portfolio,
    curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
    bump_bps: float = DEFAULT_CONVEXITY_BUMP_BPS,
) -> dict[float, float]:
    """Money key-rate convexity for the asset book, summed over holdings."""
    total = {float(k): 0.0 for k in key_tenor_set}
    for h in portfolio.holdings:
        times, amounts = generate_cashflows(h.bond)
        scaled = amounts * (h.notional_inr / h.bond.face_value)
        krc = cashflow_key_rate_convexity_money(times, scaled, curve, key_tenor_set, bump_bps)
        for k in key_tenor_set:
            total[float(k)] += krc[float(k)]
    return total


def net_key_rate_convexity_money(
    portfolio,
    liab_times: np.ndarray,
    liab_amounts: np.ndarray,
    curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
    bump_bps: float = DEFAULT_CONVEXITY_BUMP_BPS,
) -> dict[float, float]:
    """Net (assets minus liabilities) money key-rate convexity.

    Negative at a tenor means the liability is more convex there than the assets,
    so surplus loses on a large move in that part of the curve in either
    direction. That is the shape of the residual risk a duration hedge leaves.
    """
    a = portfolio_key_rate_convexity_money(portfolio, curve, key_tenor_set, bump_bps)
    l = cashflow_key_rate_convexity_money(liab_times, liab_amounts, curve, key_tenor_set, bump_bps)
    return {float(k): a[float(k)] - l[float(k)] for k in key_tenor_set}


# =====================================================================
# The point of the module: what survives the hedge
# =====================================================================

@dataclass(frozen=True)
class ConvexityResidual:
    """Second-order risk left after a first-order (PV01 and KRD) hedge."""
    net_krc_money: dict[float, float]      # book, per tenor, INR
    hedge_krc_money: dict[float, float]    # hedge, per tenor, INR
    residual_money: dict[float, float]     # book + hedge, per tenor, INR
    residual_pnl_100bp: dict[float, float] # 0.5 * C * dy^2 at 100bp, per tenor, INR
    total_residual_pnl_100bp: float


def convexity_pnl(convexity_money: float, shock_bps: float) -> float:
    """Second-order P&L from a convexity exposure under a shock.

        P&L = 0.5 * C_money * dy^2
    """
    dy = shock_bps / 10000.0
    return 0.5 * convexity_money * dy ** 2


def residual_convexity_after_hedge(
    portfolio,
    liab_times: np.ndarray,
    liab_amounts: np.ndarray,
    curve: NSSParams,
    hedge_swaps: list,
    key_tenor_set: Sequence[float] = KEY_TENORS,
    bump_bps: float = DEFAULT_CONVEXITY_BUMP_BPS,
    shock_bps: float = 100.0,
) -> ConvexityResidual:
    """Measure the convexity the hedge does not neutralise.

    The ladder is solved on PV01 and key-rate durations only, so it carries
    whatever convexity its swaps happen to have. This adds the two together and
    prices the leftover at a 100bp shock.

    Takes the list of swaps directly (works for a single swap or a ladder).
    """
    from src.hedge import swap_value

    net_krc = net_key_rate_convexity_money(
        portfolio, liab_times, liab_amounts, curve, key_tenor_set, bump_bps
    )

    # Convexity of the hedge, by revaluing each swap under the same bumps.
    dy = bump_bps / 10000.0
    hedge_krc = {float(k): 0.0 for k in key_tenor_set}
    for swap in hedge_swaps:
        v0 = swap_value(swap, curve, None)
        for k in key_tenor_set:
            up = {float(t): (bump_bps if t == k else 0.0) for t in key_tenor_set}
            dn = {float(t): (-bump_bps if t == k else 0.0) for t in key_tenor_set}
            v_up = swap_value(swap, curve, up)
            v_dn = swap_value(swap, curve, dn)
            hedge_krc[float(k)] += (v_up + v_dn - 2.0 * v0) / (dy ** 2)

    residual = {k: net_krc[k] + hedge_krc[k] for k in net_krc}
    residual_pnl = {k: convexity_pnl(v, shock_bps) for k, v in residual.items()}

    return ConvexityResidual(
        net_krc_money=net_krc,
        hedge_krc_money=hedge_krc,
        residual_money=residual,
        residual_pnl_100bp=residual_pnl,
        total_residual_pnl_100bp=float(sum(residual_pnl.values())),
    )


def convexity_cross_term(
    times: np.ndarray,
    amounts: np.ndarray,
    curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
    bump_bps: float = DEFAULT_CONVEXITY_BUMP_BPS,
) -> dict:
    """How far the key-rate convexities fall short of total convexity.

    Key-rate durations sum to modified duration exactly. Convexities do not,
    because the total also contains cross-partials between tenors. This reports
    the size of that gap instead of hiding it.
    """
    total = cashflow_convexity(times, amounts, curve, bump_bps)
    krc_sum = sum(cashflow_key_rate_convexity(times, amounts, curve, key_tenor_set, bump_bps).values())
    return {
        "total_convexity": total,
        "sum_of_key_rate_convexities": krc_sum,
        "cross_term": total - krc_sum,
        "cross_term_share": (total - krc_sum) / total if total else 0.0,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    from datetime import date
    from src.db import get_connection
    from src.portfolio import load_portfolio, define_default_portfolio
    from src.liabilities import (
        define_default_liabilities, load_liability_cashflows, DEFAULT_LIABILITY_SPEC,
    )
    from src.risk import portfolio_pv01, cashflow_pv01
    from src.hedge import size_hedge_to_neutralize_pv01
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

    print("KEY-RATE CONVEXITY LADDER  (INR crore per bp^2 x 1e-8, i.e. money convexity/1e7)")
    print("=" * 78)
    net = net_key_rate_convexity_money(portfolio, lt, la, p)
    print(f"{'Tenor':<10}{'Net convexity (INR Cr)':>26}{'2nd-order P&L @100bp':>26}")
    print("-" * 78)
    for k in KEY_TENORS:
        print(f"{int(k):>4}Y{'':<5}{net[k]/1e7:>26,.1f}{convexity_pnl(net[k], 100)/1e7:>26.3f}")
    print("-" * 78)
    print(f"{'Total':<10}{sum(net.values())/1e7:>26,.1f}"
          f"{sum(convexity_pnl(v,100) for v in net.values())/1e7:>26.3f}")

    print("\n\nRESIDUAL CONVEXITY AFTER EACH HEDGE  (INR Cr at a 100bp shock)")
    print("=" * 78)
    net_pv01 = portfolio_pv01(portfolio, p) - cashflow_pv01(lt, la, p)
    single = size_hedge_to_neutralize_pv01(net_pv01, p, hedge_tenor=10.0)
    ladder = size_krd_matched_ladder(portfolio, lt, la, p)

    for name, swaps in [("Unhedged", []),
                        ("Single 10Y swap", [single.swap]),
                        ("KRD-matched ladder", ladder.swaps)]:
        r = residual_convexity_after_hedge(portfolio, lt, la, p, swaps)
        print(f"  {name:<24} residual 2nd-order P&L: INR {r.total_residual_pnl_100bp/1e7:+7.3f} Cr")

    print("\n\nDO KEY-RATE CONVEXITIES SUM TO TOTAL CONVEXITY?")
    print("=" * 78)
    x = convexity_cross_term(lt, la, p)
    print(f"  Total convexity (liability):        {x['total_convexity']:>10.2f}")
    print(f"  Sum of key-rate convexities:        {x['sum_of_key_rate_convexities']:>10.2f}")
    print(f"  Cross-term the diagonal misses:     {x['cross_term']:>10.2f}"
          f"   ({x['cross_term_share']*100:.1f}% of total)")
