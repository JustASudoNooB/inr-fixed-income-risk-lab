"""Rate-risk analytics: parallel-shift sensitivities and key-rate durations.

This module is the heart of the risk-analytics workflow. It exposes:
  1. Curve bumping primitives: parallel shifts and triangular KRD bumps.
  2. Bond-level sensitivities: PV01, modified duration, convexity, KRDs.
  3. Portfolio-level aggregation: KRDs sum across holdings, MV-weighted.
  4. Liability-level KRDs: same machinery on the liability cashflow stream.
  5. Net (A - L) KRDs: the ALM exposure decomposed by curve tenor.

Methodology choice: we bump the ZERO CURVE directly (Method B), not the NSS
parameters or observed yields. A KRD bump is a triangular "tent" centered at
the key tenor, falling linearly to zero at the adjacent key tenors. This is
the textbook definition and ensures sum(KRDs) ≈ modified duration — the
canonical sanity check.

Key convention: all sensitivities use a 1bp = 0.01% shift. PV01 is the rupee
price change per 1bp. Modified duration is the fractional price change per
100bps (per 1%) — i.e., -1 × (dP/dy)/P where y is in decimal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from src.curve import NSSParams, nss_yield
from src.pricing import FixedCouponBond, generate_cashflows


# =====================================================================
# Key tenor set
# =====================================================================

# The buckets where we measure KRDs. Chosen to cover the INR G-Sec curve at
# liquid points: 2Y (short policy-sensitive), 5Y (belly), 7Y (mid),
# 10Y (benchmark), 15Y (long), 30Y (ultra-long).
KEY_TENORS: tuple[float, ...] = (2.0, 5.0, 7.0, 10.0, 15.0, 30.0)


# =====================================================================
# Curve bumping primitives
# =====================================================================

def _zero_rates(curve: NSSParams, tenors: np.ndarray) -> np.ndarray:
    """Zero rates from the NSS curve at the given tenors, in percent."""
    return nss_yield(tenors, curve)


def parallel_shifted_rates(
    curve: NSSParams,
    shift_bps: float,
    tenors: np.ndarray,
) -> np.ndarray:
    """Return zero rates after a parallel shift.

    shift_bps is the shift in basis points (e.g., 100 for +100bps).
    All tenors receive an identical shift_bps/100% addition.
    """
    return _zero_rates(curve, tenors) + shift_bps / 100.0


def key_rate_triangular_bump(
    bump_tenors: np.ndarray,
    key_tenor: float,
    shift_bps: float,
    key_tenor_set: Sequence[float] = KEY_TENORS,
) -> np.ndarray:
    """Compute the bump magnitude at each requested tenor for a KRD shock.

    The bump is a "tent" centered at key_tenor:
      - Full shift_bps at tau = key_tenor.
      - Falls linearly to zero at the adjacent key tenors.
      - Flat extension at the boundaries (short of the first key tenor, or
        beyond the last key tenor).

    Returns: array of shifts in % (NOT bps), same shape as bump_tenors.
    """
    key_tenor_set = sorted(key_tenor_set)
    if key_tenor not in key_tenor_set:
        raise ValueError(f"key_tenor {key_tenor} not in key_tenor_set {key_tenor_set}")

    idx = key_tenor_set.index(key_tenor)
    is_first = idx == 0
    is_last = idx == len(key_tenor_set) - 1
    left_neighbor = key_tenor_set[idx - 1] if not is_first else None
    right_neighbor = key_tenor_set[idx + 1] if not is_last else None

    shift_pct = shift_bps / 100.0
    bumps = np.zeros_like(bump_tenors, dtype=float)

    # Left side
    if is_first:
        # Flat at full bump for tau < key_tenor
        bumps[bump_tenors < key_tenor] = shift_pct
    else:
        # Linear from 0 at left_neighbor to shift_pct at key_tenor
        mask = (bump_tenors >= left_neighbor) & (bump_tenors < key_tenor)
        bumps[mask] = shift_pct * (bump_tenors[mask] - left_neighbor) / (key_tenor - left_neighbor)

    # Center point
    bumps[bump_tenors == key_tenor] = shift_pct

    # Right side
    if is_last:
        # Flat at full bump for tau > key_tenor
        bumps[bump_tenors > key_tenor] = shift_pct
    else:
        # Linear from shift_pct at key_tenor to 0 at right_neighbor
        mask = (bump_tenors > key_tenor) & (bump_tenors <= right_neighbor)
        bumps[mask] = shift_pct * (right_neighbor - bump_tenors[mask]) / (right_neighbor - key_tenor)

    return bumps


def key_rate_shifted_rates(
    curve: NSSParams,
    key_tenor: float,
    shift_bps: float,
    tenors: np.ndarray,
    key_tenor_set: Sequence[float] = KEY_TENORS,
) -> np.ndarray:
    """Zero rates with a KRD-style triangular bump applied at key_tenor.

    Returns rates in percent.
    """
    base_rates = _zero_rates(curve, tenors)
    bump = key_rate_triangular_bump(tenors, key_tenor, shift_bps, key_tenor_set)
    return base_rates + bump


# =====================================================================
# Cashflow PV helpers (work for bonds and liabilities alike)
# =====================================================================

def _pv_at_rates(times: np.ndarray, amounts: np.ndarray, rates_pct: np.ndarray) -> float:
    """PV of a cashflow stream given explicit zero rates (in percent) at each cashflow time."""
    df = np.exp(-rates_pct * times / 100.0)
    return float(np.sum(amounts * df))


def _pv_on_curve(times: np.ndarray, amounts: np.ndarray, curve: NSSParams) -> float:
    """PV of a cashflow stream on the NSS curve."""
    return _pv_at_rates(times, amounts, _zero_rates(curve, times))


def _pv_on_parallel_shifted(
    times: np.ndarray, amounts: np.ndarray, curve: NSSParams, shift_bps: float,
) -> float:
    rates = parallel_shifted_rates(curve, shift_bps, times)
    return _pv_at_rates(times, amounts, rates)


def _pv_on_key_rate_shifted(
    times: np.ndarray, amounts: np.ndarray, curve: NSSParams,
    key_tenor: float, shift_bps: float,
    key_tenor_set: Sequence[float] = KEY_TENORS,
) -> float:
    rates = key_rate_shifted_rates(curve, key_tenor, shift_bps, times, key_tenor_set)
    return _pv_at_rates(times, amounts, rates)


# =====================================================================
# Parallel-shift sensitivities for cashflow streams
# =====================================================================

# Default bump size for finite-difference sensitivities. 1bp is small enough
# that linearity holds; larger bumps would mix in convexity.
DEFAULT_BUMP_BPS = 1.0


def cashflow_pv01(
    times: np.ndarray, amounts: np.ndarray, curve: NSSParams,
    bump_bps: float = DEFAULT_BUMP_BPS,
) -> float:
    """Rupee change in PV per 1bp parallel shift.

    Computed as a central finite difference:
        PV01 = -(PV(+1bp) - PV(-1bp)) / 2
    The leading minus sign means PV01 > 0 for a long position: positive PV01
    means "I make money when rates fall by 1bp", which is the standard sign
    convention for fixed-income desks.

    For bumps larger than 1bp, this returns the average sensitivity over the
    range, not the point sensitivity.
    """
    pv_up = _pv_on_parallel_shifted(times, amounts, curve, +bump_bps)
    pv_dn = _pv_on_parallel_shifted(times, amounts, curve, -bump_bps)
    # Note the sign: a positive PV01 means PV rises when yields fall.
    return -(pv_up - pv_dn) / (2.0 * bump_bps)


def cashflow_modified_duration(
    times: np.ndarray, amounts: np.ndarray, curve: NSSParams,
    bump_bps: float = DEFAULT_BUMP_BPS,
) -> float:
    """Modified duration: fractional price change per 100bps (per 1%).

    Defined as -(1/P) * (dP/dy) where y is in decimal.
    """
    pv_base = _pv_on_curve(times, amounts, curve)
    pv_up = _pv_on_parallel_shifted(times, amounts, curve, +bump_bps)
    pv_dn = _pv_on_parallel_shifted(times, amounts, curve, -bump_bps)
    # (dP/dy) in % terms = (pv_up - pv_dn) / (2 * bump_bps / 100)
    # Modified duration = -(1/P) * (dP/dy_decimal)
    # = -(1/P) * (pv_up - pv_dn) / (2 * bump_bps / 10000)
    return -(pv_up - pv_dn) / (2.0 * bump_bps / 10000.0) / pv_base


def cashflow_convexity(
    times: np.ndarray, amounts: np.ndarray, curve: NSSParams,
    bump_bps: float = 25.0,  # use larger bump for convexity to get clean signal
) -> float:
    """Convexity: second-order sensitivity, defined as (1/P) * d2P/dy2.

    Central second difference; uses a larger bump (25bps default) because the
    second derivative is dominated by noise at very small bumps.
    """
    pv_base = _pv_on_curve(times, amounts, curve)
    pv_up = _pv_on_parallel_shifted(times, amounts, curve, +bump_bps)
    pv_dn = _pv_on_parallel_shifted(times, amounts, curve, -bump_bps)
    dy = bump_bps / 10000.0  # in decimal
    return (pv_up + pv_dn - 2.0 * pv_base) / (dy ** 2) / pv_base


# =====================================================================
# Key-Rate Durations
# =====================================================================

def cashflow_krd_profile(
    times: np.ndarray, amounts: np.ndarray, curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
    bump_bps: float = DEFAULT_BUMP_BPS,
) -> dict[float, float]:
    """KRD at each key tenor for a cashflow stream.

    KRD_k = -(1/P) * (P(+1bp at k) - P(-1bp at k)) / (2bp)

    Returns a dict {tenor: KRD_in_years_per_100bp_equivalent}.
    The sum of KRDs across all key tenors should approximately equal modified
    duration. This is the canonical sanity check.
    """
    pv_base = _pv_on_curve(times, amounts, curve)
    krds = {}
    for k in key_tenor_set:
        pv_up = _pv_on_key_rate_shifted(times, amounts, curve, k, +bump_bps, key_tenor_set)
        pv_dn = _pv_on_key_rate_shifted(times, amounts, curve, k, -bump_bps, key_tenor_set)
        # Same scaling as modified duration but for the local bucket.
        krd = -(pv_up - pv_dn) / (2.0 * bump_bps / 10000.0) / pv_base
        krds[k] = krd
    return krds


def cashflow_krd_money(
    times: np.ndarray, amounts: np.ndarray, curve: NSSParams,
    notional_inr: float,
    key_tenor_set: Sequence[float] = KEY_TENORS,
    bump_bps: float = DEFAULT_BUMP_BPS,
) -> dict[float, float]:
    """Money KRD: rupee P&L per 1bp bump at each key tenor.

    money_KRD_k = -(PV(+1bp at k) - PV(-1bp at k)) / 2

    The leading minus sign uses the long-position convention: positive value
    means "I make money when this tenor's rate falls by 1bp".

    For sensitivities on a portfolio, the natural scale is rupees, not a
    duration in years. This returns rupees, scaled to the supplied notional
    (since the cashflows passed in already encode notional for bonds, and
    represent actual rupee outflows for liabilities, this is just the direct
    bump-and-difference).
    """
    krds = {}
    for k in key_tenor_set:
        pv_up = _pv_on_key_rate_shifted(times, amounts, curve, k, +bump_bps, key_tenor_set)
        pv_dn = _pv_on_key_rate_shifted(times, amounts, curve, k, -bump_bps, key_tenor_set)
        krds[k] = -(pv_up - pv_dn) / (2.0 * bump_bps)
    return krds


# =====================================================================
# Bond-level wrappers (operate on FixedCouponBond + notional)
# =====================================================================

def bond_pv01(bond: FixedCouponBond, curve: NSSParams, notional_inr: float) -> float:
    """₹ price change per 1bp parallel shift, on the given notional."""
    times, amounts = generate_cashflows(bond)
    # Scale amounts by notional / face_value so PV01 is in actual rupees.
    scale = notional_inr / bond.face_value
    return cashflow_pv01(times, amounts * scale, curve)


def bond_modified_duration(bond: FixedCouponBond, curve: NSSParams) -> float:
    times, amounts = generate_cashflows(bond)
    return cashflow_modified_duration(times, amounts, curve)


def bond_convexity(bond: FixedCouponBond, curve: NSSParams) -> float:
    times, amounts = generate_cashflows(bond)
    return cashflow_convexity(times, amounts, curve)


def bond_krd_profile(
    bond: FixedCouponBond, curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
) -> dict[float, float]:
    """KRDs (in years) for a single bond."""
    times, amounts = generate_cashflows(bond)
    return cashflow_krd_profile(times, amounts, curve, key_tenor_set)


# =====================================================================
# Portfolio-level aggregation
# =====================================================================

def portfolio_pv01(portfolio, curve: NSSParams) -> float:
    """Aggregate PV01 in rupees: sum over holdings of (notional/face) * cashflow_pv01."""
    total = 0.0
    for h in portfolio.holdings:
        total += bond_pv01(h.bond, curve, h.notional_inr)
    return total


def portfolio_modified_duration(portfolio, curve: NSSParams) -> float:
    """MV-weighted modified duration across holdings.

    D_portfolio = sum(D_i * MV_i) / sum(MV_i)
    """
    total_mv = 0.0
    weighted = 0.0
    for h in portfolio.holdings:
        mv = h.market_value(curve)
        d = bond_modified_duration(h.bond, curve)
        weighted += d * mv
        total_mv += mv
    return weighted / total_mv


def portfolio_krd_profile(
    portfolio, curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
) -> dict[float, float]:
    """Portfolio KRDs in years: MV-weighted aggregation of holding KRDs."""
    total_mv = 0.0
    aggregated = {k: 0.0 for k in key_tenor_set}
    for h in portfolio.holdings:
        mv = h.market_value(curve)
        bond_krds = bond_krd_profile(h.bond, curve, key_tenor_set)
        for k in key_tenor_set:
            aggregated[k] += bond_krds[k] * mv
        total_mv += mv
    return {k: v / total_mv for k, v in aggregated.items()}


def portfolio_krd_money(
    portfolio, curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
) -> dict[float, float]:
    """Portfolio money KRDs in rupees: directly sum holding money KRDs.

    Money KRDs are additive across positions (no weighting required)."""
    aggregated = {k: 0.0 for k in key_tenor_set}
    for h in portfolio.holdings:
        times, amounts = generate_cashflows(h.bond)
        scale = h.notional_inr / h.bond.face_value
        holding_krds = cashflow_krd_money(times, amounts * scale, curve, h.notional_inr, key_tenor_set)
        for k in key_tenor_set:
            aggregated[k] += holding_krds[k]
    return aggregated


# =====================================================================
# Liability-level wrappers and net (A - L) calculations
# =====================================================================

def liability_krd_profile(
    times: np.ndarray, amounts: np.ndarray, curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
) -> dict[float, float]:
    """KRDs (in years) for a liability cashflow stream.

    Sign convention: liabilities are still discounted cashflows, so KRD here
    has the same sign as a long bond position. Net (A - L) is computed by
    differencing — that's where the sign matters.
    """
    return cashflow_krd_profile(times, amounts, curve, key_tenor_set)


def liability_krd_money(
    times: np.ndarray, amounts: np.ndarray, curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
) -> dict[float, float]:
    return cashflow_krd_money(times, amounts, curve, 0.0, key_tenor_set)  # notional unused


def net_krd_money(
    portfolio,
    liab_times: np.ndarray,
    liab_amounts: np.ndarray,
    curve: NSSParams,
    key_tenor_set: Sequence[float] = KEY_TENORS,
) -> dict[float, float]:
    """Net money KRD = asset money KRD - liability money KRD, by tenor.

    Interpretation: positive value at tenor k means "+1bp at tenor k generates
    ₹X of NET equity P&L". Negative means the net position loses money.

    For our base setup with D_A < D_L (long-duration liabilities), expect:
      - Net KRDs concentrated POSITIVE at short tenors (assets dominate there).
      - Net KRDs concentrated NEGATIVE at long tenors (liabilities dominate).
    """
    asset_krd = portfolio_krd_money(portfolio, curve, key_tenor_set)
    liab_krd = liability_krd_money(liab_times, liab_amounts, curve, key_tenor_set)
    return {k: asset_krd[k] - liab_krd[k] for k in key_tenor_set}


# =====================================================================
# Sanity check helper
# =====================================================================

def krd_sum_check(
    krds: dict[float, float],
    modified_duration: float,
    tolerance: float = 0.05,
) -> tuple[bool, float]:
    """Verify sum(KRDs) ≈ modified duration.

    Returns (passed, relative_error). passed is True if rel_error < tolerance.
    """
    krd_sum = sum(krds.values())
    rel_error = abs(krd_sum - modified_duration) / abs(modified_duration)
    return rel_error < tolerance, rel_error


if __name__ == "__main__":
    from datetime import date as _date
    from src.db import get_connection
    from src.portfolio import load_portfolio, define_default_portfolio
    from src.liabilities import (
        define_default_liabilities, load_liability_cashflows,
        DEFAULT_LIABILITY_SPEC,
    )

    # Build the world.
    define_default_portfolio()
    define_default_liabilities()
    portfolio = load_portfolio("BASE_100CR")
    liab_times, liab_amounts = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)

    # Latest curve
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1"
        ).fetchone()
    obs_date_val = row["obs_date"]
    if isinstance(obs_date_val, str):
        obs_date_val = _date.fromisoformat(obs_date_val)
    p = NSSParams(
        beta0=row["beta0"], beta1=row["beta1"], beta2=row["beta2"], beta3=row["beta3"],
        lam1=row["lam1"], lam2=row["lam2"],
        obs_date=obs_date_val,
        rmse_bps=row["rmse_bps"], max_resid_bps=row["max_resid_bps"],
        n_tenors_used=row["n_tenors_used"], fit_status=row["fit_status"],
    )

    print(f"\nCurve date: {p.obs_date}")
    print("="*70)
    print("ASSET PORTFOLIO (BASE_100CR)")
    print("="*70)
    a_mod_dur = portfolio_modified_duration(portfolio, p)
    a_pv01 = portfolio_pv01(portfolio, p)
    a_krd = portfolio_krd_profile(portfolio, p)
    a_krd_money = portfolio_krd_money(portfolio, p)

    print(f"  Modified duration:    {a_mod_dur:>10.4f} years")
    print(f"  PV01:                 ₹{a_pv01:>15,.0f}  ({a_pv01/1e7:>6.4f} Cr per bp)")
    print(f"  KRD profile (years):")
    for k in KEY_TENORS:
        print(f"    {k:>5.1f}Y:           {a_krd[k]:>10.4f}")
    krd_sum = sum(a_krd.values())
    passed, rel_err = krd_sum_check(a_krd, a_mod_dur)
    print(f"  Sum of KRDs:          {krd_sum:>10.4f} years")
    print(f"  vs Modified duration: {a_mod_dur:>10.4f} years")
    print(f"  Sum-check: {'PASSED' if passed else 'FAILED'} (rel error {rel_err*100:.2f}%)")

    print()
    print("="*70)
    print("LIABILITY BOOK (BASE_PENSION_30Y)")
    print("="*70)
    from src.liabilities import compute_liability_metrics
    l_metrics = compute_liability_metrics(liab_times, liab_amounts, p)
    l_mod_dur = cashflow_modified_duration(liab_times, liab_amounts, p)
    l_pv01 = cashflow_pv01(liab_times, liab_amounts, p)
    l_krd = liability_krd_profile(liab_times, liab_amounts, p)

    print(f"  Modified duration:    {l_mod_dur:>10.4f} years")
    print(f"  PV01:                 ₹{l_pv01:>15,.0f}  ({l_pv01/1e7:>6.4f} Cr per bp)")
    print(f"  KRD profile (years):")
    for k in KEY_TENORS:
        print(f"    {k:>5.1f}Y:           {l_krd[k]:>10.4f}")
    krd_sum = sum(l_krd.values())
    passed, rel_err = krd_sum_check(l_krd, l_mod_dur)
    print(f"  Sum of KRDs:          {krd_sum:>10.4f} years")
    print(f"  Sum-check: {'PASSED' if passed else 'FAILED'} (rel error {rel_err*100:.2f}%)")

    print()
    print("="*70)
    print("NET (A - L) MONEY KRDs")
    print("="*70)
    net_money = net_krd_money(portfolio, liab_times, liab_amounts, p)
    print(f"  Tenor   ₹ P&L per +1bp at that tenor")
    for k in KEY_TENORS:
        m = net_money[k]
        sign = "+" if m >= 0 else ""
        print(f"  {k:>5.1f}Y:  {sign}₹{m:>15,.0f}  ({sign}{m/1e7:>+6.4f} Cr/bp)")
    total_net = sum(net_money.values())
    print(f"  Total:  {('+' if total_net >= 0 else '')}₹{total_net:>15,.0f}  (net parallel PV01)")
