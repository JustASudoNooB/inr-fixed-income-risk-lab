"""Liability engine.

Models a stylized long-duration liability profile — representative of a
pension fund or deferred-annuity book.

Design choices:
  - Deferred annuity shape: cashflows start at t = deferment_years, grow as
    more policyholders enter payment phase, then decay due to mortality.
  - Shape: CF(tau) = max(0, tau - deferment) * exp(-mortality * tau)
  - This is a defendable proxy for a pension-fund / deferred-annuity book
    without committing to a specific actuarial table.
  - The baseline scale is solved so PV equals the target on a reference curve.
  - Discounting on the same NSS curve as assets (clean A/L comparability).

Why this design (not a level annuity):
  - A current-payment annuity book has duration of 8-12 years — comparable to
    typical fixed-income asset duration. This produces a small duration gap.
  - A deferred annuity / pension fund (workforce in pre-retirement) has
    cashflows pushed out, producing duration of 15-20+ years.
  - The longer-duration profile creates a meaningful A/L gap (~5-10 years)
    that the rest of the project will measure, stress, and hedge.

Sign convention:
  - cashflow_inr is POSITIVE = outflow (the institution pays the cashflow).

What this is NOT:
  - No surrender / lapse optionality. Real annuities have policyholder
    behavior that's interest-rate-sensitive (rising rates -> rising surrenders).
  - No stochastic mortality. We use a deterministic decay shape.
  - No expense or commission cashflows.
  - No new business — the book is closed at the reference date.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.curve import NSSParams, nss_yield
from src.db import get_connection, initialize_schema

logger = logging.getLogger(__name__)


# =====================================================================
# Liability profile parameters
# =====================================================================

@dataclass(frozen=True)
class LiabilityProfileSpec:
    """Parameters defining a stylized deferred-annuity liability profile.

    Attributes:
        name: identifier for the liability book.
        horizon_years: total payout horizon (last cashflow at this time).
        payment_freq: payments per year (2 = semi-annual).
        target_pv_inr: target present value at the reference curve.
        deferment_years: years before payments begin ramping up.
        mortality_rate: continuous-time mortality hazard (higher = faster
            decay of cashflow stream over time).

    Shape: CF(tau) = max(0, tau - deferment_years) * exp(-mortality_rate * tau)
    """
    name: str
    horizon_years: float
    payment_freq: int
    target_pv_inr: float
    deferment_years: float
    mortality_rate: float


# Default specification: 30-year horizon, ₹100 Cr target PV, 5-year deferment,
# mortality calibrated so peak cashflow lands around year 17-18 and duration
# comes out near 15 years.
DEFAULT_LIABILITY_SPEC = LiabilityProfileSpec(
    name="BASE_PENSION_30Y",
    horizon_years=30.0,
    payment_freq=2,
    target_pv_inr=100_00_00_000,  # ₹100 Cr
    deferment_years=5.0,
    mortality_rate=0.04,
)


# =====================================================================
# Cashflow construction
# =====================================================================

def _payment_times(spec: LiabilityProfileSpec) -> np.ndarray:
    """Generate the times at which cashflows occur, in years.

    Payments start at t = 1/payment_freq (e.g., 0.5 for semi-annual) and run
    through horizon_years. Cashflows during the deferment period are zero
    but still included in the schedule (cleaner downstream handling).
    """
    period = 1.0 / spec.payment_freq
    n_periods = int(round(spec.horizon_years * spec.payment_freq))
    return np.array([(i + 1) * period for i in range(n_periods)])


def _unscaled_cashflows(spec: LiabilityProfileSpec) -> np.ndarray:
    """Cashflow shape before scaling to target PV.

    Shape: shape(tau) = max(0, tau - deferment) * exp(-mortality * tau)
      - Zero for tau < deferment_years.
      - Grows linearly post-deferment (more policyholders entering payment).
      - Decays exponentially as mortality reduces the paying population.

    Peak occurs at tau = deferment + 1/mortality_rate (from setting derivative
    to zero), provided this is within the horizon.
    """
    times = _payment_times(spec)
    ramp = np.maximum(0.0, times - spec.deferment_years)
    decay = np.exp(-spec.mortality_rate * times)
    return ramp * decay



def _pv_of_cashflows(times: np.ndarray, amounts: np.ndarray, params: NSSParams) -> float:
    """Present value of a cashflow stream on the NSS curve."""
    zero_rates_pct = nss_yield(times, params)
    discount_factors = np.exp(-zero_rates_pct * times / 100.0)
    return float(np.sum(amounts * discount_factors))


def build_liability_cashflows(
    spec: LiabilityProfileSpec,
    reference_curve: NSSParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the liability cashflow schedule, scaled so PV on reference_curve = target_pv_inr.

    Returns:
        times: array of times-to-cashflow in years.
        amounts: array of cashflow amounts in INR, all positive (outflows).
    """
    times = _payment_times(spec)
    shape = _unscaled_cashflows(spec)

    # PV of the unscaled cashflows
    unscaled_pv = _pv_of_cashflows(times, shape, reference_curve)
    # Scale so PV matches target
    scale = spec.target_pv_inr / unscaled_pv
    amounts = shape * scale

    return times, amounts


# =====================================================================
# Liability metrics
# =====================================================================

@dataclass(frozen=True)
class LiabilityMetrics:
    """Summary metrics for a liability book on a given curve."""
    book_name: str
    pv_inr: float
    macaulay_duration_years: float
    modified_duration_years: float
    weighted_avg_payment_years: float
    n_cashflows: int


def compute_liability_metrics(
    times: np.ndarray,
    amounts: np.ndarray,
    params: NSSParams,
    book_name: str = "",
) -> LiabilityMetrics:
    """Compute PV, Macaulay duration, modified duration, and average payment year.

    Macaulay duration: PV-weighted average time to cashflow.
        D_mac = sum(t_i * PV_i) / sum(PV_i)

    Modified duration: under continuous compounding, mod duration equals
    Macaulay duration (no /(1+y) adjustment needed). This is a small but
    interview-relevant subtlety: under semi-annual compounding,
    D_mod = D_mac / (1 + y/2); under continuous, D_mod = D_mac exactly.
    """
    zero_rates_pct = nss_yield(times, params)
    discount_factors = np.exp(-zero_rates_pct * times / 100.0)
    pv_per_cashflow = amounts * discount_factors
    total_pv = float(np.sum(pv_per_cashflow))

    macaulay = float(np.sum(times * pv_per_cashflow) / total_pv)
    # Under continuous compounding, modified duration = Macaulay duration.
    modified = macaulay

    # Cashflow-weighted average time (NOT PV-weighted) — for cross-reference.
    weighted_avg = float(np.sum(times * amounts) / np.sum(amounts))

    return LiabilityMetrics(
        book_name=book_name,
        pv_inr=total_pv,
        macaulay_duration_years=macaulay,
        modified_duration_years=modified,
        weighted_avg_payment_years=weighted_avg,
        n_cashflows=len(times),
    )


# =====================================================================
# Persistence
# =====================================================================

def save_liability_cashflows(book_name: str, times: np.ndarray, amounts: np.ndarray) -> int:
    """Persist a cashflow schedule to liability_cashflows. Idempotent: overwrites
    existing rows for the same book_name."""
    initialize_schema()
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM liability_cashflows WHERE liability_book = ?",
            (book_name,),
        )
        rows = [
            (book_name, i + 1, float(t), float(a))
            for i, (t, a) in enumerate(zip(times, amounts))
        ]
        conn.executemany(
            """
            INSERT INTO liability_cashflows
                (liability_book, period_index, time_to_cf_years, cashflow_inr)
            VALUES (?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def load_liability_cashflows(book_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a cashflow schedule by book_name."""
    with get_connection() as conn:
        df = pd.read_sql_query(
            """
            SELECT time_to_cf_years, cashflow_inr
            FROM liability_cashflows
            WHERE liability_book = ?
            ORDER BY period_index
            """,
            conn,
            params=(book_name,),
        )
    if df.empty:
        raise ValueError(f"No liability cashflows for book '{book_name}'")
    return df["time_to_cf_years"].values, df["cashflow_inr"].values


# =====================================================================
# Top-level builder
# =====================================================================

def define_default_liabilities(
    spec: LiabilityProfileSpec = DEFAULT_LIABILITY_SPEC,
    reference_curve: Optional[NSSParams] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the default liability schedule, save to DB, return (times, amounts).

    If reference_curve is None, uses the most recent curve in the database.
    """
    if reference_curve is None:
        from datetime import date as _date
        with get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1"
            ).fetchone()
        obs_date_val = row["obs_date"]
        if isinstance(obs_date_val, str):
            obs_date_val = _date.fromisoformat(obs_date_val)
        reference_curve = NSSParams(
            beta0=row["beta0"], beta1=row["beta1"], beta2=row["beta2"], beta3=row["beta3"],
            lam1=row["lam1"], lam2=row["lam2"],
            obs_date=obs_date_val,
            rmse_bps=row["rmse_bps"], max_resid_bps=row["max_resid_bps"],
            n_tenors_used=row["n_tenors_used"], fit_status=row["fit_status"],
        )

    times, amounts = build_liability_cashflows(spec, reference_curve)
    save_liability_cashflows(spec.name, times, amounts)
    logger.info(
        f"Defined liability book '{spec.name}': {len(times)} cashflows, "
        f"target PV ₹{spec.target_pv_inr/1e7:.2f} Cr, "
        f"calibrated on curve {reference_curve.obs_date}"
    )
    return times, amounts


# =====================================================================
# ALM: Duration Gap
# =====================================================================

@dataclass(frozen=True)
class DurationGapReport:
    """Asset-Liability duration gap on a given curve."""
    curve_date: object
    asset_pv: float
    liab_pv: float
    net_pv: float
    asset_duration: float
    liab_duration: float
    duration_gap: float            # D_assets - D_liab (years)
    duration_gap_money: float      # Net PV01 sensitivity ~ -(D_A*A - D_L*L) per 1% shift


def compute_duration_gap(
    portfolio,  # Portfolio object — kept generic to avoid circular import
    liab_times: np.ndarray,
    liab_amounts: np.ndarray,
    params: NSSParams,
) -> DurationGapReport:
    """Compute the A/L duration gap on a given NSS curve.

    The duration gap convention used here:
        gap = D_assets - D_liabilities (years).

    Negative gap means liabilities have longer duration than assets — the
    classic ALM problem for life insurers. A 100bps fall in rates raises
    liabilities more than assets, so net equity shrinks.

    The "money" gap (D_A*A - D_L*L) is what you actually hedge — it's the
    sensitivity of net equity to a 1% (100bps) parallel shift.
    """
    # Asset side
    asset_pv = portfolio.market_value(params)
    holdings_df = portfolio.holdings_with_pv(params)

    # MV-weighted bond durations. For each bond, compute Macaulay duration
    # on the curve.
    from src.pricing import generate_cashflows
    bond_durations = []
    bond_mvs = []
    for h in portfolio.holdings:
        times, amounts = generate_cashflows(h.bond)
        zero_rates_pct = nss_yield(times, params)
        discount_factors = np.exp(-zero_rates_pct * times / 100.0)
        pv_per_cf = amounts * discount_factors
        bond_pv_per_100 = pv_per_cf.sum()
        bond_macaulay = (times * pv_per_cf).sum() / bond_pv_per_100
        bond_mv = h.notional_inr * bond_pv_per_100 / h.bond.face_value
        bond_durations.append(bond_macaulay)
        bond_mvs.append(bond_mv)

    bond_durations = np.array(bond_durations)
    bond_mvs = np.array(bond_mvs)
    asset_duration = float((bond_durations * bond_mvs).sum() / bond_mvs.sum())

    # Liability side
    liab_metrics = compute_liability_metrics(liab_times, liab_amounts, params)
    liab_pv = liab_metrics.pv_inr
    liab_duration = liab_metrics.macaulay_duration_years

    gap = asset_duration - liab_duration
    gap_money = asset_duration * asset_pv - liab_duration * liab_pv

    return DurationGapReport(
        curve_date=params.obs_date,
        asset_pv=asset_pv,
        liab_pv=liab_pv,
        net_pv=asset_pv - liab_pv,
        asset_duration=asset_duration,
        liab_duration=liab_duration,
        duration_gap=gap,
        duration_gap_money=gap_money,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    from datetime import date as _date
    from src.portfolio import load_portfolio, define_default_portfolio

    # Build portfolio (if not already)
    define_default_portfolio()

    # Build default liabilities, calibrated on the most recent curve
    times, amounts = define_default_liabilities()

    # Load latest curve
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

    # Metrics
    metrics = compute_liability_metrics(times, amounts, p, "BASE_PENSION_30Y")
    print(f"\nLiability book: {metrics.book_name}")
    print(f"  Curve date:               {p.obs_date}")
    print(f"  Number of cashflows:      {metrics.n_cashflows}")
    print(f"  PV:                       ₹ {metrics.pv_inr/1e7:>10.4f} Cr")
    print(f"  Macaulay duration:        {metrics.macaulay_duration_years:>10.4f} years")
    print(f"  Modified duration:        {metrics.modified_duration_years:>10.4f} years")
    print(f"  Weighted avg payment yr:  {metrics.weighted_avg_payment_years:>10.4f} years")

    # Duration gap
    portfolio = load_portfolio("BASE_100CR")
    gap = compute_duration_gap(portfolio, times, amounts, p)
    print(f"\nDuration gap on {gap.curve_date}:")
    print(f"  Asset PV:                 ₹ {gap.asset_pv/1e7:>10.4f} Cr")
    print(f"  Liability PV:             ₹ {gap.liab_pv/1e7:>10.4f} Cr")
    print(f"  Net PV (A - L):           ₹ {gap.net_pv/1e7:>10.4f} Cr")
    print(f"  Asset duration:           {gap.asset_duration:>10.4f} years")
    print(f"  Liability duration:       {gap.liab_duration:>10.4f} years")
    print(f"  Duration gap (D_A - D_L): {gap.duration_gap:>10.4f} years")
    print(f"  Money gap (D_A*A - D_L*L):₹ {gap.duration_gap_money/1e7:>10.4f} Cr-years")
    pv01_net = -gap.duration_gap_money * 0.0001  # change in equity per 1bp
    print(f"\n  Net equity PV01:          ₹ {pv01_net/1e7:>10.4f} Cr per +1bp parallel shift")
    print(f"  Net equity sensitivity to +100bps parallel shock: "
          f"{'+' if pv01_net > 0 else ''}{pv01_net*100/1e7:.2f} Cr")
    if pv01_net > 0:
        print(f"  Interpretation: liabilities have longer duration than assets, so a")
        print(f"  rate RISE helps equity (liab loses value faster than assets).")
        print(f"  The classic ALM concern is the SYMMETRIC case: a rate FALL of 100bps")
        print(f"  would hurt equity by ₹{abs(pv01_net*100)/1e7:.2f} Cr.")
    else:
        print(f"  Assets have longer duration than liabilities — rate rise hurts equity.")
