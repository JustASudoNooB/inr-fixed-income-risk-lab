"""Nelson-Siegel-Svensson (NSS) yield curve engine.

Three things this module does:
  1. Compute the NSS yield at any tenor given a parameter set.
  2. Calibrate NSS parameters to observed yields on a given day.
  3. Fit and persist parameters for every date in yields_daily.

The NSS form:

    y(tau) = beta0
           + beta1 * f1(tau, lam1)
           + beta2 * f2(tau, lam1)
           + beta3 * f2(tau, lam2)

where
    f1(tau, lam) = (1 - exp(-tau/lam)) / (tau/lam)
    f2(tau, lam) = f1(tau, lam) - exp(-tau/lam)

Economic interpretation of parameters:
  beta0  = long-run level. y(tau) -> beta0 as tau -> infinity.
  beta1  = short-end deviation from level. y(0) = beta0 + beta1.
  beta2  = first hump magnitude. Located near tau = lam1.
  beta3  = second hump magnitude. Located near tau = lam2.
  lam1   = location of first hump in years (bounded to belly region).
  lam2   = location of second hump (bounded further out).

References: Nelson & Siegel (1987); Svensson (1994).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.db import get_connection, initialize_schema

logger = logging.getLogger(__name__)

# Calibration bounds. These encode our prior beliefs about where humps
# can sit on the curve and what level of yields is plausible.
# Order: [beta0, beta1, beta2, beta3, lam1, lam2]
PARAM_LOWER = np.array([0.0, -10.0, -15.0, -15.0, 0.5, 3.0])
PARAM_UPPER = np.array([15.0, 10.0, 15.0, 15.0, 3.0, 10.0])

# Sensible default starting point. beta0 ~ historical long rate, beta1 negative
# (upward-sloping curve), small humps, lam1 in the belly, lam2 further out.
DEFAULT_START = np.array([7.0, -1.0, 0.5, 0.5, 1.5, 6.0])

# Thresholds for fit quality flags.
RMSE_WARN_BPS = 8.0
RMSE_FAIL_BPS = 15.0


@dataclass(frozen=True)
class NSSParams:
    """The six NSS parameters plus fit diagnostics for one date."""
    beta0: float
    beta1: float
    beta2: float
    beta3: float
    lam1: float
    lam2: float
    obs_date: date
    rmse_bps: float
    max_resid_bps: float
    n_tenors_used: int
    fit_status: str  # 'OK', 'WARN', 'FAIL'

    @property
    def vector(self) -> np.ndarray:
        """Return the six structural parameters as a numpy array (no diagnostics)."""
        return np.array([self.beta0, self.beta1, self.beta2, self.beta3, self.lam1, self.lam2])


def _nss_basis_functions(tenors: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute f1 and f2 basis functions for a given decay parameter.

    Handles tau -> 0 limit safely: as tau -> 0, f1 -> 1 and f2 -> 0.
    """
    tau_over_lam = tenors / lam
    # Avoid 0/0 at tau=0 by clamping to a tiny floor.
    tau_over_lam_safe = np.where(tau_over_lam < 1e-10, 1e-10, tau_over_lam)
    exp_term = np.exp(-tau_over_lam_safe)
    f1 = (1.0 - exp_term) / tau_over_lam_safe
    f2 = f1 - exp_term
    return f1, f2


def nss_yield(tenors: np.ndarray, params: NSSParams) -> np.ndarray:
    """Evaluate NSS yields (in %) at the given tenors (in years).

    Vectorized: pass any array of tenors and get back an array of yields.
    """
    tenors = np.atleast_1d(np.asarray(tenors, dtype=float))
    f1_1, f2_1 = _nss_basis_functions(tenors, params.lam1)
    _, f2_2 = _nss_basis_functions(tenors, params.lam2)
    return (
        params.beta0
        + params.beta1 * f1_1
        + params.beta2 * f2_1
        + params.beta3 * f2_2
    )


def _nss_yield_from_vec(params_vec: np.ndarray, tenors: np.ndarray) -> np.ndarray:
    """Internal: NSS evaluator that takes a raw parameter vector.

    Used inside the optimizer where we don't want to construct an NSSParams
    object on every function call.
    """
    beta0, beta1, beta2, beta3, lam1, lam2 = params_vec
    f1_1, f2_1 = _nss_basis_functions(tenors, lam1)
    _, f2_2 = _nss_basis_functions(tenors, lam2)
    return beta0 + beta1 * f1_1 + beta2 * f2_1 + beta3 * f2_2


def _residuals(params_vec: np.ndarray, tenors: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Residual vector for least_squares: (model yield - observed yield) in %."""
    return _nss_yield_from_vec(params_vec, tenors) - observed


def fit_nss(
    tenors: np.ndarray,
    yields_pct: np.ndarray,
    obs_date: date,
    warm_start: Optional[NSSParams] = None,
) -> NSSParams:
    """Calibrate NSS parameters to observed yields.

    Args:
        tenors:    tenors in years, e.g. [0.25, 0.5, 1.0, ..., 30.0].
        yields_pct: observed yields in percent, same length as tenors.
        obs_date:  the date these observations belong to.
        warm_start: optional previous-day parameters; used as the starting point.

    Returns:
        NSSParams with the fitted values and diagnostics.

    Raises:
        ValueError if fewer than 4 observations are provided (NSS has 6 params,
        but we allow some slack since over-determination is not strictly required
        for a meaningful fit; below 4 points the problem becomes ill-posed).
    """
    tenors = np.asarray(tenors, dtype=float)
    observed = np.asarray(yields_pct, dtype=float)

    if len(tenors) < 4:
        raise ValueError(
            f"Need at least 4 observations to fit NSS, got {len(tenors)} for {obs_date}"
        )

    # Starting point: warm-start from yesterday if available, else default.
    x0 = warm_start.vector if warm_start is not None else DEFAULT_START.copy()
    # Make sure the starting point is inside the bounds.
    x0 = np.clip(x0, PARAM_LOWER + 1e-6, PARAM_UPPER - 1e-6)

    result = least_squares(
        fun=_residuals,
        x0=x0,
        args=(tenors, observed),
        bounds=(PARAM_LOWER, PARAM_UPPER),
        method="trf",  # Trust Region Reflective: well-suited for bounded least-squares
        ftol=1e-10,
        xtol=1e-10,
        max_nfev=2000,
    )

    # Fit diagnostics.
    residuals_pct = result.fun
    residuals_bps = residuals_pct * 100.0
    rmse_bps = float(np.sqrt(np.mean(residuals_bps ** 2)))
    max_resid_bps = float(np.max(np.abs(residuals_bps)))

    # Fit status logic:
    #   - RMSE > FAIL threshold: FAIL regardless of convergence
    #   - Optimizer didn't converge AND RMSE > WARN threshold: FAIL
    #   - Optimizer didn't converge BUT RMSE is fine: WARN
    #   - Converged AND RMSE > WARN threshold: WARN
    #   - Converged AND RMSE acceptable: OK
    if rmse_bps > RMSE_FAIL_BPS:
        fit_status = "FAIL"
    elif not result.success and rmse_bps > RMSE_WARN_BPS:
        fit_status = "FAIL"
        logger.warning(f"{obs_date}: non-convergence + high RMSE ({rmse_bps:.1f} bps)")
    elif not result.success:
        fit_status = "WARN"
        logger.info(f"{obs_date}: optimizer hit iteration cap but RMSE is acceptable ({rmse_bps:.1f} bps)")
    elif rmse_bps > RMSE_WARN_BPS:
        fit_status = "WARN"
    else:
        fit_status = "OK"

    return NSSParams(
        beta0=float(result.x[0]),
        beta1=float(result.x[1]),
        beta2=float(result.x[2]),
        beta3=float(result.x[3]),
        lam1=float(result.x[4]),
        lam2=float(result.x[5]),
        obs_date=obs_date,
        rmse_bps=rmse_bps,
        max_resid_bps=max_resid_bps,
        n_tenors_used=len(tenors),
        fit_status=fit_status,
    )


def _load_yields_by_date() -> pd.DataFrame:
    """Pull all yields from the database, grouped by date.

    Returns a long DataFrame with columns [obs_date, tenor_years, yield_pct, is_stale].
    Excludes rows flagged as stale.
    """
    with get_connection() as conn:
        df = pd.read_sql_query(
            """
            SELECT obs_date, tenor_years, yield_pct, is_stale
            FROM yields_daily
            WHERE is_stale = 0
            ORDER BY obs_date, tenor_years
            """,
            conn,
            parse_dates=["obs_date"],
        )
    return df


def _write_params(params_list: list[NSSParams]) -> int:
    """Persist a list of NSSParams to the nss_params table (INSERT OR REPLACE)."""
    rows = [
        (
            str(p.obs_date.date() if hasattr(p.obs_date, "date") else p.obs_date),
            p.beta0, p.beta1, p.beta2, p.beta3, p.lam1, p.lam2,
            p.rmse_bps, p.max_resid_bps, p.n_tenors_used, p.fit_status,
        )
        for p in params_list
    ]
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO nss_params
                (obs_date, beta0, beta1, beta2, beta3, lam1, lam2,
                 rmse_bps, max_resid_bps, n_tenors_used, fit_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def fit_all_dates(min_tenors_required: int = 6) -> dict:
    """Fit NSS for every date in yields_daily and persist results.

    Args:
        min_tenors_required: skip days with fewer observed tenors than this.

    Returns:
        Run statistics: number fit, status breakdown, RMSE distribution.
    """
    initialize_schema()
    df = _load_yields_by_date()

    if df.empty:
        raise ValueError("No yields in database. Run src.ingest first.")

    fitted_params: list[NSSParams] = []
    skipped_dates = 0
    warm_start: Optional[NSSParams] = None

    for obs_date, day_df in df.groupby("obs_date"):
        if len(day_df) < min_tenors_required:
            skipped_dates += 1
            continue

        day_df_sorted = day_df.sort_values("tenor_years")
        try:
            params = fit_nss(
                tenors=day_df_sorted["tenor_years"].values,
                yields_pct=day_df_sorted["yield_pct"].values,
                obs_date=obs_date,
                warm_start=warm_start,
            )
            fitted_params.append(params)
            # Use this fit as warm start for next day only if it's good.
            if params.fit_status in ("OK", "WARN"):
                warm_start = params
        except Exception as e:
            logger.error(f"{obs_date}: fit failed with {type(e).__name__}: {e}")
            skipped_dates += 1

    n_written = _write_params(fitted_params)

    # Stats summary
    rmse_values = np.array([p.rmse_bps for p in fitted_params])
    status_counts = {
        "OK": sum(1 for p in fitted_params if p.fit_status == "OK"),
        "WARN": sum(1 for p in fitted_params if p.fit_status == "WARN"),
        "FAIL": sum(1 for p in fitted_params if p.fit_status == "FAIL"),
    }

    return {
        "dates_fitted": n_written,
        "dates_skipped": skipped_dates,
        "status_counts": status_counts,
        "rmse_bps_mean": float(np.mean(rmse_values)),
        "rmse_bps_median": float(np.median(rmse_values)),
        "rmse_bps_p95": float(np.percentile(rmse_values, 95)),
        "rmse_bps_max": float(np.max(rmse_values)),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    stats = fit_all_dates()
    print("\nNSS fitting complete:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
