"""Generate a realistic synthetic INR G-Sec yield dataset.

This produces a CSV in the format expected by src/ingest.py — same columns,
same date and tenor conventions — so the rest of the pipeline doesn't care
whether the data is synthetic or real RBI.

Design philosophy:
- Match the broad-strokes path of real INR rates: pre-COVID levels,
  RBI cutting cycle 2020, low rates 2020-2021, 2022 hiking cycle,
  stabilization 2023-2026.
- Add realistic curve dynamics: level/slope/curvature factors
  evolving over time, with daily noise.
- Match real INR curve shape: usually upward-sloping with a hump in
  the 7-10Y range.
- Include occasional missing days (RBI holidays) and a few stale
  quotes at the long end to stress-test the ingest pipeline.

Output: data/raw/synthetic_inr_yields.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibility — fixed seed so the dataset is the same every time.
SEED = 42
rng = np.random.default_rng(SEED)

# Tenors we publish (years).
TENORS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
TENOR_LABELS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"]

# Date range: Jan 2019 to mid-May 2026 (matches the "today" of the project).
START = pd.Timestamp("2019-01-01")
END = pd.Timestamp("2026-05-15")

# Indian market holidays — approximate, just enough to make the dataset realistic.
# We drop weekends + ~20 holidays per year. Specific dates aren't critical;
# the pipeline must be robust to gaps regardless.
def _generate_business_dates() -> pd.DatetimeIndex:
    """Generate business days, then drop a sample of holidays per year."""
    all_bdays = pd.bdate_range(start=START, end=END)
    # Drop a random ~7% of business days as "holidays". This is rough but realistic
    # (India has ~15-20 trading holidays/year on top of weekends).
    n_drop = int(len(all_bdays) * 0.07)
    drop_idx = rng.choice(len(all_bdays), size=n_drop, replace=False)
    keep_mask = np.ones(len(all_bdays), dtype=bool)
    keep_mask[drop_idx] = False
    return all_bdays[keep_mask]


def _nelson_siegel(tau: np.ndarray, beta0: float, beta1: float, beta2: float, lam: float) -> np.ndarray:
    """Standard Nelson-Siegel functional form. Yields in percent."""
    term = lam * tau
    # Avoid divide-by-zero at tau=0
    term = np.where(term < 1e-8, 1e-8, term)
    decay = (1 - np.exp(-term)) / term
    return beta0 + beta1 * decay + beta2 * (decay - np.exp(-term))


def _generate_factor_path(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Generate the time-series of NS factors (beta0, beta1, beta2) that drive the curve.

    These move with a regime-aware mean-reverting process calibrated to roughly
    match the real INR macro story 2019-2026.
    """
    n = len(dates)

    # Target levels for beta0 (long rate) by regime.
    # beta0 ~ long-end yield asymptote.
    beta0_target = np.empty(n)
    for i, d in enumerate(dates):
        if d < pd.Timestamp("2020-03-15"):
            beta0_target[i] = 7.4  # pre-COVID stable
        elif d < pd.Timestamp("2022-04-01"):
            beta0_target[i] = 6.2  # COVID-era easing, low rates
        elif d < pd.Timestamp("2023-04-01"):
            beta0_target[i] = 7.5  # hiking cycle
        elif d < pd.Timestamp("2025-01-01"):
            beta0_target[i] = 7.2  # peak/plateau
        else:
            beta0_target[i] = 6.9  # gradual easing 2025-2026

    # beta1 controls short-end slope (negative means upward-sloping curve).
    # In an inverted yield curve, this would be positive. We mostly stay upward-sloping.
    beta1_target = np.full(n, -1.2)
    # During the 2022-2023 hiking period, the curve flattened — short end caught up.
    flatten_mask = (dates >= pd.Timestamp("2022-06-01")) & (dates <= pd.Timestamp("2023-12-01"))
    beta1_target[flatten_mask] = -0.4

    # beta2 controls the hump. INR curve has a real hump around 7-10Y.
    beta2_target = np.full(n, 0.8)

    # AR(1) process around the target for each factor.
    # phi closer to 1 → more persistent.
    def _ar1(target: np.ndarray, phi: float, sigma: float, x0: float) -> np.ndarray:
        x = np.empty(n)
        x[0] = x0
        eps = rng.normal(0, sigma, size=n)
        for t in range(1, n):
            x[t] = phi * x[t-1] + (1 - phi) * target[t] + eps[t]
        return x

    beta0 = _ar1(beta0_target, phi=0.985, sigma=0.025, x0=beta0_target[0])
    beta1 = _ar1(beta1_target, phi=0.97, sigma=0.04, x0=beta1_target[0])
    beta2 = _ar1(beta2_target, phi=0.95, sigma=0.08, x0=beta2_target[0])

    # lambda controls where the hump sits. Hold roughly constant; small drift.
    lam_target = np.full(n, 0.45)
    lam = _ar1(lam_target, phi=0.99, sigma=0.005, x0=0.45)
    # Clip lambda to a safe range — Nelson-Siegel breaks down at lambda very close to 0.
    lam = np.clip(lam, 0.2, 0.8)

    return pd.DataFrame({
        "obs_date": dates,
        "beta0": beta0,
        "beta1": beta1,
        "beta2": beta2,
        "lam": lam,
    })


def _generate_yields(factors: pd.DataFrame) -> pd.DataFrame:
    """Apply the Nelson-Siegel formula at each date to get the full yield curve."""
    rows = []
    for _, row in factors.iterrows():
        ys = _nelson_siegel(TENORS, row.beta0, row.beta1, row.beta2, row.lam)
        # Add small per-tenor idiosyncratic noise (a few bps) to mimic the fact
        # that real observed yields don't perfectly lie on a parametric curve.
        ys = ys + rng.normal(0, 0.03, size=len(TENORS))
        # Long end is noisier in real life (less liquid).
        ys[-3:] += rng.normal(0, 0.02, size=3)
        for tenor, y in zip(TENORS, ys):
            rows.append({"obs_date": row.obs_date, "tenor_years": tenor, "yield_pct": y})
    return pd.DataFrame(rows)


def _inject_data_issues(yields_long: pd.DataFrame) -> pd.DataFrame:
    """Inject realistic data quality issues that ingest.py should handle:
    - Stale quotes at the long end (held-over reference).
    - A handful of missing (date, tenor) cells.
    """
    df = yields_long.copy()

    # 1. Stale quotes: for ~3% of 20Y and 30Y observations, copy the previous day's value.
    long_end_mask = df["tenor_years"].isin([20.0, 30.0])
    long_end_idx = df[long_end_mask].sort_values(["tenor_years", "obs_date"]).index
    n_stale = int(len(long_end_idx) * 0.03)
    stale_positions = rng.choice(long_end_idx[1:], size=n_stale, replace=False)
    for pos in stale_positions:
        # Find the previous day's yield for this tenor.
        tenor = df.loc[pos, "tenor_years"]
        date = df.loc[pos, "obs_date"]
        prev = df[(df["tenor_years"] == tenor) & (df["obs_date"] < date)].sort_values("obs_date")
        if len(prev) > 0:
            df.loc[pos, "yield_pct"] = prev.iloc[-1]["yield_pct"]

    # 2. Missing data: drop ~0.5% of (date, tenor) cells at random.
    n_drop = int(len(df) * 0.005)
    drop_idx = rng.choice(df.index, size=n_drop, replace=False)
    df = df.drop(index=drop_idx).reset_index(drop=True)

    return df


def _to_wide_csv_format(yields_long: pd.DataFrame) -> pd.DataFrame:
    """Convert long-format yields to the wide CSV format that RBI DBIE publishes
    (one row per date, one column per tenor). This is what src/ingest.py expects.
    """
    wide = yields_long.pivot(index="obs_date", columns="tenor_years", values="yield_pct")
    # Rename columns from float tenors to the standard string labels.
    tenor_to_label = dict(zip(TENORS, TENOR_LABELS))
    wide = wide.rename(columns=tenor_to_label)
    # Reorder columns to canonical order.
    wide = wide[TENOR_LABELS]
    # Round to 4 decimal places — matches typical RBI publication precision.
    wide = wide.round(4)
    # Move date out of the index into a regular column called "Date" (RBI's label).
    wide.index.name = "Date"
    return wide.reset_index()


def main():
    out_dir = Path(__file__).resolve().parent.parent / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "synthetic_inr_yields.csv"

    print(f"Generating synthetic INR G-Sec yields from {START.date()} to {END.date()}...")
    dates = _generate_business_dates()
    print(f"  {len(dates)} observation dates (after dropping ~7% as holidays)")

    factors = _generate_factor_path(dates)
    print(f"  Generated NS factor path: beta0 range [{factors.beta0.min():.2f}, {factors.beta0.max():.2f}]")

    yields_long = _generate_yields(factors)
    print(f"  Computed yields for {len(TENORS)} tenors × {len(dates)} dates = {len(yields_long)} observations")

    yields_long = _inject_data_issues(yields_long)
    print(f"  After injecting realistic data issues: {len(yields_long)} observations")

    wide_df = _to_wide_csv_format(yields_long)
    wide_df.to_csv(out_path, index=False)
    print(f"\nWritten to: {out_path}")
    print(f"\nFirst 5 rows preview:")
    print(wide_df.head().to_string(index=False))
    print(f"\nLast 5 rows preview:")
    print(wide_df.tail().to_string(index=False))
    print(f"\nSummary statistics by tenor:")
    print(yields_long.groupby("tenor_years")["yield_pct"].describe()[["mean", "std", "min", "max"]].round(2))


if __name__ == "__main__":
    main()
