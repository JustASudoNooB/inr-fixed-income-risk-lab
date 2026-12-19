"""PCA analytics on daily yield-curve changes.

Two outputs we care about:
  1. The first three principal components, interpreted as level/slope/curvature.
     Used both as a diagnostic (do the loadings have the textbook shapes?) and
     as data-driven shock shapes for Phase 8 stress testing.
  2. A "1-sigma PC1 shock" scenario — the shape of the typical bad day along
     the first principal component.

Why daily changes, not levels:
  Yield levels are non-stationary (secular trend dominates variance). PCA on
  levels would just tell you "rates went down over five years". PCA on daily
  changes captures HOW the curve moves — which is what stress testing cares
  about. This is a standard convention and an interview talking point.

Standardization:
  We do NOT standardize the daily changes before PCA. Reason: the natural
  scale of yield changes (bps) is the same across tenors, so PCA on raw
  changes preserves the magnitudes we care about. Standardizing would force
  each tenor to equal variance, which would distort the level/slope/curvature
  interpretation — short rates are more volatile than long rates on average,
  and we want PC1 to reflect that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.db import get_connection


# The fixed tenor set on which PCA is run. These must be a subset of what
# yields_daily contains. Using all 11 tenors gives the cleanest decomposition.
PCA_TENORS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)


@dataclass(frozen=True)
class PCAResult:
    """Result of running PCA on the daily yield-change matrix."""
    tenors: np.ndarray              # which tenors the rows of the loadings represent
    explained_variance_ratio: np.ndarray  # fraction of variance per component
    components: np.ndarray          # shape (n_components, n_tenors), each row is a PC loading
    daily_change_std_bps: np.ndarray  # per-tenor std dev of daily changes, in bps
    n_observations: int


def load_daily_changes(tenors: Sequence[float] = PCA_TENORS) -> pd.DataFrame:
    """Load daily yield changes for the specified tenors.

    Returns a DataFrame indexed by date with one column per tenor. Drops
    business-day gaps (rows with any NaN). Changes are in percent (matching
    our yield storage convention); multiply by 100 to get bps.
    """
    with get_connection() as conn:
        df = pd.read_sql_query(
            """
            SELECT obs_date, tenor_years, yield_pct
            FROM yields_daily
            WHERE is_stale = 0 AND tenor_years IN ({})
            ORDER BY obs_date, tenor_years
            """.format(",".join(["?"] * len(tenors))),
            conn,
            params=list(tenors),
            parse_dates=["obs_date"],
        )

    wide = df.pivot(index="obs_date", columns="tenor_years", values="yield_pct")
    wide = wide[list(tenors)]  # canonical column order
    # Daily differences. Drop the first row (NaN) and any subsequent row with NaN.
    changes = wide.diff().dropna(how="any")
    return changes


def run_pca(daily_changes: pd.DataFrame, n_components: int = 3) -> PCAResult:
    """Fit PCA to the daily yield-change matrix.

    Args:
        daily_changes: DataFrame from load_daily_changes (columns are tenors).
        n_components: number of components to retain (default 3 — L/S/C).

    Returns:
        PCAResult with components, explained variance, and tenor labels.
    """
    X = daily_changes.values  # shape (n_dates, n_tenors)
    pca = PCA(n_components=n_components)
    pca.fit(X)

    # Per-tenor std in bps (for the "1-sigma shock" scaling later).
    daily_std_bps = daily_changes.std().values * 100.0

    return PCAResult(
        tenors=np.array(daily_changes.columns.values),
        explained_variance_ratio=pca.explained_variance_ratio_,
        components=pca.components_,
        daily_change_std_bps=daily_std_bps,
        n_observations=len(daily_changes),
    )


def interpret_components(result: PCAResult) -> dict[str, str]:
    """Classify each component as level / slope / curvature based on its loading shape.

    Heuristic:
      - All-positive (or all-negative) loadings -> 'level'
      - Sign change once (e.g., negative at short end, positive at long end)
        -> 'slope'
      - Sign changes twice (e.g., negative-positive-negative pattern) -> 'curvature'
    """
    interpretations = {}
    for i, loading in enumerate(result.components):
        # Force a consistent sign convention: PC1 should have positive level loading.
        if loading.mean() < 0:
            loading = -loading
        # Count sign changes
        sign_changes = np.sum(np.diff(np.sign(loading)) != 0)
        if sign_changes == 0:
            interp = "level"
        elif sign_changes == 1:
            interp = "slope"
        elif sign_changes == 2:
            interp = "curvature"
        else:
            interp = f"complex ({sign_changes} sign changes)"
        interpretations[f"PC{i+1}"] = interp
    return interpretations


def pca_factor_shock(
    result: PCAResult,
    component_index: int = 0,
    n_sigma: float = 1.0,
    tenors: np.ndarray = None,
) -> dict[float, float]:
    """Generate a tenor-by-tenor shift (in bps) corresponding to an n-sigma move
    along the chosen principal component.

    Args:
        result: a fitted PCAResult.
        component_index: which PC (0 = PC1, 1 = PC2, etc.).
        n_sigma: size of the shock in standard deviations of that component's score.
        tenors: tenors at which to report the shock. Defaults to all PCA tenors.

    Returns:
        dict mapping tenor -> shift in bps.

    Methodology:
      - The PC loading is a unit vector in tenor space (sum of squares = 1).
      - The standard deviation of the PC's score is sqrt(explained_variance_i).
      - An n-sigma shock applies (n * sigma_i * loading_i) to each tenor.
      - Loadings are dimensionless per-tenor; the score's variance is in (yield-change-pct)^2.
      - So shock at tenor k = n * sqrt(var_k) * loading_k in PERCENT.
      - Multiply by 100 to get bps.
    """
    if tenors is None:
        tenors = result.tenors

    # PCA score's standard deviation in the units of the input data (percent).
    # Note: scikit-learn's explained_variance_ is in the units of the input data squared.
    # We need its square root.
    # But our PCA was run via .fit() not .fit_transform(), so use the relationship:
    #   total_variance = sum(eigenvalues)
    #   explained_variance_ratio_i = eigenvalue_i / total_variance
    # We need eigenvalue_i directly. Compute from the variance ratio and total variance.
    total_var = (result.daily_change_std_bps / 100.0).var() if False else None
    # Simpler: compute eigenvalues from the data directly.
    # We re-run PCA's transform-equivalent here.
    # Cleaner: store the eigenvalues. Let me get them from the loadings themselves.
    # Actually scikit-learn exposes them as pca.explained_variance_, which we need.
    # Since we didn't store that, compute on the fly:
    pca_eigenvalues = result.explained_variance_ratio * np.sum(
        (result.daily_change_std_bps / 100.0) ** 2
    )
    score_sd_pct = np.sqrt(pca_eigenvalues[component_index])

    loading = result.components[component_index]
    # Force sign convention: PC1 should have positive level loading.
    if component_index == 0 and loading.mean() < 0:
        loading = -loading

    # Map requested tenors to the loading values (must be in result.tenors).
    shock_bps = {}
    for t in tenors:
        if t not in result.tenors:
            raise ValueError(f"Tenor {t} not in PCA tenor set {result.tenors}")
        idx = np.where(result.tenors == t)[0][0]
        # Shock in percent = n * score_sd * loading. Multiply by 100 for bps.
        shock_bps[float(t)] = float(n_sigma * score_sd_pct * loading[idx] * 100.0)

    return shock_bps


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    print("Loading daily changes...")
    changes = load_daily_changes()
    print(f"  {len(changes)} days x {len(changes.columns)} tenors")
    print(f"  Date range: {changes.index.min().date()} to {changes.index.max().date()}")

    print(f"\nPer-tenor daily change volatility (bps):")
    for t, sd in zip(changes.columns, changes.std() * 100):
        print(f"  {t:>5.2f}Y:  {sd:>5.2f} bps/day")

    print("\nRunning PCA...")
    result = run_pca(changes, n_components=5)

    print(f"\nExplained variance by component:")
    for i, ratio in enumerate(result.explained_variance_ratio):
        print(f"  PC{i+1}:  {ratio*100:>5.2f}%   (cumulative: {result.explained_variance_ratio[:i+1].sum()*100:>5.2f}%)")

    interps = interpret_components(result)
    print(f"\nInterpretation:")
    for pc, interp in interps.items():
        print(f"  {pc}: {interp}")

    print(f"\nPC1 loadings (level):")
    for t, w in zip(result.tenors, result.components[0]):
        sign = "+" if w >= 0 else ""
        print(f"  {t:>5.2f}Y:  {sign}{w:.4f}")

    print(f"\nPC2 loadings (slope):")
    for t, w in zip(result.tenors, result.components[1]):
        sign = "+" if w >= 0 else ""
        print(f"  {t:>5.2f}Y:  {sign}{w:.4f}")

    print(f"\n1-sigma shock along PC1 (bps by tenor):")
    shock = pca_factor_shock(result, component_index=0, n_sigma=1.0)
    for t, bps in shock.items():
        sign = "+" if bps >= 0 else ""
        print(f"  {t:>5.2f}Y:  {sign}{bps:>5.2f} bps")
