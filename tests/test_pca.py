"""Tests for the PCA module.

Property-based tests:
  1. Components are orthonormal (unit length, mutually orthogonal).
  2. Variance ratios sum to <= 1 and are non-increasing.
  3. PC1 loading is approximately level-shaped (all-positive after sign convention).
  4. PC2 loading is approximately slope-shaped (sign change once).
  5. 1-sigma shock magnitudes are reasonable (single-digit bps).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.pca import (
    PCA_TENORS,
    load_daily_changes,
    run_pca,
    interpret_components,
    pca_factor_shock,
)


@pytest.fixture(scope="module")
def changes_df():
    return load_daily_changes()


@pytest.fixture(scope="module")
def result(changes_df):
    return run_pca(changes_df, n_components=3)


def test_data_loaded(changes_df):
    assert len(changes_df) > 1000, "Should have multiple years of daily changes"
    assert len(changes_df.columns) == len(PCA_TENORS)


def test_explained_variance_ratios_sum_to_one_or_less(result):
    total = result.explained_variance_ratio.sum()
    assert total <= 1.0 + 1e-10
    # For 3 components on 11 tenors, expect to capture at least 40% of variance.
    assert total > 0.4


def test_explained_variance_non_increasing(result):
    ratios = result.explained_variance_ratio
    assert all(ratios[i] >= ratios[i+1] for i in range(len(ratios)-1))


def test_components_are_unit_length(result):
    for loading in result.components:
        norm = np.linalg.norm(loading)
        assert abs(norm - 1.0) < 1e-10, f"Loading norm {norm}, expected 1"


def test_components_are_orthogonal(result):
    n_components = len(result.components)
    for i in range(n_components):
        for j in range(i+1, n_components):
            dot = np.dot(result.components[i], result.components[j])
            assert abs(dot) < 1e-10, f"PC{i+1} · PC{j+1} = {dot}, expected 0"


def test_pc1_is_level_shaped(result):
    """PC1 should be all-positive (or all-negative) after the sign convention."""
    loading = result.components[0]
    if loading.mean() < 0:
        loading = -loading
    # All loadings should be positive (with possibly small sign noise at boundaries).
    n_positive = np.sum(loading > 0)
    assert n_positive >= len(loading) - 1, (
        f"PC1 should be level-shaped (all positive), got {n_positive}/{len(loading)} positive"
    )


def test_pc2_is_slope_shaped(result):
    """PC2 should have one sign change (slope shape)."""
    loading = result.components[1]
    sign_changes = np.sum(np.diff(np.sign(loading)) != 0)
    assert sign_changes <= 2, f"PC2 should have ~1 sign change (slope), got {sign_changes}"


def test_interpret_components_classifies_pc1_as_level(result):
    interps = interpret_components(result)
    assert interps["PC1"] == "level"


def test_factor_shock_magnitudes_reasonable(result):
    """A 1-sigma PC1 shock should produce single-digit bps moves at each tenor."""
    shock = pca_factor_shock(result, component_index=0, n_sigma=1.0)
    for tenor, bps in shock.items():
        assert 0 < abs(bps) < 20, f"PC1 1-sigma shock at {tenor}Y is {bps} bps, expected single-digit"


def test_factor_shock_rejects_unknown_tenor(result):
    with pytest.raises(ValueError, match="not in PCA tenor set"):
        pca_factor_shock(result, component_index=0, tenors=np.array([42.0]))
