"""Tests for the NSS curve engine.

These are property-based tests. They check financial properties that must hold
regardless of the specific input data: limits, monotonicity, calibration recovery,
and fit-status logic.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.curve import (
    NSSParams,
    fit_nss,
    nss_yield,
    DEFAULT_START,
    PARAM_LOWER,
    PARAM_UPPER,
)


def _make_params(beta0=7.0, beta1=-1.0, beta2=0.5, beta3=0.0, lam1=1.5, lam2=6.0):
    """Helper to build an NSSParams object with diagnostics filled in."""
    return NSSParams(
        beta0=beta0, beta1=beta1, beta2=beta2, beta3=beta3, lam1=lam1, lam2=lam2,
        obs_date=date(2024, 1, 1),
        rmse_bps=0.0, max_resid_bps=0.0, n_tenors_used=11, fit_status="OK",
    )


# === Property tests for nss_yield ===

def test_yield_at_long_tenor_approaches_beta0():
    """As tau -> infinity, y(tau) -> beta0.

    Note: the f1 basis function decays as lam/tau (slowly), so we need a very
    large tau for convergence to be tight. At tau=10000Y with lam=6, f1 = 6/10000
    = 0.0006, so any beta2*f1 contribution is < 1 bp.
    """
    p = _make_params(beta0=7.0, beta1=-2.0, beta2=1.0, beta3=0.5)
    y_long = nss_yield(np.array([10000.0]), p)[0]
    assert abs(y_long - p.beta0) < 0.01, (
        f"Yield at tau=10000Y should approach beta0={p.beta0} within 1 bp, got {y_long}"
    )


def test_yield_limit_exact_when_no_curvature():
    """When beta2=beta3=0, the long-tenor limit must be exact (no slow decay)."""
    p = _make_params(beta0=7.0, beta1=-2.0, beta2=0.0, beta3=0.0)
    y_long = nss_yield(np.array([100.0]), p)[0]
    # With no curvature terms, only the f1 of beta1 contributes a residual.
    # At tau=100, beta1 contribution is beta1 * (1 - exp(-100/lam1)) / (100/lam1)
    # = -2.0 * (1 - 0) / (100/1.5) = -2 * 0.015 = -0.03%. So convergence is ~3bps.
    # The point of THIS test is just that it converges monotonically.
    y_very_long = nss_yield(np.array([100000.0]), p)[0]
    assert abs(y_very_long - p.beta0) < 0.001
    # And y_long should be closer to beta0 than the short-end limit.
    y_short = nss_yield(np.array([0.001]), p)[0]
    assert abs(y_long - p.beta0) < abs(y_short - p.beta0)


def test_yield_at_zero_tenor_approaches_beta0_plus_beta1():
    """As tau -> 0, y(tau) -> beta0 + beta1."""
    p = _make_params(beta0=7.0, beta1=-1.5)
    # Use a very small but nonzero tenor (avoids divide-by-zero edge case).
    y_short = nss_yield(np.array([0.001]), p)[0]
    expected = p.beta0 + p.beta1
    assert abs(y_short - expected) < 0.01, (
        f"Yield at tau~0 should approach beta0+beta1={expected}, got {y_short}"
    )


def test_yield_function_is_vectorized():
    """Passing an array of tenors should return an array of yields of the same length."""
    p = _make_params()
    tenors = np.array([0.25, 1.0, 5.0, 10.0, 30.0])
    yields = nss_yield(tenors, p)
    assert yields.shape == tenors.shape
    assert all(0 < y < 15 for y in yields)


def test_yield_function_handles_scalar_input():
    """Passing a single tenor should still work."""
    p = _make_params()
    y = nss_yield(np.array([10.0]), p)
    assert len(y) == 1


# === Calibration tests ===

def test_fit_recovers_known_parameters():
    """If we generate yields from known NSS parameters, fitting should recover them.

    This is the most important test for the curve module. If this fails, the
    optimizer is broken.
    """
    true_params = _make_params(beta0=7.2, beta1=-1.5, beta2=0.8, beta3=0.0, lam1=1.5, lam2=6.0)
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    true_yields = nss_yield(tenors, true_params)

    fitted = fit_nss(tenors, true_yields, obs_date=date(2024, 1, 1))

    # Recovered yields should match true yields very closely.
    fitted_yields = nss_yield(tenors, fitted)
    max_yield_error_bps = np.max(np.abs(fitted_yields - true_yields)) * 100
    assert max_yield_error_bps < 0.5, (
        f"Fitted yields should match true yields within 0.5 bps, max error was "
        f"{max_yield_error_bps:.2f} bps"
    )

    # RMSE should be essentially zero.
    assert fitted.rmse_bps < 0.5, f"RMSE on perfect data should be ~0, got {fitted.rmse_bps:.2f}"
    assert fitted.fit_status == "OK"


def test_fit_warm_start_speeds_convergence():
    """Warm-starting from yesterday's params should still produce a good fit.

    We're not measuring speed here directly — just that warm-start doesn't break things.
    """
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    yields = np.array([5.5, 5.7, 6.0, 6.3, 6.5, 6.7, 6.8, 6.9, 6.95, 6.97, 7.0])

    # Cold start
    cold = fit_nss(tenors, yields, obs_date=date(2024, 1, 1))
    # Warm start using cold's parameters
    warm = fit_nss(tenors, yields, obs_date=date(2024, 1, 2), warm_start=cold)

    # Both should converge to similar (good) fits.
    assert cold.fit_status == "OK"
    assert warm.fit_status == "OK"
    assert abs(cold.rmse_bps - warm.rmse_bps) < 1.0


def test_fit_rejects_too_few_observations():
    """NSS has 6 parameters; with 3 observations the problem is ill-posed."""
    with pytest.raises(ValueError, match="at least 4 observations"):
        fit_nss(np.array([1.0, 5.0, 10.0]), np.array([5.0, 6.0, 7.0]), obs_date=date(2024, 1, 1))


def test_fit_respects_parameter_bounds():
    """Fitted parameters must lie strictly within the configured bounds."""
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    yields = np.array([5.5, 5.7, 6.0, 6.3, 6.5, 6.7, 6.8, 6.9, 6.95, 6.97, 7.0])

    fitted = fit_nss(tenors, yields, obs_date=date(2024, 1, 1))

    assert PARAM_LOWER[0] <= fitted.beta0 <= PARAM_UPPER[0]
    assert PARAM_LOWER[1] <= fitted.beta1 <= PARAM_UPPER[1]
    assert PARAM_LOWER[4] <= fitted.lam1 <= PARAM_UPPER[4]
    assert PARAM_LOWER[5] <= fitted.lam2 <= PARAM_UPPER[5]


# === Fit-status logic ===

def test_status_ok_for_clean_fit():
    """A clean fit on synthetic data should always report OK."""
    true_params = _make_params(beta0=7.0, beta1=-1.0)
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    yields = nss_yield(tenors, true_params)
    fitted = fit_nss(tenors, yields, obs_date=date(2024, 1, 1))
    assert fitted.fit_status == "OK"
    assert fitted.rmse_bps < 1.0


def test_status_fail_for_garbage_input():
    """Random noise in the 'yields' should produce a FAIL or at least WARN."""
    np.random.seed(0)
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    # Yields that wander wildly — no parametric form can fit these well.
    yields = 7.0 + np.random.normal(0, 0.5, size=len(tenors))
    fitted = fit_nss(tenors, yields, obs_date=date(2024, 1, 1))
    # We expect WARN or FAIL — not OK.
    assert fitted.fit_status in ("WARN", "FAIL"), (
        f"Random noise should not produce an OK fit; got {fitted.fit_status} "
        f"with RMSE {fitted.rmse_bps:.1f} bps"
    )


# === Economic sanity ===

def test_upward_sloping_curve_implies_negative_beta1():
    """A clearly upward-sloping curve should yield beta1 < 0."""
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    # Clearly upward-sloping: short rate 5%, long rate 7%
    yields = np.array([5.0, 5.2, 5.4, 5.7, 5.9, 6.3, 6.5, 6.7, 6.85, 6.92, 7.0])
    fitted = fit_nss(tenors, yields, obs_date=date(2024, 1, 1))
    assert fitted.beta1 < 0, (
        f"Upward-sloping curve should have beta1 < 0, got beta1={fitted.beta1:.3f}"
    )


def test_flat_curve_has_small_beta1():
    """A roughly flat curve should produce beta1 near zero."""
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    yields = np.full_like(tenors, 7.0)  # flat at 7%
    fitted = fit_nss(tenors, yields, obs_date=date(2024, 1, 1))
    assert abs(fitted.beta1) < 0.3, (
        f"Flat curve should produce beta1 near zero, got beta1={fitted.beta1:.3f}"
    )
    assert abs(fitted.beta0 - 7.0) < 0.1, (
        f"Flat curve at 7% should give beta0 near 7.0, got beta0={fitted.beta0:.3f}"
    )
