"""Tests for the liability engine.

Property-based tests focusing on:
  1. PV calibration: built liabilities have PV equal to target on reference curve.
  2. Cashflow shape: deferment respected, post-deferment growth, mortality decay.
  3. Duration: longer-duration liabilities than the asset portfolio (the ALM gap).
  4. Persistence: save/load round trip.
  5. Sign convention: liability PV moves the right way under rate shocks.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.curve import NSSParams
from src.liabilities import (
    DEFAULT_LIABILITY_SPEC,
    LiabilityProfileSpec,
    build_liability_cashflows,
    compute_liability_metrics,
    compute_duration_gap,
    define_default_liabilities,
    load_liability_cashflows,
    save_liability_cashflows,
)


def _flat_curve(yield_pct: float) -> NSSParams:
    return NSSParams(
        beta0=yield_pct, beta1=0.0, beta2=0.0, beta3=0.0,
        lam1=1.5, lam2=6.0,
        obs_date=date(2024, 1, 1),
        rmse_bps=0.0, max_resid_bps=0.0, n_tenors_used=11, fit_status="OK",
    )


# =====================================================================
# Cashflow construction
# =====================================================================

def test_pv_equals_target_on_reference_curve():
    """The built cashflow stream must have PV equal to target on the calibration curve."""
    spec = LiabilityProfileSpec(
        name="TEST", horizon_years=30.0, payment_freq=2,
        target_pv_inr=100_00_00_000, deferment_years=5.0, mortality_rate=0.04,
    )
    curve = _flat_curve(6.5)
    times, amounts = build_liability_cashflows(spec, curve)
    metrics = compute_liability_metrics(times, amounts, curve)
    rel_diff = abs(metrics.pv_inr - spec.target_pv_inr) / spec.target_pv_inr
    assert rel_diff < 1e-9, (
        f"PV calibration off: built PV ₹{metrics.pv_inr/1e7:.2f} Cr, "
        f"target ₹{spec.target_pv_inr/1e7:.2f} Cr"
    )


def test_cashflows_are_zero_during_deferment():
    """For tau < deferment_years, cashflow should be zero."""
    spec = LiabilityProfileSpec(
        name="TEST", horizon_years=30.0, payment_freq=2,
        target_pv_inr=100_00_00_000, deferment_years=5.0, mortality_rate=0.04,
    )
    curve = _flat_curve(6.5)
    times, amounts = build_liability_cashflows(spec, curve)
    # All cashflows at t <= 5 should be zero
    pre_deferment = amounts[times <= 5.0]
    assert np.all(pre_deferment == 0), (
        f"Cashflows during deferment should be zero, got non-zero at "
        f"{times[(times <= 5.0) & (amounts > 0)]}"
    )


def test_cashflows_positive_after_deferment():
    """For tau > deferment, cashflows must be strictly positive."""
    spec = LiabilityProfileSpec(
        name="TEST", horizon_years=30.0, payment_freq=2,
        target_pv_inr=100_00_00_000, deferment_years=5.0, mortality_rate=0.04,
    )
    curve = _flat_curve(6.5)
    times, amounts = build_liability_cashflows(spec, curve)
    post_deferment = amounts[times > 5.0]
    assert np.all(post_deferment > 0), "All post-deferment cashflows should be positive"


def test_cashflow_peak_location():
    """For our parametric form, peak should occur near deferment + 1/mortality_rate."""
    spec = LiabilityProfileSpec(
        name="TEST", horizon_years=40.0, payment_freq=2,
        target_pv_inr=100_00_00_000, deferment_years=5.0, mortality_rate=0.04,
    )
    curve = _flat_curve(6.5)
    times, amounts = build_liability_cashflows(spec, curve)
    peak_idx = np.argmax(amounts)
    peak_time = times[peak_idx]
    expected_peak = 5.0 + 1.0 / 0.04  # 30 years for these params
    # Allow 2-year tolerance because discrete sampling.
    assert abs(peak_time - expected_peak) < 2.0, (
        f"Peak cashflow at {peak_time}Y, expected near {expected_peak}Y"
    )


def test_more_deferment_means_longer_duration():
    """A more-deferred liability should have longer duration."""
    curve = _flat_curve(6.5)
    spec_short = LiabilityProfileSpec(
        name="A", horizon_years=30.0, payment_freq=2,
        target_pv_inr=100_00_00_000, deferment_years=2.0, mortality_rate=0.04,
    )
    spec_long = LiabilityProfileSpec(
        name="B", horizon_years=30.0, payment_freq=2,
        target_pv_inr=100_00_00_000, deferment_years=10.0, mortality_rate=0.04,
    )
    t_s, a_s = build_liability_cashflows(spec_short, curve)
    t_l, a_l = build_liability_cashflows(spec_long, curve)
    m_s = compute_liability_metrics(t_s, a_s, curve)
    m_l = compute_liability_metrics(t_l, a_l, curve)
    assert m_l.macaulay_duration_years > m_s.macaulay_duration_years


# =====================================================================
# Sign convention / rate sensitivity
# =====================================================================

def test_liability_pv_falls_when_rates_rise():
    """Rising rates discount future cashflows more heavily, lowering PV.

    This is the same sign as bond pricing — the liability is a fixed-cashflow
    stream and behaves the same way.
    """
    spec = DEFAULT_LIABILITY_SPEC
    base_curve = _flat_curve(6.5)
    shocked_curve = _flat_curve(7.0)  # +50bps parallel

    times, amounts = build_liability_cashflows(spec, base_curve)
    base_metrics = compute_liability_metrics(times, amounts, base_curve)
    shocked_metrics = compute_liability_metrics(times, amounts, shocked_curve)

    assert shocked_metrics.pv_inr < base_metrics.pv_inr, (
        f"Liability PV should fall when rates rise: base PV={base_metrics.pv_inr}, "
        f"shocked PV={shocked_metrics.pv_inr}"
    )


def test_long_duration_liability_more_sensitive_than_short():
    """A deferred-annuity liability should be more sensitive than a current-payment one."""
    curve_base = _flat_curve(6.5)
    curve_shocked = _flat_curve(7.0)

    # Long-duration: deferred 10Y, slow mortality.
    spec_long = LiabilityProfileSpec(
        name="LONG", horizon_years=40.0, payment_freq=2,
        target_pv_inr=100_00_00_000, deferment_years=10.0, mortality_rate=0.03,
    )
    # Short-duration: no deferment, fast mortality.
    spec_short = LiabilityProfileSpec(
        name="SHORT", horizon_years=20.0, payment_freq=2,
        target_pv_inr=100_00_00_000, deferment_years=0.0, mortality_rate=0.10,
    )

    t_l, a_l = build_liability_cashflows(spec_long, curve_base)
    t_s, a_s = build_liability_cashflows(spec_short, curve_base)

    long_base = compute_liability_metrics(t_l, a_l, curve_base).pv_inr
    long_shocked = compute_liability_metrics(t_l, a_l, curve_shocked).pv_inr
    short_base = compute_liability_metrics(t_s, a_s, curve_base).pv_inr
    short_shocked = compute_liability_metrics(t_s, a_s, curve_shocked).pv_inr

    long_pct_change = (long_shocked - long_base) / long_base
    short_pct_change = (short_shocked - short_base) / short_base

    # Long should lose more (more negative) on rate rise.
    assert long_pct_change < short_pct_change, (
        f"Long-duration liability should be more rate-sensitive: "
        f"long {long_pct_change:.4f}, short {short_pct_change:.4f}"
    )


# =====================================================================
# Duration and ALM metrics
# =====================================================================

def test_default_liability_duration_in_target_range():
    """The default deferred-annuity spec should produce duration between 14 and 20 years."""
    curve = _flat_curve(6.5)
    times, amounts = build_liability_cashflows(DEFAULT_LIABILITY_SPEC, curve)
    metrics = compute_liability_metrics(times, amounts, curve)
    assert 14 < metrics.macaulay_duration_years < 20, (
        f"Default liability duration {metrics.macaulay_duration_years:.2f}Y outside expected range"
    )


def test_modified_duration_equals_macaulay_under_continuous_compounding():
    """Under continuous compounding, mod duration = Macaulay duration exactly."""
    curve = _flat_curve(6.5)
    times, amounts = build_liability_cashflows(DEFAULT_LIABILITY_SPEC, curve)
    metrics = compute_liability_metrics(times, amounts, curve)
    assert metrics.modified_duration_years == metrics.macaulay_duration_years


def test_duration_gap_is_negative_for_default_setup():
    """For our default setup (10Y-ish asset duration, 17Y-ish liability duration),
    the duration gap (D_A - D_L) should be negative — the classic ALM gap."""
    # Import here to avoid module-level circular import.
    from src.portfolio import define_default_portfolio
    portfolio = define_default_portfolio()
    curve = _flat_curve(6.5)
    times, amounts = build_liability_cashflows(DEFAULT_LIABILITY_SPEC, curve)
    gap = compute_duration_gap(portfolio, times, amounts, curve)
    assert gap.duration_gap < 0, (
        f"Expected negative duration gap (D_A < D_L), got "
        f"D_A={gap.asset_duration:.2f}, D_L={gap.liab_duration:.2f}, "
        f"gap={gap.duration_gap:.2f}"
    )


# =====================================================================
# Persistence
# =====================================================================

def test_save_and_load_roundtrip(tmp_path, monkeypatch):
    """Saving and loading must preserve cashflow times and amounts exactly."""
    test_db = tmp_path / "test.db"
    monkeypatch.setattr("src.db.DB_PATH", test_db)

    times = np.array([0.5, 1.0, 1.5, 2.0])
    amounts = np.array([1_00_00_000, 2_00_00_000, 3_00_00_000, 4_00_00_000])
    save_liability_cashflows("TEST_BOOK", times, amounts)

    loaded_times, loaded_amounts = load_liability_cashflows("TEST_BOOK")
    assert np.allclose(loaded_times, times)
    assert np.allclose(loaded_amounts, amounts)


def test_save_is_idempotent(tmp_path, monkeypatch):
    """Saving twice should not duplicate rows."""
    test_db = tmp_path / "test.db"
    monkeypatch.setattr("src.db.DB_PATH", test_db)

    times = np.array([0.5, 1.0])
    amounts = np.array([1_00_00_000, 2_00_00_000])
    save_liability_cashflows("TEST_BOOK", times, amounts)
    save_liability_cashflows("TEST_BOOK", times, amounts)

    loaded_times, loaded_amounts = load_liability_cashflows("TEST_BOOK")
    assert len(loaded_times) == 2


def test_load_nonexistent_raises():
    with pytest.raises(ValueError, match="No liability cashflows"):
        load_liability_cashflows("DOES_NOT_EXIST")
