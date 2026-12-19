"""Tests for risk limits and breach detection.

The behaviour worth protecting here is the MIN-limit warning band. An earlier
version reused the MAX ratio and reported a 98%-effective hedge as WARN against
an 80% floor, which is nonsense. test_min_limit_comfortably_above_floor_is_ok
pins the corrected behaviour.
"""

from __future__ import annotations

from datetime import date

import pytest

from src.limits import (
    DEFAULT_LIMITS,
    Direction,
    LimitStatus,
    RiskLimit,
    check_limit,
    checks_to_frame,
    load_breach_log,
    log_breaches,
    run_limit_checks,
    summarise,
)


MAXL = RiskLimit(
    limit_id="TEST_MAX", description="ceiling", metric_unit="units",
    limit_value=10.0, direction=Direction.MAX,
)
MINL = RiskLimit(
    limit_id="TEST_MIN", description="floor", metric_unit="fraction",
    limit_value=0.80, direction=Direction.MIN,
)


# =====================================================================
# MAX limits
# =====================================================================

def test_max_limit_within_appetite_is_ok():
    assert check_limit(MAXL, 5.0).status is LimitStatus.OK


def test_max_limit_warns_before_it_binds():
    """8.5 of a 10 ceiling is 85% used, past the 80% warning level."""
    c = check_limit(MAXL, 8.5)
    assert c.status is LimitStatus.WARN
    assert c.excess == 0.0


def test_max_limit_breaches_and_reports_excess():
    c = check_limit(MAXL, 12.0)
    assert c.status is LimitStatus.BREACH
    assert c.excess == pytest.approx(2.0)


def test_max_limit_uses_absolute_value():
    """A duration gap of -9.3 years is as big a gap as +9.3."""
    assert check_limit(MAXL, -12.0).status is LimitStatus.BREACH
    assert check_limit(MAXL, 12.0).utilisation == check_limit(MAXL, -12.0).utilisation


# =====================================================================
# MIN limits — the direction that had the bug
# =====================================================================

def test_min_limit_below_floor_breaches():
    c = check_limit(MINL, 0.40)
    assert c.status is LimitStatus.BREACH
    assert c.excess == pytest.approx(0.40)


def test_min_limit_comfortably_above_floor_is_ok():
    """A 98% effective hedge against an 80% floor is OK, not WARN.

    The earlier implementation reported WARN here, because it reused the MAX
    ratio (floor/measured = 0.82, past the 0.80 warning level). A hedge that
    removes 98% of variance is not close to breaching an 80% floor.
    """
    assert check_limit(MINL, 0.98).status is LimitStatus.OK


def test_min_limit_warns_when_headroom_is_thin():
    """0.85 against a 0.80 floor is inside the 10% headroom band."""
    assert check_limit(MINL, 0.85).status is LimitStatus.WARN


def test_min_limit_at_zero_is_a_breach_not_a_crash():
    c = check_limit(MINL, 0.0)
    assert c.status is LimitStatus.BREACH


# =====================================================================
# Aggregation
# =====================================================================

def test_summary_is_red_if_anything_breached():
    checks = [check_limit(MAXL, 12.0), check_limit(MAXL, 1.0)]
    assert summarise(checks)["overall"] == "RED"


def test_summary_is_amber_on_warning_only():
    checks = [check_limit(MAXL, 8.5), check_limit(MAXL, 1.0)]
    assert summarise(checks)["overall"] == "AMBER"


def test_summary_is_green_when_all_clear():
    assert summarise([check_limit(MAXL, 1.0)])["overall"] == "GREEN"


def test_unmeasured_limit_is_skipped_not_passed():
    """A limit with no exposure must not silently report as OK."""
    checks = run_limit_checks(DEFAULT_LIMITS, {"NET_PV01": 1.0})
    assert len(checks) == 1
    assert checks[0].limit_id == "NET_PV01"


def test_frame_has_no_duplicate_columns():
    """The limit id and the limit value were both once called 'Limit'."""
    df = checks_to_frame([check_limit(MAXL, 12.0), check_limit(MINL, 0.9)])
    assert len(df.columns) == len(set(df.columns))
    assert "Limit ID" in df.columns and "Limit" in df.columns


def test_frame_sorts_breaches_to_the_top():
    df = checks_to_frame([check_limit(MAXL, 1.0), check_limit(MAXL, 12.0)])
    assert df.iloc[0]["Status"] == "BREACH"


# =====================================================================
# Breach log
# =====================================================================

def test_log_records_breaches_and_warnings_only(tmp_path, monkeypatch):
    monkeypatch.setattr("src.db.DB_PATH", tmp_path / "t.db")
    a = RiskLimit("A", "ceiling a", "units", 10.0, Direction.MAX)
    b = RiskLimit("B", "ceiling b", "units", 10.0, Direction.MAX)
    c = RiskLimit("C", "ceiling c", "units", 10.0, Direction.MAX)
    checks = [check_limit(a, 12.0), check_limit(b, 8.5), check_limit(c, 1.0)]
    assert log_breaches(checks, date(2026, 5, 15)) == 2
    logged = load_breach_log()
    assert set(logged["status"]) == {"BREACH", "WARN"}


def test_log_rejects_duplicate_limit_ids(tmp_path, monkeypatch):
    """Two limits sharing an id is a config error, and should say so clearly."""
    monkeypatch.setattr("src.db.DB_PATH", tmp_path / "t.db")
    checks = [check_limit(MAXL, 12.0), check_limit(MAXL, 13.0)]
    with pytest.raises(ValueError, match="Duplicate limit_id"):
        log_breaches(checks, date(2026, 5, 15))


def test_log_is_idempotent_for_a_rerun(tmp_path, monkeypatch):
    """Re-running the same day must not double-count the exception."""
    monkeypatch.setattr("src.db.DB_PATH", tmp_path / "t.db")
    checks = [check_limit(MAXL, 12.0)]
    log_breaches(checks, date(2026, 5, 15))
    log_breaches(checks, date(2026, 5, 15))
    assert len(load_breach_log()) == 1


def test_every_default_limit_has_an_owner():
    """A limit nobody owns never gets actioned."""
    assert all(l.owner for l in DEFAULT_LIMITS)
