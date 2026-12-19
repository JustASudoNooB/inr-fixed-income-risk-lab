"""Tests for the presentation layer.

These check that the report generators produce a complete artefact and that the
figures on the page match the engine, so the reports can never quietly drift
from the analytics they describe. They do not re-test the analytics themselves,
which the other eleven test modules cover.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="module")
def results():
    from run_all import compute_everything, load_world
    portfolio, lt, la, curve = load_world()
    return compute_everything(portfolio, lt, la, curve)


@pytest.fixture(scope="module")
def page(results, tmp_path_factory):
    from src.html_report import build_html_report
    out = tmp_path_factory.mktemp("report") / "report.html"
    build_html_report(results, path=str(out))
    return out.read_text(encoding="utf-8")


# =====================================================================
# Structure
# =====================================================================

def test_page_is_self_contained(page):
    """No external stylesheet, script or image: the file must open offline."""
    assert "<!doctype html>" in page.lower()
    assert "<link" not in page.lower()
    assert 'src="http' not in page
    assert not re.search(r'<script[^>]+src=', page)


def test_both_theme_scopes_are_declared(page):
    """A theme toggle must beat the OS setting in both directions."""
    assert "prefers-color-scheme: dark" in page
    assert ':root[data-theme="dark"]' in page
    assert ':root:not([data-theme="light"])' in page


def test_every_chart_has_a_table_view(page):
    """The palette's contrast warning is relieved by a table fallback, so each
    figure that carries a toggle must have the panel it points at."""
    targets = re.findall(r'data-target="([^"]+)"', page)
    assert targets, "no table toggles found"
    for t in targets:
        assert f'id="{t}"' in page


def test_charts_are_labelled_for_screen_readers(page):
    for svg in re.findall(r"<svg[^>]*>", page):
        assert 'role="img"' in svg and "aria-labelledby" in svg


def test_status_is_not_carried_by_colour_alone(page):
    """Every limit status ships with an icon and a word beside the colour."""
    for word in ("Within appetite", "Warning", "Breach"):
        assert word in page


# =====================================================================
# The figures match the engine
# =====================================================================

def test_headline_numbers_match_the_results(page, results):
    gap = results["asset_dur"] - results["liab_dur"]
    assert f"{gap:+.1f}" in page
    assert f'{results["ladder_eff"]["variance_reduction"]*100:.1f}' in page
    assert f'{results["ladder_eff"]["std_hedged"]/1e7:.2f}' in page


def test_every_scenario_appears(page, results):
    from src.html_report import SCENARIO_LABELS
    for sid in results["ladder_df"]["scenario_id"]:
        assert SCENARIO_LABELS.get(sid, sid) in page


def test_limit_status_counts_match(page, results):
    rag = results["rag"]
    assert rag["overall"] in page
    assert f'{rag["n_breach"]} breach' in page


def test_ladder_legs_appear_with_their_notionals(page, results):
    ladder = results["ladder"]
    for tenor, notional in zip(ladder.hedge_tenors, ladder.notionals_inr):
        assert f"{int(tenor)}Y" in page
        assert f"{abs(notional)/1e7:,.1f}" in page


def test_limitations_are_stated_on_the_page(page):
    """The caveats belong on the artefact, not only in the README."""
    for phrase in ("Synthetic", "surrender optionality", "unlevered"):
        assert phrase in page


# =====================================================================
# Excel pack
# =====================================================================

def test_excel_pack_builds_with_the_expected_sections(tmp_path):
    from openpyxl import load_workbook
    from src.report import build_report

    out = tmp_path / "pack.xlsx"
    build_report(str(out))
    ws = load_workbook(out).active
    text = " ".join(
        str(c.value) for row in ws.iter_rows() for c in row if c.value is not None
    )
    for section in ("KEY ALM METRICS", "KEY-RATE DURATION", "STRESS TEST MATRIX",
                    "HEDGE OVERLAY", "RISK LIMITS", "SECOND-ORDER RISK"):
        assert section in text
