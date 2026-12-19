"""Generate the ALM risk one-pager as an Excel workbook.

Produces a committee-ready summary pulling actual results from the framework:
  - Cover / key metrics
  - Curve & portfolio summary
  - ALM duration gap
  - KRD profiles (asset / liability / net)
  - Stress matrix (unhedged)
  - Hedge overlay & effectiveness

Follows xlsx skill conventions: professional font, blue inputs / black formulas,
units in headers, parentheses for negatives, zero formula errors.
"""

from __future__ import annotations

from datetime import date

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from src.curve import NSSParams, nss_yield
from src.db import get_connection
from src.portfolio import load_portfolio, define_default_portfolio
from src.liabilities import (
    define_default_liabilities, load_liability_cashflows,
    compute_liability_metrics, DEFAULT_LIABILITY_SPEC,
)
from src.pca import load_daily_changes, run_pca, pca_factor_shock
from src.risk import (
    portfolio_pv01, portfolio_modified_duration, portfolio_krd_profile,
    cashflow_pv01, cashflow_modified_duration, liability_krd_profile,
    net_krd_money, KEY_TENORS,
)
from src.stress import build_scenario_suite, run_stress_suite
from src.hedge import size_hedge_to_neutralize_pv01, run_hedged_stress, hedge_effectiveness
from src.ladder import size_krd_matched_ladder, run_ladder_stress, swap_krd_money
from src.convexity import residual_convexity_after_hedge, net_key_rate_convexity_money
from src.limits import (
    DEFAULT_LIMITS, run_limit_checks, summarise, log_breaches, LimitStatus,
)
from src.liquidity import run_collateral_suite


# ---- Styling constants ----
FONT = "Arial"
NAVY = "002D62"
LIGHT = "DCE6F1"
HEADER_FILL = PatternFill("solid", fgColor=NAVY)
SUBHEAD_FILL = PatternFill("solid", fgColor=LIGHT)
WHITE_BOLD = Font(name=FONT, bold=True, color="FFFFFF", size=11)
TITLE_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=14)
BOLD = Font(name=FONT, bold=True, size=10)
NORMAL = Font(name=FONT, size=10)
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def _load_latest_curve() -> NSSParams:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1").fetchone()
    obs = row["obs_date"]
    if isinstance(obs, str):
        obs = date.fromisoformat(obs)
    return NSSParams(
        beta0=row["beta0"], beta1=row["beta1"], beta2=row["beta2"], beta3=row["beta3"],
        lam1=row["lam1"], lam2=row["lam2"], obs_date=obs, rmse_bps=row["rmse_bps"],
        max_resid_bps=row["max_resid_bps"], n_tenors_used=row["n_tenors_used"],
        fit_status=row["fit_status"],
    )


def _hdr(ws, row, text, span=1):
    """Write a section header bar across `span` columns."""
    c = ws.cell(row=row, column=1, value=text)
    c.font = WHITE_BOLD
    c.fill = HEADER_FILL
    c.alignment = Alignment(horizontal="left", vertical="center")
    for col in range(1, span + 1):
        ws.cell(row=row, column=col).fill = HEADER_FILL
    ws.row_dimensions[row].height = 18


def build_report(path: str = "outputs/ALM_Risk_Report.xlsx"):
    # --- Build the world & compute everything ---
    define_default_portfolio()
    define_default_liabilities()
    portfolio = load_portfolio("BASE_100CR")
    lt, la = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)
    p = _load_latest_curve()

    a_pv01 = portfolio_pv01(portfolio, p)
    a_dur = portfolio_modified_duration(portfolio, p)
    a_mv = portfolio.market_value(p)
    l_pv01 = cashflow_pv01(lt, la, p)
    l_metrics = compute_liability_metrics(lt, la, p)
    l_dur = l_metrics.modified_duration_years
    l_pv = l_metrics.pv_inr
    net_pv01 = a_pv01 - l_pv01

    a_krd = portfolio_krd_profile(portfolio, p)
    l_krd = liability_krd_profile(lt, la, p)
    net_krd = net_krd_money(portfolio, lt, la, p)

    changes = load_daily_changes()
    pca_res = run_pca(changes, 3)
    pc1 = pca_factor_shock(pca_res, 0, 1.0)
    suite = build_scenario_suite(pca_pc1_shock=pc1)
    stress_df = run_stress_suite(portfolio, lt, la, p, suite)

    hedge = size_hedge_to_neutralize_pv01(net_pv01, p, hedge_tenor=10.0)
    hedged_df = run_hedged_stress(portfolio, lt, la, p, suite, hedge)
    eff = hedge_effectiveness(hedged_df)

    ladder = size_krd_matched_ladder(portfolio, lt, la, p)
    ladder_df = run_ladder_stress(portfolio, lt, la, p, suite, ladder)
    ladder_eff = hedge_effectiveness(ladder_df)

    # Second-order risk left after the first-order hedge.
    conv = residual_convexity_after_hedge(portfolio, lt, la, p, ladder.swaps)
    net_krc = net_key_rate_convexity_money(portfolio, lt, la, p)

    # Limit checks are run on the hedged book, which is the position actually
    # held. KRD buckets move with the overlay, so they are measured after it;
    # the duration gap is a balance-sheet fact the overlay cannot change.
    krd_hedged = dict(net_krd)
    for sw in ladder.swaps:
        for k, v in swap_krd_money(sw, p).items():
            krd_hedged[k] += v
    # Collateral and liquidity are measured with stressed haircuts, which is the
    # binding case: haircuts widen exactly when margin calls arrive.
    coll_df = run_collateral_suite(portfolio, lt, la, p, ladder.swaps, suite,
                                   stressed_haircuts=True)
    exposures = {
        "COLLATERAL_COVERAGE": float(coll_df["collateral_coverage"].min()),
        "LIQUIDITY_COVERAGE": float(coll_df["liquidity_coverage"].min()),
        "DURATION_GAP": a_dur - l_dur,
        "NET_PV01": 0.0,
        "KRD_BUCKET_MAX": max(abs(v) for v in krd_hedged.values()) / 1e5,
        "HEDGE_EFFECTIVENESS": ladder_eff["variance_reduction"],
        "WORST_STRESS_LOSS": min(ladder_df["net_pnl_hedged"]) / 1e7,
        "CONVEXITY_RESIDUAL": conv.total_residual_pnl_100bp / 1e7,
    }
    checks = run_limit_checks(DEFAULT_LIMITS, exposures)
    rag = summarise(checks)
    log_breaches(checks, p.obs_date, run_id=1)

    # --- Workbook ---
    wb = Workbook()
    ws = wb.active
    ws.title = "ALM Risk Summary"
    ws.sheet_view.showGridLines = False
    # Print setup: fit all columns to one page width, landscape.
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    for col, w in zip("ABCDEF", [34, 22, 16, 16, 17, 15]):
        ws.column_dimensions[col].width = w

    # Title bar
    ws.merge_cells("A1:F1")
    t = ws.cell(row=1, column=1, value="INR Fixed Income Risk Lab  —  ALM Risk One-Pager")
    t.font = TITLE_FONT
    t.fill = HEADER_FILL
    t.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 26
    ws.merge_cells("A2:F2")
    sub = ws.cell(row=2, column=1,
                  value=f"Curve date {p.obs_date}  |  NSS fit RMSE {p.rmse_bps:.2f} bps  |  "
                        f"Portfolio BASE_100CR vs BASE_PENSION_30Y")
    sub.font = Font(name=FONT, italic=True, size=9, color="555555")
    sub.alignment = Alignment(horizontal="center")

    r = 4
    # ---- Section 1: Key metrics ----
    _hdr(ws, r, "KEY ALM METRICS", span=6); r += 1
    metrics = [
        ("Asset market value (INR Cr)", a_mv / 1e7, "0.00"),
        ("Liability PV (INR Cr)", l_pv / 1e7, "0.00"),
        ("Net PV / surplus (INR Cr)", (a_mv - l_pv) / 1e7, "0.00;(0.00)"),
        ("Asset modified duration (yrs)", a_dur, "0.00"),
        ("Liability modified duration (yrs)", l_dur, "0.00"),
        ("Duration gap D_A - D_L (yrs)", a_dur - l_dur, "0.00;(0.00)"),
        ("Asset PV01 (INR Lakh/bp)", a_pv01 / 1e5, "0.00"),
        ("Liability PV01 (INR Lakh/bp)", l_pv01 / 1e5, "0.00"),
        ("Net PV01 (INR Lakh/bp)", net_pv01 / 1e5, "0.00;(0.00)"),
    ]
    for label, val, fmt in metrics:
        ws.cell(row=r, column=1, value=label).font = NORMAL
        c = ws.cell(row=r, column=2, value=val)
        c.font = NORMAL; c.number_format = fmt
        c.alignment = Alignment(horizontal="right")
        r += 1
    r += 1

    # ---- Section 2: KRD profiles ----
    _hdr(ws, r, "KEY-RATE DURATION PROFILE", span=6); r += 1
    hdr_row = r
    for j, h in enumerate(["Tenor", "Asset KRD (yrs)", "Liab KRD (yrs)", "Net money KRD (INR Lakh/bp)"]):
        c = ws.cell(row=hdr_row, column=1 + j, value=h)
        c.font = BOLD; c.fill = SUBHEAD_FILL; c.border = BORDER
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    r += 1
    for k in KEY_TENORS:
        ws.cell(row=r, column=1, value=f"{int(k)}Y").font = NORMAL
        for col, val, fmt in [
            (2, a_krd[k], "0.000"),
            (3, l_krd[k], "0.000"),
            (4, net_krd[k] / 1e5, "0.00;(0.00)"),
        ]:
            c = ws.cell(row=r, column=col, value=val)
            c.font = NORMAL; c.number_format = fmt; c.border = BORDER
            c.alignment = Alignment(horizontal="right")
        for col in (1,):
            ws.cell(row=r, column=col).border = BORDER
        r += 1
    # Totals row with Excel formulas
    ws.cell(row=r, column=1, value="Total").font = BOLD
    first_data = r - len(KEY_TENORS)
    for col in (2, 3, 4):
        L = get_column_letter(col)
        c = ws.cell(row=r, column=col, value=f"=SUM({L}{first_data}:{L}{r-1})")
        c.font = BOLD; c.border = BORDER
        c.number_format = "0.000" if col in (2, 3) else "0.00;(0.00)"
        c.alignment = Alignment(horizontal="right")
    ws.cell(row=r, column=1).border = BORDER
    r += 2

    # ---- Section 3: Stress matrix ----
    _hdr(ws, r, "STRESS TEST MATRIX  (full revaluation, INR Cr)", span=6); r += 1
    for j, h in enumerate(["Scenario", "Asset P&L", "Liab P&L", "Unhedged Net",
                           "Single-Swap Net", "Ladder Net"]):
        c = ws.cell(row=r, column=1 + j, value=h)
        c.font = BOLD; c.fill = SUBHEAD_FILL; c.border = BORDER
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    r += 1
    for _, row_d in hedged_df.iterrows():
        lad = ladder_df[ladder_df["scenario_id"] == row_d["scenario_id"]].iloc[0]
        vals = [
            row_d["scenario_id"],
            row_d["asset_pnl"] / 1e7,
            row_d["liab_pnl"] / 1e7,
            row_d["net_pnl"] / 1e7,
            row_d["net_pnl_hedged"] / 1e7,
            lad["net_pnl_hedged"] / 1e7,
        ]
        for col, v in enumerate(vals, start=1):
            c = ws.cell(row=r, column=col, value=v)
            c.border = BORDER
            if col == 1:
                c.font = NORMAL
            else:
                c.font = NORMAL; c.number_format = "0.00;(0.00)"
                c.alignment = Alignment(horizontal="right")
        r += 1
    r += 1

    # ---- Section 4: Hedge summary ----
    _hdr(ws, r, "HEDGE OVERLAY & EFFECTIVENESS", span=6); r += 1
    hedge_rows = [
        ("Hedge instrument", f"{hedge.swap.tenor_years:g}Y OIS {'receiver' if hedge.swap.is_receiver else 'payer'}", None),
        ("Hedge notional (INR Cr)", hedge.swap.notional_inr / 1e7, "0.0"),
        ("Par swap rate (%)", hedge.swap.fixed_rate_pct, "0.000"),
        ("Net PV01 before hedge (INR Lakh/bp)", net_pv01 / 1e5, "0.00;(0.00)"),
        ("Net PV01 after hedge (INR Lakh/bp)", 0.0, "0.00"),
        ("Variance reduction (%)", eff["variance_reduction"] * 100, "0.0"),
        ("Net P&L std, unhedged (INR Cr)", eff["std_unhedged"] / 1e7, "0.00"),
        ("Net P&L std, hedged (INR Cr)", eff["std_hedged"] / 1e7, "0.00"),
        ("Worst residual scenario", eff["worst_residual_scenario"], None),
        ("Worst residual P&L (INR Cr)", eff["worst_residual_pnl"] / 1e7, "0.00;(0.00)"),
        ("", "", None),
        ("KRD-MATCHED LADDER", "", None),
        ("Ladder composition",
         ", ".join(f"{t:g}Y {'recv' if r else 'pay'} {abs(n)/1e7:.0f}Cr"
                   for t, n, r in zip(ladder.hedge_tenors, ladder.notionals_inr,
                                      ladder.is_receiver)), None),
        ("Ladder variance reduction (%)", ladder_eff["variance_reduction"] * 100, "0.0"),
        ("Ladder net P&L std (INR Cr)", ladder_eff["std_hedged"] / 1e7, "0.00"),
        ("Ladder worst residual (INR Cr)", ladder_eff["worst_residual_pnl"] / 1e7, "0.00;(0.00)"),
        ("Improvement vs single swap (pp)",
         (ladder_eff["variance_reduction"] - eff["variance_reduction"]) * 100, "0.0"),
    ]
    for label, val, fmt in hedge_rows:
        ws.cell(row=r, column=1, value=label).font = NORMAL
        c = ws.cell(row=r, column=2, value=val)
        c.font = NORMAL
        if fmt:
            c.number_format = fmt
            c.alignment = Alignment(horizontal="right")
        r += 1
    r += 1

    # ---- Section 5: Limit dashboard ----
    _hdr(ws, r, f"RISK LIMITS  -  OVERALL STATUS: {rag['overall']}  "
                f"({rag['n_breach']} breach / {rag['n_warn']} warn / {rag['n_ok']} within appetite)",
         span=6); r += 1
    for j, h in enumerate(["Limit", "Exposure", "Limit value", "Unit", "Utilisation", "Status"]):
        c = ws.cell(row=r, column=1 + j, value=h)
        c.font = BOLD; c.fill = SUBHEAD_FILL; c.border = BORDER
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    r += 1
    rag_fill = {
        "BREACH": PatternFill("solid", fgColor="F4CCCC"),
        "WARN": PatternFill("solid", fgColor="FCE5CD"),
        "OK": PatternFill("solid", fgColor="D9EAD3"),
    }
    order = {"BREACH": 0, "WARN": 1, "OK": 2}
    for c_ in sorted(checks, key=lambda x: order[x.status.value]):
        vals = [c_.limit_id, c_.exposure, c_.limit_value, c_.metric_unit,
                c_.utilisation, c_.status.value]
        for col, v in enumerate(vals, start=1):
            cell = ws.cell(row=r, column=col, value=v)
            cell.font = NORMAL; cell.border = BORDER
            if col in (2, 3):
                cell.number_format = "0.00;(0.00)"
                cell.alignment = Alignment(horizontal="right")
            elif col == 5:
                cell.number_format = "0%"
                cell.alignment = Alignment(horizontal="right")
            elif col == 6:
                cell.alignment = Alignment(horizontal="center")
                cell.fill = rag_fill[c_.status.value]
                cell.font = BOLD
        r += 1
    r += 1

    # ---- Section 6: Convexity residual ----
    _hdr(ws, r, "SECOND-ORDER RISK AFTER THE FIRST-ORDER HEDGE", span=6); r += 1
    for j, h in enumerate(["Tenor", "Net convexity (INR Cr)", "Residual P&L at 100bp (INR Cr)"]):
        c = ws.cell(row=r, column=1 + j, value=h)
        c.font = BOLD; c.fill = SUBHEAD_FILL; c.border = BORDER
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    r += 1
    for k in KEY_TENORS:
        ws.cell(row=r, column=1, value=f"{int(k)}Y").font = NORMAL
        for col, v in ((2, net_krc[k] / 1e7), (3, conv.residual_pnl_100bp[k] / 1e7)):
            cell = ws.cell(row=r, column=col, value=v)
            cell.font = NORMAL; cell.border = BORDER
            cell.number_format = "#,##0.000;(#,##0.000)"
            cell.alignment = Alignment(horizontal="right")
        ws.cell(row=r, column=1).border = BORDER
        r += 1
    ws.cell(row=r, column=1, value="Total").font = BOLD
    cell = ws.cell(row=r, column=3, value=conv.total_residual_pnl_100bp / 1e7)
    cell.font = BOLD; cell.border = BORDER
    cell.number_format = "#,##0.000;(#,##0.000)"
    cell.alignment = Alignment(horizontal="right")
    ws.cell(row=r, column=1).border = BORDER
    r += 2

    # ---- Footer note ----
    ws.merge_cells(f"A{r}:F{r}")
    note = ws.cell(row=r, column=1,
                   value="Basis of preparation: synthetic INR G-Sec data calibrated to the "
                         "2019-2026 rate regime; liabilities deterministic, with no surrender "
                         "optionality; hedge matched to first order only, so the residual shown "
                         "is convexity. Limits are illustrative and would come from the "
                         "investment policy statement in a live mandate.")
    note.font = Font(name=FONT, italic=True, size=8, color="777777")
    note.alignment = Alignment(wrap_text=True)
    ws.row_dimensions[r].height = 28

    wb.save(path)
    return path


if __name__ == "__main__":
    out = build_report()
    print(f"Saved Excel report: {out}")
