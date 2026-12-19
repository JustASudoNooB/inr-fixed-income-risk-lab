"""Interactive Streamlit dashboard for the INR Fixed Income Risk Lab.

Run with:  streamlit run dashboard/app.py

Lets the user:
  - View the fitted curve and its diagnostics.
  - Adjust portfolio weights and see duration / PV01 / KRD update live.
  - Pick a stress scenario and see A/L/net P&L.
  - Overlay a hedge and see effectiveness.

This is a presentation layer over the same src/ modules used everywhere else;
no analytics live here that aren't already tested in src/.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Make src importable when run via `streamlit run dashboard/app.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.curve import NSSParams, nss_yield
from src.db import get_connection
from src.pricing import FixedCouponBond
from src.portfolio import Portfolio, Holding
from src.liabilities import (
    define_default_liabilities, load_liability_cashflows,
    compute_liability_metrics, DEFAULT_LIABILITY_SPEC,
)
from src.pca import load_daily_changes, run_pca, pca_factor_shock
from src.risk import (
    portfolio_pv01, portfolio_modified_duration, portfolio_krd_profile,
    cashflow_pv01, cashflow_modified_duration, net_krd_money, KEY_TENORS,
)
from src.stress import build_scenario_suite, run_stress_suite
from src.hedge import size_hedge_to_neutralize_pv01, run_hedged_stress, hedge_effectiveness
from src.ladder import size_krd_matched_ladder, run_ladder_stress, swap_krd_money
from src.convexity import residual_convexity_after_hedge
from src.limits import DEFAULT_LIMITS, run_limit_checks, summarise, checks_to_frame
from src.liquidity import run_collateral_suite


st.set_page_config(page_title="INR Fixed Income Risk Lab", layout="wide")


@st.cache_data
def load_curve() -> dict:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1").fetchone()
    return dict(row)


def make_curve(d: dict) -> NSSParams:
    obs = d["obs_date"]
    if isinstance(obs, str):
        obs = date.fromisoformat(obs)
    return NSSParams(
        beta0=d["beta0"], beta1=d["beta1"], beta2=d["beta2"], beta3=d["beta3"],
        lam1=d["lam1"], lam2=d["lam2"], obs_date=obs, rmse_bps=d["rmse_bps"],
        max_resid_bps=d["max_resid_bps"], n_tenors_used=d["n_tenors_used"],
        fit_status=d["fit_status"],
    )


@st.cache_data
def load_pca_shock() -> dict:
    changes = load_daily_changes()
    res = run_pca(changes, 3)
    return pca_factor_shock(res, 0, 1.0)


def build_portfolio(w5, w10, w15, w30, total=100_00_00_000) -> Portfolio:
    specs = [
        ("GSEC_5Y", 5.0, 6.20, w5),
        ("GSEC_10Y", 10.0, 6.45, w10),
        ("GSEC_15Y", 15.0, 6.55, w15),
        ("GSEC_30Y", 30.0, 6.65, w30),
    ]
    holdings = []
    tot_w = w5 + w10 + w15 + w30
    for iid, tenor, cpn, w in specs:
        if w <= 0:
            continue
        holdings.append(Holding(
            instrument_id=iid,
            bond=FixedCouponBond(coupon_pct=cpn, maturity_years=tenor),
            notional_inr=total * w / tot_w,
            weight_target_pct=100 * w / tot_w,
        ))
    return Portfolio(name="CUSTOM", holdings=holdings)


# ---- Header ----
st.title("INR Fixed Income Risk Lab")
st.caption("Curve construction · ALM duration gap · KRD attribution · stress testing · hedge overlay")

curve_dict = load_curve()
p = make_curve(curve_dict)

# ---- Sidebar: portfolio controls ----
st.sidebar.header("Portfolio weights (%)")
w5 = st.sidebar.slider("5Y", 0, 100, 25)
w10 = st.sidebar.slider("10Y", 0, 100, 35)
w15 = st.sidebar.slider("15Y", 0, 100, 20)
w30 = st.sidebar.slider("30Y", 0, 100, 20)
st.sidebar.caption(f"Total: {w5+w10+w15+w30}% (auto-normalised)")

st.sidebar.header("Hedge strategy")
hedge_mode = st.sidebar.radio(
    "Overlay",
    ["None", "Single OIS swap", "KRD-matched ladder"],
    index=2,
)
hedge_tenor = st.sidebar.selectbox(
    "Single-swap tenor", [5.0, 10.0, 15.0, 30.0], index=1,
    disabled=(hedge_mode != "Single OIS swap"),
)

# ---- Build world ----
portfolio = build_portfolio(w5, w10, w15, w30)
define_default_liabilities()
lt, la = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)

a_dur = portfolio_modified_duration(portfolio, p)
a_pv01 = portfolio_pv01(portfolio, p)
l_metrics = compute_liability_metrics(lt, la, p)
l_dur = l_metrics.modified_duration_years
l_pv01 = cashflow_pv01(lt, la, p)
net_pv01 = a_pv01 - l_pv01

# ---- Top metrics row ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Asset duration", f"{a_dur:.2f} yr")
c2.metric("Liability duration", f"{l_dur:.2f} yr")
c3.metric("Duration gap", f"{a_dur - l_dur:.2f} yr")
c4.metric("Net PV01", f"₹{net_pv01/1e5:.2f} L/bp")

# ---- Curve plot ----
st.subheader("Fitted INR sovereign curve")
fine = np.linspace(0.25, 30, 100)
curve_df = pd.DataFrame({"Tenor (yr)": fine, "Zero rate (%)": nss_yield(fine, p)}).set_index("Tenor (yr)")
st.line_chart(curve_df, height=240)
st.caption(f"NSS fit on {p.obs_date} · RMSE {p.rmse_bps:.2f} bps · status {p.fit_status}")

# ---- KRD profile ----
st.subheader("Net (A − L) money KRD by tenor")
net_krd = net_krd_money(portfolio, lt, la, p)
krd_df = pd.DataFrame({
    "Tenor": [f"{int(k)}Y" for k in KEY_TENORS],
    "Net ₹ Lakh/bp": [net_krd[k] / 1e5 for k in KEY_TENORS],
}).set_index("Tenor")
st.bar_chart(krd_df, height=260)
st.caption("Positive = book gains when that tenor's rate rises. Negative long-end = liability-dominated.")

# ---- Stress test ----
st.subheader("Stress test")
pca_shock = load_pca_shock()
suite = build_scenario_suite(pca_pc1_shock=pca_shock)

if hedge_mode == "Single OIS swap":
    hedge = size_hedge_to_neutralize_pv01(net_pv01, p, hedge_tenor=hedge_tenor)
    df = run_hedged_stress(portfolio, lt, la, p, suite, hedge)
    eff = hedge_effectiveness(df)
    show = df[["scenario_id", "net_pnl", "hedge_pnl", "net_pnl_hedged"]].copy()
    show.columns = ["Scenario", "Unhedged Net", "Hedge P&L", "Hedged Net"]
    for col in show.columns[1:]:
        show[col] = (show[col] / 1e7).round(3)
    st.dataframe(show, use_container_width=True, hide_index=True)
    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Variance reduction", f"{eff['variance_reduction']*100:.1f}%")
    cc2.metric("Net P&L std (hedged)", f"₹{eff['std_hedged']/1e7:.2f} Cr")
    cc3.metric("Worst residual",
               f"₹{eff['worst_residual_pnl']/1e7:.2f} Cr",
               eff["worst_residual_scenario"])
    st.caption(hedge.rationale)

elif hedge_mode == "KRD-matched ladder":
    ladder = size_krd_matched_ladder(portfolio, lt, la, p)
    df = run_ladder_stress(portfolio, lt, la, p, suite, ladder)
    eff = hedge_effectiveness(df)

    # Benchmark against the single swap so the improvement is visible.
    single = size_hedge_to_neutralize_pv01(net_pv01, p, hedge_tenor=10.0)
    single_df = run_hedged_stress(portfolio, lt, la, p, suite, single)
    single_eff = hedge_effectiveness(single_df)

    show = pd.DataFrame({
        "Scenario": df["scenario_id"],
        "Unhedged": (df["net_pnl"] / 1e7).round(3),
        "Single 10Y": (single_df["net_pnl_hedged"] / 1e7).round(3),
        "Ladder": (df["net_pnl_hedged"] / 1e7).round(3),
    })
    st.dataframe(show, use_container_width=True, hide_index=True)

    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("Variance reduction", f"{eff['variance_reduction']*100:.1f}%",
               f"{(eff['variance_reduction']-single_eff['variance_reduction'])*100:+.1f} pp vs single")
    cc2.metric("Net P&L std (hedged)", f"₹{eff['std_hedged']/1e7:.2f} Cr",
               f"{(eff['std_hedged']-single_eff['std_hedged'])/1e7:+.2f} Cr vs single")
    cc3.metric("Worst residual",
               f"₹{eff['worst_residual_pnl']/1e7:.2f} Cr",
               eff["worst_residual_scenario"])

    st.markdown("**Ladder composition**")
    comp = pd.DataFrame({
        "Tenor": [f"{t:g}Y" for t in ladder.hedge_tenors],
        "Direction": ["Receiver" if r else "Payer" for r in ladder.is_receiver],
        "Notional (₹ Cr)": [round(abs(n) / 1e7, 1) for n in ladder.notionals_inr],
        "Par rate (%)": [round(r, 3) for r in ladder.par_rates_pct],
    })
    st.dataframe(comp, use_container_width=True, hide_index=True)

else:
    df = run_stress_suite(portfolio, lt, la, p, suite)
    show = df[["scenario_id", "asset_pnl", "liab_pnl", "net_pnl"]].copy()
    show.columns = ["Scenario", "Asset P&L", "Liab P&L", "Net P&L"]
    for col in show.columns[1:]:
        show[col] = (show[col] / 1e7).round(3)
    st.dataframe(show, use_container_width=True, hide_index=True)

# ---- Limits and second-order risk ----
st.subheader("Risk limits")

if hedge_mode == "KRD-matched ladder":
    _swaps = size_krd_matched_ladder(portfolio, lt, la, p).swaps
elif hedge_mode == "Single OIS swap":
    _swaps = [size_hedge_to_neutralize_pv01(net_pv01, p, hedge_tenor=hedge_tenor).swap]
else:
    _swaps = []

_krd = net_krd_money(portfolio, lt, la, p)
for _sw in _swaps:
    for _k, _v in swap_krd_money(_sw, p).items():
        _krd[_k] += _v
_conv = residual_convexity_after_hedge(portfolio, lt, la, p, _swaps)
_eff = 0.0 if hedge_mode == "None" else eff["variance_reduction"]
_worst = min(df["net_pnl_hedged"] if "net_pnl_hedged" in df else df["net_pnl"]) / 1e7

_coll = run_collateral_suite(portfolio, lt, la, p, _swaps, suite, stressed_haircuts=True)
_checks = run_limit_checks(DEFAULT_LIMITS, {
    "COLLATERAL_COVERAGE": float(_coll["collateral_coverage"].min()),
    "LIQUIDITY_COVERAGE": float(_coll["liquidity_coverage"].min()),
    "DURATION_GAP": a_dur - l_dur,
    "NET_PV01": (net_pv01 if hedge_mode == "None" else 0.0) / 1e5,
    "KRD_BUCKET_MAX": max(abs(v) for v in _krd.values()) / 1e5,
    "HEDGE_EFFECTIVENESS": _eff,
    "WORST_STRESS_LOSS": _worst,
    "CONVEXITY_RESIDUAL": _conv.total_residual_pnl_100bp / 1e7,
})
_rag = summarise(_checks)

_c1, _c2, _c3 = st.columns(3)
_c1.metric("Overall status", _rag["overall"])
_c2.metric("Breaches", _rag["n_breach"])
_c3.metric("Warnings", _rag["n_warn"])

_frame = checks_to_frame(_checks)
_frame["Exposure"] = _frame["Exposure"].round(2)
_frame["Utilisation"] = (_frame["Utilisation"] * 100).round(0).astype(int).astype(str) + "%"
st.dataframe(_frame[["Limit ID", "Exposure", "Limit", "Unit", "Utilisation", "Status", "Owner"]],
             use_container_width=True, hide_index=True)

st.caption(f"Second-order risk left after the first-order hedge: "
           f"₹{_conv.total_residual_pnl_100bp/1e7:+.2f} Cr at a 100bp shock. "
           "The ladder matches PV01 and key-rate durations, not convexity.")

st.caption("All P&L in INR Cr. Full revaluation on the shocked curve. "
           "Synthetic data; deterministic liabilities — see README for limitations.")
