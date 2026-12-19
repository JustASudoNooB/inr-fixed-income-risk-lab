"""Self-contained HTML risk report.

The Excel pack is what a risk committee marks up. This is what you send someone
a link to: one file, no dependencies, opens in any browser, renders on GitHub
Pages, prints cleanly.

Like the Excel pack and the dashboard, it computes nothing. It receives the
results dict assembled by run_all.compute_everything and formats it, so every
figure on the page traces back to a tested function in src/.

Charts are inline SVG rather than embedded images: they stay crisp at any zoom,
inherit the page's light/dark theme, and carry hover tooltips without a plotting
library.

Palette follows a validated categorical set (blue / orange / aqua, which clears
the all-pairs colour-blindness and normal-vision gates in both modes) with a
separate reserved status palette for limit RAG. Series colour carries identity
only; every bar is also directly labelled and every chart has a table view, so
nothing depends on colour alone.
"""

from __future__ import annotations

import html
import json
from datetime import date
from pathlib import Path

CR = 1e7
LAKH = 1e5

# Human-readable scenario names. The stress engine's ids are stable keys; these
# are what a reader should see.
SCENARIO_LABELS = {
    "PARALLEL_UP_100": "Parallel +100bp",
    "PARALLEL_DN_100": "Parallel −100bp",
    "STEEPENER": "Steepener",
    "FLATTENER": "Flattener",
    "BUTTERFLY": "Butterfly",
    "LONG_END_100": "Long end",
    "TAPER_TANTRUM_2013": "Taper 2013",
    "GFC_2008": "GFC 2008",
    "PCA_PC1_1SIGMA": "PCA 1σ",
}

LIMIT_LABELS = {
    "DURATION_GAP": "Duration gap",
    "NET_PV01": "Surplus PV01",
    "KRD_BUCKET_MAX": "Largest tenor bucket",
    "HEDGE_EFFECTIVENESS": "Hedge effectiveness",
    "WORST_STRESS_LOSS": "Worst stress loss",
    "COLLATERAL_COVERAGE": "Collateral coverage",
    "LIQUIDITY_COVERAGE": "Liquidity coverage",
    "CONVEXITY_RESIDUAL": "Convexity residual",
}

STATUS_ICON = {"OK": "●", "WARN": "▲", "BREACH": "■"}


def _esc(s) -> str:
    return html.escape(str(s))


# =====================================================================
# SVG primitives
# =====================================================================

def _bar_path(x: float, y: float, w: float, h: float, r: float, up: bool) -> str:
    """A bar with its far end rounded and its baseline end square.

    `up` means the bar grows upward from the baseline, so the top corners are
    the rounded ones. Rounding only the data end keeps the baseline visually
    flat across a row of bars.
    """
    r = max(0.0, min(r, w / 2, h))
    if h <= 0.1:
        return ""
    if up:
        return (f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
                f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
                f"V{y + h:.1f} Z")
    return (f"M{x:.1f},{y:.1f} V{y + h - r:.1f} Q{x:.1f},{y + h:.1f} {x + r:.1f},{y + h:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w:.1f},{y + h - r:.1f} "
            f"V{y:.1f} Z")


def _nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Round axis ticks spanning lo..hi, always including zero."""
    import math
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    span = hi - lo
    if span <= 0:
        return [0.0]
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        if raw <= mag * mult:
            stepsize = mag * mult
            break
    else:
        stepsize = mag * 10
    start = math.floor(lo / stepsize) * stepsize
    ticks, v = [], start
    while v <= hi + stepsize * 0.5:
        ticks.append(round(v, 10))
        v += stepsize
    return ticks


def _grouped_bar_svg(
    categories: list[str],
    series: list[dict],
    unit: str,
    chart_id: str,
    width: int = 1040,
    height: int = 340,
    value_fmt: str = "{:+.2f}",
) -> str:
    """Vertical grouped bars with a zero baseline, hover targets and direct labels.

    series: [{"name": str, "values": [float], "var": "--series-1"}]
    """
    pad_l, pad_r, pad_t, pad_b = 62, 12, 24, 54
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    flat = [v for s in series for v in s["values"]]
    ticks = _nice_ticks(min(flat), max(flat))
    lo, hi = min(ticks), max(ticks)
    span = (hi - lo) or 1.0

    def y_of(v: float) -> float:
        return pad_t + (hi - v) / span * plot_h

    zero_y = y_of(0.0)
    n_cat, n_ser = len(categories), len(series)
    group_w = plot_w / n_cat
    inner_gap, group_pad = 2.0, 10.0
    bar_w = (group_w - group_pad - inner_gap * (n_ser - 1)) / n_ser

    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
           f'aria-labelledby="{chart_id}-t" preserveAspectRatio="xMidYMid meet">',
           f'<title id="{chart_id}-t">Grouped bar chart, values in {_esc(unit)}</title>']

    # Gridlines and value axis
    for t in ticks:
        y = y_of(t)
        cls = "axis-zero" if abs(t) < 1e-9 else "gridline"
        out.append(f'<line class="{cls}" x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end">'
                   f'{t:,.0f}</text>')

    # Bars
    for ci, cat in enumerate(categories):
        gx = pad_l + ci * group_w + group_pad / 2
        for si, s in enumerate(series):
            v = s["values"][ci]
            x = gx + si * (bar_w + inner_gap)
            top = y_of(max(v, 0.0))
            h = abs(y_of(v) - zero_y)
            label = value_fmt.format(v)
            tip = f'{_esc(s["name"])} · {_esc(cat)} · {label} {_esc(unit)}'
            out.append(f'<g class="bar" tabindex="0" data-tip="{tip}">')
            if h > 0.1:
                out.append(f'<path d="{_bar_path(x, top, bar_w, h, 4, v >= 0)}" '
                           f'fill="var({s["var"]})"/>')
            else:
                out.append(f'<rect x="{x:.1f}" y="{zero_y - 1:.1f}" width="{bar_w:.1f}" '
                           f'height="2" fill="var({s["var"]})"/>')
            # Generous hover target, independent of how thin the bar is.
            out.append(f'<rect class="hit" x="{x - 1:.1f}" y="{pad_t}" '
                       f'width="{bar_w + 2:.1f}" height="{plot_h}"/>')
            out.append("</g>")

    # Direct labels on the largest magnitude per group: enough to read the chart
    # without colour, without a number on every bar.
    for ci in range(n_cat):
        vals = [s["values"][ci] for s in series]
        si = max(range(n_ser), key=lambda i: abs(vals[i]))
        v = vals[si]
        if abs(v) < (hi - lo) * 0.04:
            continue
        gx = pad_l + ci * group_w + group_pad / 2
        x = gx + si * (bar_w + inner_gap) + bar_w / 2
        y = y_of(v) + (-7 if v >= 0 else 15)
        out.append(f'<text class="val" x="{x:.1f}" y="{y:.1f}" text-anchor="middle">'
                   f'{value_fmt.format(v)}</text>')

    # Category axis
    for ci, cat in enumerate(categories):
        x = pad_l + ci * group_w + group_w / 2
        out.append(f'<text class="cat" x="{x:.1f}" y="{height - pad_b + 22}" '
                   f'text-anchor="middle">{_esc(cat)}</text>')

    out.append("</svg>")
    return "".join(out)


def _limits_svg(checks, width: int = 1040) -> str:
    """Horizontal utilisation bars against the limit, one row per limit."""
    rows = sorted(checks, key=lambda c: (0 if c.utilisation == float("inf") else -c.utilisation))
    row_h, pad_l, pad_r, pad_t = 38, 210, 86, 26
    height = pad_t + row_h * len(rows) + 16
    plot_w = width - pad_l - pad_r
    cap = 1.6  # bars clip here; the printed figure carries the true value

    status_var = {"OK": "--status-good", "WARN": "--status-warning", "BREACH": "--status-critical"}

    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
           f'aria-labelledby="lim-t" preserveAspectRatio="xMidYMid meet">',
           '<title id="lim-t">Limit utilisation against appetite</title>']

    for frac, label in ((0.8, "warning"), (1.0, "limit")):
        x = pad_l + plot_w * frac / cap
        out.append(f'<line class="{"axis-zero" if frac == 1.0 else "gridline"}" '
                   f'x1="{x:.1f}" y1="{pad_t - 8}" x2="{x:.1f}" y2="{height - 10}"/>')
        out.append(f'<text class="tick" x="{x:.1f}" y="{pad_t - 14}" text-anchor="middle">'
                   f'{_esc(label)}</text>')

    for i, c in enumerate(rows):
        y = pad_t + i * row_h
        infinite = c.utilisation == float("inf")
        shown = cap if infinite else min(c.utilisation, cap)
        w = max(plot_w * shown / cap, 3)
        name = LIMIT_LABELS.get(c.limit_id, c.limit_id.replace("_", " ").title())
        util_txt = "no call" if infinite else f"{c.utilisation:.0%}"
        tip = (f'{_esc(name)} · exposure {c.exposure:,.2f} {_esc(c.metric_unit)} '
               f'· limit {c.limit_value:,.2f} · {_esc(c.status.value)} · owner {_esc(c.owner)}')
        out.append(f'<g class="bar" tabindex="0" data-tip="{tip}">')
        out.append(f'<text class="rowlab" x="{pad_l - 14}" y="{y + 18:.1f}" text-anchor="end">'
                   f'{_esc(name)}</text>')
        out.append(f'<path d="{_bar_path(pad_l, y + 6, w, 20, 4, True)}" '
                   f'fill="var({status_var[c.status.value]})" '
                   f'transform="rotate(0)"/>')
        out.append(f'<text class="val" x="{pad_l + w + 10:.1f}" y="{y + 21:.1f}">'
                   f'{_esc(STATUS_ICON[c.status.value])} {_esc(util_txt)}</text>')
        out.append(f'<rect class="hit" x="{pad_l}" y="{y:.1f}" width="{plot_w}" height="{row_h}"/>')
        out.append("</g>")

    out.append("</svg>")
    return "".join(out)


# =====================================================================
# HTML blocks
# =====================================================================

def _tile(label: str, value: str, sub: str) -> str:
    return (f'<div class="tile"><div class="tile-l">{_esc(label)}</div>'
            f'<div class="tile-v">{value}</div>'
            f'<div class="tile-s">{_esc(sub)}</div></div>')


def _table(headers: list[str], rows: list[list[str]], align: str = "") -> str:
    """`align` is one character per column: 'r' right-aligns with tabular figures,
    anything else stays left. Explicit per column, because a blanket rule
    right-aligns text columns like Direction and looks wrong."""
    align = (align or "l" * len(headers)).ljust(len(headers), "l")
    cls = [' class="r"' if a == "r" else "" for a in align]
    th = "".join(f"<th{cls[i]}>{_esc(h)}</th>" for i, h in enumerate(headers))
    body = "".join(
        "<tr>" + "".join(f"<td{cls[i]}>{c}</td>" for i, c in enumerate(r)) + "</tr>"
        for r in rows
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _figure(title: str, note: str, svg: str, legend: list[tuple[str, str]],
            table_html: str, fid: str) -> str:
    """A chart with its legend, a caption and a toggleable table view.

    The table is the accessibility fallback the palette's contrast warning
    requires, and it is also how anyone checks a number they want to quote.
    """
    keys = "".join(
        f'<span class="key"><span class="swatch" style="background:var({var})"></span>'
        f'{_esc(name)}</span>' for name, var in legend
    )
    return f"""
<figure class="fig" id="{fid}">
  <figcaption>
    <h3>{_esc(title)}</h3>
    <p class="note">{_esc(note)}</p>
  </figcaption>
  <div class="legend-row">
    <div class="legend">{keys}</div>
    <button class="toggle" data-target="{fid}-tbl" aria-expanded="false">Table view</button>
  </div>
  <div class="plot">{svg}</div>
  <div class="tablewrap" id="{fid}-tbl" hidden>{table_html}</div>
</figure>"""


# =====================================================================
# Report
# =====================================================================

def build_html_report(r: dict, path: str = "outputs/alm_risk_report.html") -> str:
    """Render the full report from the results dict and write it to `path`."""
    curve = r["curve"]
    ladder, single = r["ladder"], r["single"]
    l_eff, s_eff = r["ladder_eff"], r["single_eff"]
    rag = r["rag"]
    conv = r["convexity"]
    key_tenors = r["key_tenors"]

    scen_ids = list(r["ladder_df"]["scenario_id"])
    scen_labels = [SCENARIO_LABELS.get(s, s.replace("_", " ").title()) for s in scen_ids]
    unhedged = [v / CR for v in r["ladder_df"]["net_pnl"]]
    hedged_single = [v / CR for v in r["single_df"]["net_pnl_hedged"]]
    hedged_ladder = [v / CR for v in r["ladder_df"]["net_pnl_hedged"]]

    worst_i = min(range(len(unhedged)), key=lambda i: unhedged[i])

    # ---- Stress figure ----
    stress_svg = _grouped_bar_svg(
        scen_labels,
        [{"name": "Unhedged", "values": unhedged, "var": "--series-1"},
         {"name": "Single 10Y swap", "values": hedged_single, "var": "--series-2"},
         {"name": "KRD-matched ladder", "values": hedged_ladder, "var": "--series-3"}],
        unit="INR Cr", chart_id="stress", height=400,
    )
    stress_tbl = _table(
        ["Scenario", "Unhedged", "Single 10Y swap", "KRD ladder"],
        [[_esc(scen_labels[i]), f"{unhedged[i]:+.2f}", f"{hedged_single[i]:+.2f}",
          f"{hedged_ladder[i]:+.2f}"] for i in range(len(scen_ids))],
        align="lrrr",
    )

    # ---- KRD figure ----
    krd_before = [r["krd"][t] / LAKH for t in key_tenors]
    krd_after = [r["krd_hedged"][t] / LAKH for t in key_tenors]
    tenor_labels = [f"{int(t)}Y" for t in key_tenors]
    krd_svg = _grouped_bar_svg(
        tenor_labels,
        [{"name": "Before hedge", "values": krd_before, "var": "--series-1"},
         {"name": "After ladder", "values": krd_after, "var": "--series-3"}],
        unit="INR lakh/bp", chart_id="krd", height=300,
    )
    krd_tbl = _table(
        ["Tenor", "Before hedge", "After ladder", "Convexity, book"],
        [[tenor_labels[i], f"{krd_before[i]:+.2f}", f"{krd_after[i]:+.2f}",
          f"{r['net_krc'][key_tenors[i]]/CR:+,.0f}"] for i in range(len(key_tenors))],
        align="lrrr",
    )

    # ---- Limits ----
    limits_svg = _limits_svg(r["checks"])
    order = {"BREACH": 0, "WARN": 1, "OK": 2}
    limits_tbl = _table(
        ["Limit", "Exposure", "Appetite", "Unit", "Utilisation", "Status", "Owner"],
        [[_esc(LIMIT_LABELS.get(c.limit_id, c.limit_id)), f"{c.exposure:,.2f}",
          f"{c.limit_value:,.2f}", _esc(c.metric_unit),
          "no call" if c.utilisation == float("inf") else f"{c.utilisation:.0%}",
          f'<span class="pill {c.status.value.lower()}">{STATUS_ICON[c.status.value]} '
          f'{c.status.value}</span>', _esc(c.owner)]
         for c in sorted(r["checks"], key=lambda c: order[c.status.value])],
        align="lrrlrll",
    )

    # ---- Ladder ----
    ladder_tbl = _table(
        ["Tenor", "Direction", "Notional (INR Cr)", "Par rate"],
        [[f"{int(t)}Y", "Receive fixed" if recv else "Pay fixed",
          f"{abs(n)/CR:,.1f}", f"{par:.3f}%"]
         for t, n, recv, par in zip(ladder.hedge_tenors, ladder.notionals_inr,
                                    ladder.is_receiver, ladder.par_rates_pct)],
        align="llrr",
    )

    coll = r["collateral"]
    tight = coll.loc[coll["collateral_coverage"].idxmin()]

    gap = r["asset_dur"] - r["liab_dur"]
    tiles = "".join([
        _tile("Duration gap", f'{gap:+.1f}<span class="u">yr</span>',
              f"assets {r['asset_dur']:.1f}yr vs liabilities {r['liab_dur']:.1f}yr"),
        _tile("Surplus PV01", f'{r["net_pv01"]/LAKH:+.1f}<span class="u">L/bp</span>',
              "before hedging, per basis point"),
        _tile("Surplus volatility", f'{l_eff["std_hedged"]/CR:.2f}<span class="u">Cr</span>',
              f"from {s_eff['std_unhedged']/CR:.2f} Cr unhedged"),
        _tile("Variance removed", f'{l_eff["variance_reduction"]*100:.1f}<span class="u">%</span>',
              f"single 10Y swap manages {s_eff['variance_reduction']*100:.0f}%"),
    ])

    rag_class = {"GREEN": "ok", "AMBER": "warn", "RED": "breach"}[rag["overall"]]

    generated = date.today().isoformat()
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ALM Risk Report</title>
<style>
:root {{
  color-scheme: light;
  --surface-1:#fcfcfb; --page:#f9f9f7;
  --text-primary:#0b0b0b; --text-secondary:#52514e; --muted:#898781;
  --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,0.10);
  --series-1:#2a78d6; --series-2:#eb6834; --series-3:#1baf7a;
  --status-good:#0ca30c; --status-warning:#fab219; --status-critical:#d03b3b;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    color-scheme: dark;
    --surface-1:#1a1a19; --page:#0d0d0d;
    --text-primary:#ffffff; --text-secondary:#c3c2b7; --muted:#898781;
    --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,0.10);
    --series-1:#3987e5; --series-2:#d95926; --series-3:#199e70;
  }}
}}
:root[data-theme="dark"] {{
  color-scheme: dark;
  --surface-1:#1a1a19; --page:#0d0d0d;
  --text-primary:#ffffff; --text-secondary:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,0.10);
  --series-1:#3987e5; --series-2:#d95926; --series-3:#199e70;
}}

* {{ box-sizing:border-box; }}
body {{
  margin:0; padding:40px 16px 72px;
  background:var(--page); color:var(--text-primary);
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
  font-size:15px; line-height:1.55;
}}
.wrap {{ max-width:1104px; margin:0 auto; }}

header.masthead {{ display:flex; justify-content:space-between; align-items:flex-start;
  gap:28px; flex-wrap:wrap; margin-bottom:28px; }}
header.masthead > div:first-child {{ flex:1 1 460px; min-width:0; }}
header.masthead .statusbox {{ flex:0 0 auto; }}
h1 {{ font-size:29px; line-height:1.2; margin:0 0 6px; letter-spacing:-0.01em; }}
.sub {{ color:var(--text-secondary); font-size:14.5px; margin:0; }}
.statusbox {{ background:var(--surface-1); border:1px solid var(--border);
  border-radius:12px; padding:14px 18px; min-width:230px; }}
.statusbox .lab {{ font-size:12.5px; color:var(--muted); text-transform:none; }}
.statusbox .rag {{ font-size:22px; font-weight:650; margin:2px 0 2px; }}
.statusbox .cnt {{ font-size:13px; color:var(--text-secondary); }}
.rag.ok {{ color:var(--status-good); }}
.rag.warn {{ color:var(--status-warning); }}
.rag.breach {{ color:var(--status-critical); }}

.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(214px,1fr));
  gap:14px; margin-bottom:34px; }}
.tile {{ background:var(--surface-1); border:1px solid var(--border);
  border-radius:12px; padding:16px 18px; }}
.tile-l {{ font-size:13px; color:var(--text-secondary); margin-bottom:4px; }}
.tile-v {{ font-size:33px; font-weight:650; letter-spacing:-0.02em; line-height:1.1; }}
.tile-v .u {{ font-size:15px; font-weight:450; color:var(--text-secondary); margin-left:4px; }}
.tile-s {{ font-size:12.5px; color:var(--muted); margin-top:4px; }}

section {{ margin-bottom:40px; }}
h2 {{ font-size:19px; margin:0 0 4px; letter-spacing:-0.01em; }}
.lede {{ color:var(--text-secondary); margin:0 0 18px; max-width:76ch; }}

.fig {{ margin:0 0 10px; background:var(--surface-1); border:1px solid var(--border);
  border-radius:12px; padding:18px 18px 10px; }}
.fig figcaption h3 {{ font-size:15.5px; margin:0 0 2px; }}
.fig .note {{ font-size:13px; color:var(--text-secondary); margin:0 0 12px; max-width:80ch; }}
.legend-row {{ display:flex; justify-content:space-between; align-items:center;
  gap:16px; flex-wrap:wrap; margin-bottom:6px; }}
.legend {{ display:flex; gap:16px; flex-wrap:wrap; font-size:13px;
  color:var(--text-secondary); }}
.key {{ display:inline-flex; align-items:center; gap:7px; }}
.swatch {{ width:11px; height:11px; border-radius:3px; display:inline-block; }}
.ico {{ font-size:11px; line-height:1; }}
.toggle {{ font:inherit; font-size:12.5px; color:var(--text-secondary);
  background:transparent; border:1px solid var(--border); border-radius:7px;
  padding:4px 11px; cursor:pointer; }}
.toggle:hover {{ color:var(--text-primary); }}
.toggle[aria-expanded="true"] {{ color:var(--text-primary); border-color:var(--axis); }}

.plot {{ position:relative; }}
svg.chart {{ width:100%; height:auto; display:block; overflow:visible; }}
.gridline {{ stroke:var(--grid); stroke-width:1; }}
.axis-zero {{ stroke:var(--axis); stroke-width:1.5; }}
text {{ font-family:system-ui,-apple-system,"Segoe UI",sans-serif; }}
.tick {{ font-size:11.5px; fill:var(--muted); font-variant-numeric:tabular-nums; }}
.cat {{ font-size:12.5px; fill:var(--text-secondary); }}
.rowlab {{ font-size:13px; fill:var(--text-primary); }}
.val {{ font-size:12px; fill:var(--text-primary); font-weight:600;
  font-variant-numeric:tabular-nums; }}
.hit {{ fill:transparent; }}
.bar {{ cursor:default; outline:none; }}
.bar:hover path, .bar:focus-visible path {{ filter:brightness(1.08); }}
.bar:focus-visible {{ outline:2px solid var(--text-primary); outline-offset:2px; }}

.tip {{ position:fixed; z-index:30; pointer-events:none; opacity:0;
  transition:opacity .09s ease; background:var(--text-primary); color:var(--surface-1);
  font-size:12.5px; padding:6px 10px; border-radius:7px; max-width:320px;
  font-variant-numeric:tabular-nums; }}
.tip.on {{ opacity:1; }}

.tablewrap {{ overflow-x:auto; margin-top:6px; }}
table {{ border-collapse:collapse; width:100%; font-size:13.5px; }}
th, td {{ text-align:left; padding:7px 12px 7px 0; border-bottom:1px solid var(--border); }}
th {{ color:var(--muted); font-weight:550; font-size:12.5px; }}
th.r, td.r {{ text-align:right; font-variant-numeric:tabular-nums; padding-right:18px; }}
.pill {{ font-size:12px; font-weight:600; white-space:nowrap; }}
.pill.ok {{ color:var(--status-good); }}
.pill.warn {{ color:var(--status-warning); }}
.pill.breach {{ color:var(--status-critical); }}

.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:16px; }}
.card {{ background:var(--surface-1); border:1px solid var(--border);
  border-radius:12px; padding:18px; }}
.card h3 {{ font-size:15.5px; margin:0 0 8px; }}
.card p {{ font-size:13.5px; color:var(--text-secondary); margin:0 0 10px; max-width:62ch; }}

footer {{ border-top:1px solid var(--border); padding-top:16px; margin-top:8px;
  font-size:12.5px; color:var(--muted); max-width:92ch; }}
footer p {{ margin:0 0 6px; }}

@media print {{
  body {{ padding:0; background:#fff; }}
  .toggle {{ display:none; }}
  .fig, .tile, .card, .statusbox {{ break-inside:avoid; }}
}}
@media (max-width:640px) {{
  body {{ padding:24px 12px 48px; }}
  h1 {{ font-size:24px; }}
  .tile-v {{ font-size:28px; }}
}}
</style>
</head>
<body>
<div class="wrap">

<header class="masthead">
  <div>
    <h1>Insurance ALM risk report</h1>
    <p class="sub">INR sovereign book against a 30-year deferred annuity &middot;
      position as at {_esc(curve.obs_date)} &middot; curves fitted daily to
      {r["fit_quality"]["mean_rmse"]:.1f} bps mean error over
      {r["fit_quality"]["n_days"]:,} days</p>
  </div>
  <div class="statusbox">
    <div class="lab">Limit status, hedged book</div>
    <div class="rag {rag_class}">{_esc(rag["overall"])}</div>
    <div class="cnt">{rag["n_breach"]} breach &middot; {rag["n_warn"]} warning
      &middot; {rag["n_ok"]} within appetite</div>
  </div>
</header>

<div class="tiles">{tiles}</div>

<section>
  <h2>Stress testing</h2>
  <p class="lede">Every scenario is fully revalued rather than approximated from
    duration, so convexity shows up where it exists. The worst case is
    {_esc(scen_labels[worst_i])}: {unhedged[worst_i]:+.2f} Cr unhedged against
    {hedged_ladder[worst_i]:+.2f} Cr with the ladder on.</p>
  {_figure(
      "Surplus P&L by scenario",
      "A single 10Y swap cancels the book's rate sensitivity exactly and still "
      "leaves curve-shape risk: under the butterfly it moves the loss the wrong way. "
      "The four-swap ladder is matched bucket by bucket.",
      stress_svg,
      [("Unhedged", "--series-1"), ("Single 10Y swap", "--series-2"),
       ("KRD-matched ladder", "--series-3")],
      stress_tbl, "fig-stress")}
</section>

<section>
  <h2>Where the risk sits on the curve</h2>
  <p class="lede">Surplus PV01 split into six tenor buckets. The exposure
    concentrates at 15 and 30 years, which is why a hedge placed at 10 years
    cannot reach it.</p>
  {_figure(
      "Surplus PV01 by tenor, before and after hedging",
      "Notionals are solved by constrained least squares: minimise residual "
      "key-rate duration across all six buckets subject to matching parallel PV01 "
      "exactly.",
      krd_svg,
      [("Before hedge", "--series-1"), ("After ladder", "--series-3")],
      krd_tbl, "fig-krd")}
</section>

<section>
  <h2>Risk limits</h2>
  <p class="lede">Eight limits, each with a named owner, measured on the hedged
    book. Breaches and warnings are written to a durable exception log rather
    than printed to a screen.</p>
  <figure class="fig" id="fig-lim">
    <figcaption>
      <h3>Utilisation against appetite</h3>
      <p class="note">Bars clip at 160%; the figure beside each bar is the true
        utilisation. Status is carried by an icon and a label as well as colour.</p>
    </figcaption>
    <div class="legend-row">
      <div class="legend">
        <span class="key"><span class="ico" style="color:var(--status-good)">{STATUS_ICON['OK']}</span> Within appetite</span>
        <span class="key"><span class="ico" style="color:var(--status-warning)">{STATUS_ICON['WARN']}</span> Warning</span>
        <span class="key"><span class="ico" style="color:var(--status-critical)">{STATUS_ICON['BREACH']}</span> Breach</span>
      </div>
      <button class="toggle" data-target="fig-lim-tbl" aria-expanded="false">Table view</button>
    </div>
    <div class="plot">{limits_svg}</div>
    <div class="tablewrap" id="fig-lim-tbl" hidden>{limits_tbl}</div>
  </figure>
</section>

<section>
  <h2>The hedge, and what it leaves behind</h2>
  <div class="cards">
    <div class="card">
      <h3>Ladder composition</h3>
      <p>Four OIS swaps. The short legs pay fixed and the long legs receive,
        which is what cancelling a liability-heavy long end requires.</p>
      {ladder_tbl}
    </div>
    <div class="card">
      <h3>Residual risk</h3>
      <p>The ladder is matched to first order, on PV01 and key-rate durations.
        What survives is curvature, and it can be priced in advance rather than
        discovered in a stress run.</p>
      {_table(["Measure", "Value"], [
          ["Convexity residual at 100bp",
           f"INR {conv.total_residual_pnl_100bp/CR:+,.3f} Cr"],
          ["Worst stress outcome, hedged",
           f"INR {min(hedged_ladder):+,.2f} Cr"],
          ["Tightest collateral coverage",
           f"{tight['collateral_coverage']:,.1f}x on {_esc(SCENARIO_LABELS.get(tight['scenario_id'], tight['scenario_id']))}"],
          ["Margin call at that point",
           f"INR {tight['margin_required']/CR:,.2f} Cr"],
      ], align="lr")}
    </div>
  </div>
</section>

<footer>
  <p><strong>Basis of preparation.</strong> Synthetic INR G-Sec data calibrated to
    the 2019&ndash;2026 rate regime; the ingest layer accepts RBI files without a code
    change. Liabilities are deterministic, with no surrender optionality, so every
    figure here assumes policyholders sit still. Historical scenarios use
    magnitudes representative of each episode rather than exact quotes. Limits are
    illustrative and would come from an investment policy statement in a live
    mandate. Collateral coverage is comfortable largely because the book is
    unlevered.</p>
  <p>Generated {_esc(generated)} from the project's tested modules. This page
    computes nothing of its own.</p>
</footer>

</div>

<div class="tip" id="tip" role="status" aria-live="polite"></div>
<script>
(function () {{
  var tip = document.getElementById('tip');
  function show(e, text) {{
    tip.textContent = text;
    tip.classList.add('on');
    var r = tip.getBoundingClientRect();
    var x = Math.min(Math.max(8, e.clientX + 14), window.innerWidth - r.width - 8);
    var y = Math.max(8, e.clientY - r.height - 12);
    tip.style.left = x + 'px';
    tip.style.top = y + 'px';
  }}
  function hide() {{ tip.classList.remove('on'); }}
  document.querySelectorAll('.bar').forEach(function (g) {{
    var text = g.getAttribute('data-tip');
    g.addEventListener('mousemove', function (e) {{ show(e, text); }});
    g.addEventListener('mouseleave', hide);
    g.addEventListener('focus', function () {{
      var b = g.getBoundingClientRect();
      show({{clientX: b.left + b.width / 2, clientY: b.top}}, text);
    }});
    g.addEventListener('blur', hide);
  }});
  document.querySelectorAll('.toggle').forEach(function (btn) {{
    btn.addEventListener('click', function () {{
      var el = document.getElementById(btn.getAttribute('data-target'));
      var open = !el.hasAttribute('hidden');
      if (open) {{ el.setAttribute('hidden', ''); }} else {{ el.removeAttribute('hidden'); }}
      btn.setAttribute('aria-expanded', String(!open));
    }});
  }});
}})();
</script>
</body>
</html>"""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return str(out)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from run_all import compute_everything, load_world

    portfolio, lt, la, curve = load_world()
    print(build_html_report(compute_everything(portfolio, lt, la, curve)))
