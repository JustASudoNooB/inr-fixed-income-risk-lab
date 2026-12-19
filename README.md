# INR Fixed Income Risk Lab

[![tests](https://github.com/JustASudoNooB/inr-fixed-income-risk-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/JustASudoNooB/inr-fixed-income-risk-lab/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![tests: 182](https://img.shields.io/badge/tests-182%20passing-brightgreen.svg)](tests/)

**Curve construction → ALM duration gap → key-rate duration attribution → stress testing → hedge optimisation**

A Python framework for interest-rate risk and asset-liability management on Indian government
securities. It fits the INR sovereign curve daily, prices a bond portfolio against a
long-duration liability book, decomposes the risk by curve tenor, stress-tests it under full
revaluation, and solves for the swap ladder that hedges it best.

> **Origin:** while studying passive flows around NSE index rebalances, I noticed LIC and EPFO
> are among the largest participants. That raised a question about the *other* side of their
> balance sheet — how does an institution with 20–30 year liabilities manage rate risk? This
> framework is the answer I built for myself.

---

## Headline result

**The worst case for an insurance balance sheet is not a rate spike. It is a rate collapse.**

Replaying the 2008 crisis, when the RBI cut from 9% to 4.75% and the 10Y G-Sec fell around 300bp,
costs this book **₹27.1 crore of surplus**. A four-swap ladder matched to the tenor buckets takes
that to **+₹0.6 crore**.

![Stress across nine scenarios](outputs/figures/stress_three_way.png)

The second finding is about hedges that look fine until you test them properly. A single 10Y swap,
sized to cancel the book's rate sensitivity exactly, removes 78% of surplus variance across nine
scenarios. On the butterfly it makes the loss **twice as large**, −₹4.7 Cr becoming −₹9.6 Cr,
because a swap at one point on the curve cannot see a shock that happens somewhere else.

| Metric, nine scenarios | Unhedged | Single 10Y swap | **KRD-matched ladder** |
|---|---|---|---|
| Variance reduction | — | 77.9% | **99.2%** |
| Surplus volatility | ₹10.70 Cr | ₹5.03 Cr | **₹0.94 Cr** |
| GFC 2008 | −₹27.09 Cr | +₹4.73 Cr | **+₹0.58 Cr** |
| Butterfly | −₹4.67 Cr | −₹9.61 Cr | **+₹0.04 Cr** |
| Risk limits breached | 3 of 8 | 3 of 8 | **0 of 8** |

Two things came out of building it rather than planning it.

**The ladder was silently mis-measured.** Book key-rate durations used a triangular bump spanning
adjacent key tenors; the swap's used a spike interpolated over the scenario grid. A 15Y bump ran
10Y-15Y-30Y for one and 10Y-15Y-20Y for the other, so the two never truly cancelled. The ladder
reported itself rate-neutral while carrying roughly ₹2.4 Cr of live first-order exposure. It showed
up as an *antisymmetric* residual, −2.27 Cr up against +2.60 Cr down, where convexity would have
been symmetric.

**What survives a first-order hedge can be predicted.** After the fix, the residual under a parallel
shock is −0.053 Cr up and −0.052 Cr down. An independent convexity calculation predicts −0.053 Cr.
Two unrelated routes, three decimal places.

![First and second order](outputs/figures/first_vs_second_order.png)

---

## The balance sheet being modelled

| | Assets | Liabilities |
|---|---|---|
| **What** | ₹100 Cr G-Sec portfolio (5Y/10Y/15Y/30Y) | 30Y deferred annuity, 5Y deferment |
| **Modified duration** | 8.37 years | 17.68 years |
| **PV01** | ₹8.39 Lakh/bp | ₹17.68 Lakh/bp |

**Duration gap: −9.32 years.** Net equity loses **₹9.29 Cr per 100bps rate fall** — the classic
ALM exposure of a pension or annuity book.

---

## What the framework does

| Layer | Method | Validation |
|---|---|---|
| **Curve** | Nelson-Siegel-Svensson via bounded least-squares, 11 tenors, ~1,790 days | Mean RMSE **2.2 bps**, 99.9% OK fits |
| **Pricing** | Continuous-compounding cashflow discounting | Par-bond parity, YTM round-trip |
| **Liabilities** | Deferred-annuity profile, PV-calibrated | Duration in target range, monotone in deferment |
| **KRD** | Triangular zero-curve bumps, 6 buckets | **Sum-to-duration exact** (<2% tolerance, achieves 0.00%) |
| **PCA** | Daily yield *changes* (not levels) | Level/slope/curvature shapes, orthonormal loadings |
| **Stress** | 6 scenarios, **full revaluation** | Convexity asymmetry: +8.16 vs −10.61 on ±100bps |
| **Hedge** | OIS par-rate solver, PV01-neutral sizing | Receiver-swap direction, PV01 → 0 |
| **Ladder** | Constrained LSQ over 6 target tenors | Parallel PV01 matched to 1e-4 % |
| **Convexity** | Key-rate convexity by second difference on the same triangular bumps | Residual predicts observed stress P&L to 3 dp |
| **Limits** | Eight limits with owners, three-state RAG, durable exception log | MIN and MAX warning bands tested separately |
| **Collateral** | Maturity-based haircuts, widening under stress; margin from hedge MTM | Coverage falls as haircuts widen |
| **Liquidity** | LCR-style 30-day coverage: liquid assets against margin plus liability outflows | Deferred book has no near-term policyholder outflow |

---

## Selected results

**The duration gap over time** — liabilities swing more than assets because duration is higher.
Unhedged net equity ranged from +₹9.68 Cr (Jan 2023) to −₹6.49 Cr (May 2021).

![ALM gap](outputs/figures/phase5_liabilities_alm.png)

**Where the risk lives** — net KRD is positive at the short end (assets dominate) and strongly
negative at 15Y/30Y (liabilities dominate). This chart predicted the single-swap hedge would
fail before the hedge was ever built.

![KRD profiles](outputs/figures/phase6_krd_profiles.png)

**Stress P&L under full revaluation** — the ±100bps asymmetry (+8.16 / −10.61 against a linear
estimate of ±9.29) is convexity, visible only because scenarios are fully revalued rather than
duration-approximated.

![Stress matrix](outputs/figures/phase8_stress.png)

---

## Risk limits and escalation

Measuring risk is half of a risk function. The other half is agreed limits, checked exposures and
escalation. Eight limits are defined with an owner each, evaluated on the hedged book, and every
breach or warning is appended to a durable exception log in SQLite rather than printed to a screen.

![Risk limits](outputs/figures/risk_limits.png)

The unhedged book breaches three of eight. The single 10Y swap also breaches three, and makes the
bucket-concentration limit *worse* — from 6.27 to 7.90 lakh/bp — by piling exposure onto 10Y. The
ladder clears every limit except the duration gap, which is a balance-sheet fact that a swap
overlay cannot change.

### Collateral and liquidity

Hedging converts market risk into a funding obligation: swaps are margined, so the scenario the
hedge was bought for is also the scenario that generates the margin call. Collateral is measured
with maturity-based haircuts that widen under stress, and the assets pledged are repriced under the
same shock that triggers the call.

The tightest point is a +100bp parallel move: an ₹8.2 crore margin call against ₹83.9 crore of
post-haircut collateral, **10.2 times cover** even with haircuts doubled. That is comfortable, and
the reason is worth stating plainly — the book is unlevered. A geared version of the same balance
sheet would not look like this.

Near-term liquidity risk here comes entirely from the hedge, not the policyholders: a five-year
deferred annuity pays nothing in the next thirty days.

---

## Quick start

```bash
git clone https://github.com/JustASudoNooB/inr-fixed-income-risk-lab.git
cd inr-fixed-income-risk-lab
pip install -r requirements.txt

# Everything: builds the database, runs the analytics, writes both reports,
# prints a one-page summary. About 40 seconds from a clean clone.
python run_all.py --rebuild-db

# Afterwards the fitted curves are cached, so this takes about a second.
python run_all.py

pytest                                # 182 tests
streamlit run dashboard/app.py        # interactive version
```

`run_all.py` is the front door. Each stage is also runnable on its own if you
want to read one piece in isolation:

```bash
python -m src.curve        # NSS calibration and fit diagnostics
python -m src.liabilities  # liability profile and the duration gap
python -m src.risk         # PV01, duration, key-rate duration ladder
python -m src.pca          # level, slope and curvature factors
python -m src.stress       # nine scenarios, full revaluation
python -m src.hedge        # single-swap hedge and effectiveness
python -m src.ladder       # KRD-matched ladder, against the single swap
python -m src.convexity    # key-rate convexity and the post-hedge residual
python -m src.limits       # limit checks, RAG status, breach log
python -m src.liquidity    # collateral adequacy and 30-day coverage
```

### Output

| File | What it is |
|---|---|
| `outputs/alm_risk_report.html` | Self-contained risk report: charts, limits, caveats. Opens offline, prints, works in light and dark. |
| `outputs/ALM_Risk_Report.xlsx` | The same position as a formula-audited Excel pack for marking up. |
| `dashboard/app.py` | Streamlit version with adjustable portfolio weights and hedge choice. |
| `notebooks/00_walkthrough.ipynb` | The reasoning, executed end to end. |

---

## Architecture

```
inr-fixed-income-risk-lab/
├── src/
│   ├── db.py            # SQLite schema — single source of truth
│   ├── ingest.py        # CSV → yields_daily, with validation & stale flagging
│   ├── curve.py         # NSS calibration + zero-rate evaluation
│   ├── pricing.py       # bond cashflows, pricing, YTM solver
│   ├── portfolio.py     # data-driven portfolio object
│   ├── liabilities.py   # deferred-annuity profile + duration gap
│   ├── risk.py          # PV01, duration, convexity, KRDs (asset/liab/net)
│   ├── pca.py           # PCA on daily yield changes
│   ├── stress.py        # scenario engine, full revaluation
│   ├── hedge.py         # OIS pricing, single-swap hedge, effectiveness
│   ├── ladder.py        # KRD-matched ladder (constrained least squares)
│   ├── convexity.py     # key-rate convexity and post-hedge residual
│   ├── limits.py        # risk limits, breach detection, exception log
│   ├── liquidity.py     # collateral adequacy, haircut erosion, LCR-style coverage
│   ├── html_report.py   # self-contained HTML risk report
│   └── report.py        # Excel ERM pack
├── run_all.py           # one command: pipeline, reports, summary
├── dashboard/app.py     # Streamlit dashboard
├── notebooks/           # executed end-to-end walkthrough
├── tests/               # 182 property-based tests
├── scripts/             # synthetic data generator
└── outputs/figures/     # generated charts
```

**Three design principles**

1. **Scenarios and portfolios are data, not code.** They live in SQLite, so "what if?" questions
   are answered by changing rows rather than editing functions.
2. **Tests check financial properties, not line coverage.** Par-bond parity, KRD sum-to-duration,
   convexity asymmetry, hedge variance reduction, parallel-PV01 constraint.
3. **The dashboard and report contain no analytics.** They only call tested `src/` functions, so
   there is exactly one source of truth for every number in the project.

---

## Methodology notes

- **KRD bumps are applied to the zero curve, not to NSS parameters.** Refitting NSS to bumped
  observed yields smooths a single-tenor perturbation across all six parameters, and the
  resulting KRDs fail the sum-to-duration check by 10–20%. Direct triangular bumps are the
  textbook definition and sum exactly.
- **PCA runs on daily changes, not levels.** Levels are non-stationary; their variance is
  dominated by the secular trend rather than by how the curve actually moves day to day.
- **Stress uses full revaluation.** A duration approximation would report a symmetric ±₹9.29 Cr
  for ±100bps and miss the ₹2.4 Cr convexity asymmetry entirely.
- **The hedge is a receiver swap, not a payer.** The book is net short duration (D_L > D_A) and
  loses when rates fall, so the hedge must gain when rates fall.

---

## Limitations

These are real and worth stating up front.

- **Data is synthetic**, calibrated to the path of INR rates 2019–2026 (pre-COVID levels, 2020
  easing, 2022 hiking cycle, normalisation). The ingest layer is format-agnostic: dropping real
  RBI DBIE CSVs into `data/raw/` and re-running requires no code change.
- **Liabilities are deterministic.** No surrender or lapse optionality. Real annuities have
  policyholder behaviour that shortens effective duration exactly when rates rise — which would
  weaken hedge effectiveness in the regime where it matters most. A hazard-rate model with
  rate-dependent surrender intensity is the clearest next step.
- **First-order hedging only.** The ladder matches PV01 and key-rate durations but not convexity.
  The residual is measured rather than ignored, and at a 100bp shock it comes to ₹0.26 Cr.
- **Key-rate convexities do not sum to total convexity.** The diagonal second derivatives miss the
  cross-partials between tenors, which are 33% of the total here. `convexity_cross_term` reports
  the gap instead of hiding it.
- **A bucketed hedge cannot beat a shock inside one bucket.** On a 20Y-and-beyond shock the ladder
  leaves ₹2.89 Cr, because that shape does not match the triangular bump it was solved on.
- **Limits are illustrative.** In a live mandate they come from the investment policy statement and
  board risk appetite, not from the analyst.
- **G-Secs only** — no credit or spread layer, and no embedded optionality in the bonds.
- **Historical scenarios use representative magnitudes** calibrated to the shape of each episode,
  the 2013 Taper Tantrum and the 2008-09 easing cycle, rather than exact historical quotes.
- **Collateral coverage looks comfortable because the book is unlevered.** Repo funding or a geared
  mandate would change that conclusion, and neither is modelled.
- **Liquidity coverage is LCR-shaped, not Basel LCR.** Run-off factors by counterparty type, caps on
  Level 2 assets and inflow treatment have no clean analogue in an insurance investment book.
- **No credit dimension.** Spread shifts, rating migration and downgrade risk are out of scope here;
  the book is sovereign-only.

---

## Roadmap

- [ ] Hazard-rate liability model with rate-dependent surrender intensity
- [ ] Convexity-matched hedging: add a second-order term to the ladder objective
- [ ] Real RBI/CCIL data ingestion and refit validation
- [ ] Credit-spread layer via a Nelson-Siegel spread curve
- [ ] Historical backtest of hedge performance across the full 2019–2026 sample

---

## License

MIT — see [LICENSE](LICENSE).

*Built with Python, NumPy, SciPy, scikit-learn, SQLite, and Streamlit.*
