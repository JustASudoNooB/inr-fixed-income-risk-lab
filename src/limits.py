"""Risk limits, breach detection and the exception log.

Measuring risk is only half of a risk function. The other half is having agreed
limits, checking exposures against them, and escalating what breaches. This
module is that half.

Structure
---------
A limit is a metric, a threshold, and a direction. Exposures are evaluated
against every limit and each returns one of three states:

    OK      utilisation at or below the warning level
    WARN    utilisation past the warning level but within the limit
    BREACH  limit exceeded

Utilisation is |exposure| / |limit|, so a limit at 80% used is at 0.80 whether
the metric is a ceiling or a floor. WARN defaults to 80% of limit, which is the
usual convention: a warning gives time to reposition before the limit binds.

Breaches are appended to a log with the observation date, the exposure, the
limit and the excess, so the history is durable rather than a screen that
refreshes. That log is what an ERM pack reports.

Limits used here
----------------
The defaults below are illustrative, chosen to sit near current exposures so the
framework demonstrably fires rather than sitting green forever. In a real
mandate they come from the investment policy statement and the board risk
appetite, not from the analyst.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Optional, Sequence

import pandas as pd

from src.db import get_connection, initialize_schema

logger = logging.getLogger(__name__)


class LimitStatus(str, Enum):
    OK = "OK"
    WARN = "WARN"
    BREACH = "BREACH"


class Direction(str, Enum):
    MAX = "MAX"    # exposure must stay at or below the limit
    MIN = "MIN"    # exposure must stay at or above the limit


@dataclass(frozen=True)
class RiskLimit:
    """One line of the risk appetite statement.

    Attributes:
        limit_id: short stable identifier, used in the breach log.
        description: what a reader of the ERM pack needs to understand it.
        metric_unit: the unit the exposure is expressed in.
        limit_value: the threshold.
        direction: MAX for a ceiling, MIN for a floor.
        warn_at: for MAX limits, the fraction of the limit at which status
                 turns WARN.
        min_warn_headroom: for MIN limits, the fraction above the floor within
                 which status turns WARN. 0.10 means "warn once the metric is
                 less than 10% above its floor".
        owner: who escalation goes to. Present because a limit with no owner
               never actually gets actioned.
    """
    limit_id: str
    description: str
    metric_unit: str
    limit_value: float
    direction: Direction = Direction.MAX
    warn_at: float = 0.80
    min_warn_headroom: float = 0.10
    owner: str = "ALM Committee"


@dataclass(frozen=True)
class LimitCheck:
    """The result of testing one exposure against one limit."""
    limit_id: str
    description: str
    exposure: float
    limit_value: float
    metric_unit: str
    direction: Direction
    utilisation: float
    status: LimitStatus
    excess: float          # 0.0 unless breached
    owner: str


# =====================================================================
# Evaluation
# =====================================================================

def check_limit(limit: RiskLimit, exposure: float) -> LimitCheck:
    """Test a single exposure against a single limit.

    MAX limits compare on absolute value, because a duration gap of -9.3 years
    is as much of a gap as +9.3 years. MIN limits use the signed value, since a
    negative hedge effectiveness is worse than a small positive one rather than
    equivalent to it.

    The two directions need different warning bands. For a ceiling, "80% of the
    limit" is the natural warning. For a floor, the same ratio misbehaves: a
    perfect hedge (1.00 against a 0.80 floor) gives a ratio of 0.80 and would
    warn, which is nonsense. MIN limits therefore warn on headroom above the
    floor instead: WARN once the metric is within min_warn_headroom of it.
    """
    if limit.direction is Direction.MAX:
        measured = abs(exposure)
        cap = abs(limit.limit_value)
        utilisation = measured / cap if cap else float("inf")
        breached = measured > cap
        excess = measured - cap if breached else 0.0
        if breached:
            status = LimitStatus.BREACH
        elif utilisation >= limit.warn_at:
            status = LimitStatus.WARN
        else:
            status = LimitStatus.OK
    else:
        measured = exposure
        floor = limit.limit_value
        # Utilisation still reads "1.0 means at the limit", for a single scale
        # across both directions on the report.
        utilisation = (floor / measured) if measured > 0 else float("inf")
        breached = measured < floor
        excess = floor - measured if breached else 0.0
        warn_level = floor * (1.0 + limit.min_warn_headroom)
        if breached:
            status = LimitStatus.BREACH
        elif measured < warn_level:
            status = LimitStatus.WARN
        else:
            status = LimitStatus.OK

    return LimitCheck(
        limit_id=limit.limit_id,
        description=limit.description,
        exposure=exposure,
        limit_value=limit.limit_value,
        metric_unit=limit.metric_unit,
        direction=limit.direction,
        utilisation=utilisation,
        status=status,
        excess=excess,
        owner=limit.owner,
    )


def run_limit_checks(limits: Sequence[RiskLimit], exposures: dict[str, float]) -> list[LimitCheck]:
    """Evaluate every limit that has a matching exposure.

    A limit with no exposure supplied is skipped and logged rather than silently
    passing, because a limit that is never measured is worse than no limit: it
    reads as green on the report.
    """
    out = []
    for lim in limits:
        if lim.limit_id not in exposures:
            logger.warning("No exposure supplied for limit %s; not evaluated", lim.limit_id)
            continue
        out.append(check_limit(lim, exposures[lim.limit_id]))
    return out


def checks_to_frame(checks: Sequence[LimitCheck]) -> pd.DataFrame:
    """Tidy frame for the ERM pack, worst status first."""
    df = pd.DataFrame([{
        "Limit ID": c.limit_id,
        "Description": c.description,
        "Exposure": c.exposure,
        "Limit": c.limit_value,
        "Unit": c.metric_unit,
        "Utilisation": c.utilisation,
        "Status": c.status.value,
        "Excess": c.excess,
        "Owner": c.owner,
    } for c in checks])
    if df.empty:
        return df
    order = {"BREACH": 0, "WARN": 1, "OK": 2}
    df["_o"] = df["Status"].map(order)
    return df.sort_values(["_o", "Utilisation"], ascending=[True, False]).drop(columns="_o")


def summarise(checks: Sequence[LimitCheck]) -> dict:
    """Headline counts for the top of an ERM report."""
    n_breach = sum(1 for c in checks if c.status is LimitStatus.BREACH)
    n_warn = sum(1 for c in checks if c.status is LimitStatus.WARN)
    if n_breach:
        overall = "RED"
    elif n_warn:
        overall = "AMBER"
    else:
        overall = "GREEN"
    return {
        "overall": overall,
        "n_limits": len(checks),
        "n_breach": n_breach,
        "n_warn": n_warn,
        "n_ok": len(checks) - n_breach - n_warn,
        "worst_utilisation": max((c.utilisation for c in checks), default=0.0),
    }


# =====================================================================
# Breach log
# =====================================================================

def log_breaches(checks: Sequence[LimitCheck], obs_date: date, run_id: int = 1) -> int:
    """Append breaches and warnings to the durable exception log.

    Warnings are logged as well as breaches. A limit that sat at 95% for six
    weeks before breaching is a different conversation from one that jumped from
    40% overnight, and only the log can tell them apart.
    """
    initialize_schema()
    ids = [c.limit_id for c in checks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(
            f"Duplicate limit_id(s) {sorted(dupes)}: each limit must appear once "
            "per run, otherwise the exception log cannot key them apart."
        )
    rows = [
        (run_id, str(obs_date), c.limit_id, c.status.value, float(c.exposure),
         float(c.limit_value), float(c.utilisation), float(c.excess), c.owner)
        for c in checks
        if c.status in (LimitStatus.BREACH, LimitStatus.WARN)
    ]
    if not rows:
        return 0
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM limit_breaches WHERE run_id = ? AND obs_date = ?",
            (run_id, str(obs_date)),
        )
        conn.executemany(
            """
            INSERT INTO limit_breaches
                (run_id, obs_date, limit_id, status, exposure, limit_value,
                 utilisation, excess, owner)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def load_breach_log(limit_id: Optional[str] = None) -> pd.DataFrame:
    """Read the exception log, optionally for one limit."""
    with get_connection() as conn:
        if limit_id:
            return pd.read_sql_query(
                "SELECT * FROM limit_breaches WHERE limit_id = ? ORDER BY obs_date",
                conn, params=(limit_id,),
            )
        return pd.read_sql_query(
            "SELECT * FROM limit_breaches ORDER BY obs_date, limit_id", conn
        )


# =====================================================================
# Default limit set
# =====================================================================

DEFAULT_LIMITS: tuple[RiskLimit, ...] = (
    RiskLimit(
        limit_id="DURATION_GAP",
        description="Asset minus liability modified duration",
        metric_unit="years",
        limit_value=10.0,
        direction=Direction.MAX,
    ),
    RiskLimit(
        limit_id="NET_PV01",
        description="Surplus sensitivity to a 1bp parallel shift",
        metric_unit="INR lakh/bp",
        limit_value=10.0,
        direction=Direction.MAX,
    ),
    RiskLimit(
        limit_id="KRD_BUCKET_MAX",
        description="Largest single-tenor surplus PV01",
        metric_unit="INR lakh/bp",
        limit_value=5.0,
        direction=Direction.MAX,
    ),
    RiskLimit(
        limit_id="HEDGE_EFFECTIVENESS",
        description="Variance of surplus removed by the hedge programme",
        metric_unit="fraction",
        limit_value=0.80,
        direction=Direction.MIN,
        owner="Investment Committee",
    ),
    RiskLimit(
        limit_id="WORST_STRESS_LOSS",
        description="Largest surplus loss across the stress suite",
        metric_unit="INR crore",
        limit_value=5.0,
        direction=Direction.MAX,
    ),
    RiskLimit(
        limit_id="COLLATERAL_COVERAGE",
        description="Post-haircut collateral against the largest stressed margin call",
        metric_unit="x cover",
        limit_value=2.0,
        direction=Direction.MIN,
        min_warn_headroom=0.50,
        owner="Treasury",
    ),
    RiskLimit(
        limit_id="LIQUIDITY_COVERAGE",
        description="Liquid assets against 30-day net outflows under stress",
        metric_unit="x cover",
        limit_value=1.0,
        direction=Direction.MIN,
        min_warn_headroom=0.25,
        owner="Treasury",
    ),
    RiskLimit(
        limit_id="CONVEXITY_RESIDUAL",
        description="Second-order surplus P&L left after the first-order hedge, at 100bp",
        metric_unit="INR crore",
        limit_value=1.0,
        direction=Direction.MAX,
    ),
)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    from src.curve import NSSParams
    from src.portfolio import load_portfolio, define_default_portfolio
    from src.liabilities import (
        define_default_liabilities, load_liability_cashflows, DEFAULT_LIABILITY_SPEC,
    )
    from src.risk import (
        portfolio_pv01, portfolio_modified_duration, cashflow_pv01,
        cashflow_modified_duration, net_krd_money,
    )
    from src.pca import load_daily_changes, run_pca, pca_factor_shock
    from src.stress import build_scenario_suite
    from src.hedge import size_hedge_to_neutralize_pv01, run_hedged_stress, hedge_effectiveness
    from src.ladder import size_krd_matched_ladder, run_ladder_stress
    from src.convexity import residual_convexity_after_hedge

    define_default_portfolio(); define_default_liabilities()
    portfolio = load_portfolio("BASE_100CR")
    lt, la = load_liability_cashflows(DEFAULT_LIABILITY_SPEC.name)

    with get_connection() as conn:
        row = conn.execute("SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1").fetchone()
    obs = row["obs_date"]
    if isinstance(obs, str):
        obs = date.fromisoformat(obs)
    p = NSSParams(
        beta0=row["beta0"], beta1=row["beta1"], beta2=row["beta2"], beta3=row["beta3"],
        lam1=row["lam1"], lam2=row["lam2"], obs_date=obs, rmse_bps=row["rmse_bps"],
        max_resid_bps=row["max_resid_bps"], n_tenors_used=row["n_tenors_used"],
        fit_status=row["fit_status"],
    )

    pc1 = pca_factor_shock(run_pca(load_daily_changes(), 3), 0, 1.0)
    suite = build_scenario_suite(pca_pc1_shock=pc1)
    net_pv01 = portfolio_pv01(portfolio, p) - cashflow_pv01(lt, la, p)

    for label, build in (
        ("UNHEDGED", None),
        ("SINGLE 10Y SWAP", "single"),
        ("KRD-MATCHED LADDER", "ladder"),
    ):
        if build is None:
            swaps, df = [], run_hedged_stress(
                portfolio, lt, la, p, suite,
                size_hedge_to_neutralize_pv01(net_pv01, p, 10.0),
            )
            df = df.assign(net_pnl_hedged=df["net_pnl"])  # unhedged view
            eff = 0.0
            pv01_after = net_pv01
        elif build == "single":
            h = size_hedge_to_neutralize_pv01(net_pv01, p, 10.0)
            swaps = [h.swap]
            df = run_hedged_stress(portfolio, lt, la, p, suite, h)
            eff = hedge_effectiveness(df)["variance_reduction"]
            pv01_after = 0.0
        else:
            L = size_krd_matched_ladder(portfolio, lt, la, p)
            swaps = L.swaps
            df = run_ladder_stress(portfolio, lt, la, p, suite, L)
            eff = hedge_effectiveness(df)["variance_reduction"]
            pv01_after = 0.0

        # The duration gap is a balance-sheet fact and a swap overlay does not
        # change it, so it stays at book level. The KRD buckets DO move with the
        # hedge, so they are measured after it.
        from src.ladder import swap_krd_money
        krd = net_krd_money(portfolio, lt, la, p)
        for sw in swaps:
            for k, v in swap_krd_money(sw, p).items():
                krd[k] += v
        conv = residual_convexity_after_hedge(portfolio, lt, la, p, swaps)

        exposures = {
            "DURATION_GAP": portfolio_modified_duration(portfolio, p)
                            - cashflow_modified_duration(lt, la, p),
            "NET_PV01": pv01_after / 1e5,
            "KRD_BUCKET_MAX": max(abs(v) for v in krd.values()) / 1e5,
            "HEDGE_EFFECTIVENESS": eff,
            "WORST_STRESS_LOSS": min(df["net_pnl_hedged"]) / 1e7,
            "CONVEXITY_RESIDUAL": conv.total_residual_pnl_100bp / 1e7,
        }

        checks = run_limit_checks(DEFAULT_LIMITS, exposures)
        s = summarise(checks)
        n_logged = log_breaches(checks, p.obs_date, run_id=1)

        print(f"\n{label}   overall {s['overall']}   "
              f"{s['n_breach']} breach / {s['n_warn']} warn / {s['n_ok']} ok")
        print("=" * 92)
        print(f"{'Limit':<22}{'Exposure':>13}{'Limit':>11}{'Unit':>16}{'Util':>9}{'Status':>9}")
        print("-" * 92)
        for c in sorted(checks, key=lambda c: {"BREACH": 0, "WARN": 1, "OK": 2}[c.status.value]):
            print(f"{c.limit_id:<22}{c.exposure:>13.2f}{c.limit_value:>11.2f}"
                  f"{c.metric_unit:>16}{c.utilisation:>8.0%}{c.status.value:>9}")
