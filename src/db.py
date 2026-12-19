"""Database connection and schema initialization for INR Rates Risk Lab.

All other modules import get_connection() from here. This is the single
place that knows the database path and the schema.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "inr_rates.db"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS yields_daily (
    obs_date     DATE     NOT NULL,
    tenor_years  REAL     NOT NULL,
    yield_pct    REAL     NOT NULL,
    source       TEXT     NOT NULL,
    is_stale     INTEGER  NOT NULL DEFAULT 0,
    PRIMARY KEY (obs_date, tenor_years, source)
);

CREATE INDEX IF NOT EXISTS idx_yields_date ON yields_daily(obs_date);
CREATE INDEX IF NOT EXISTS idx_yields_tenor ON yields_daily(tenor_years);

CREATE TABLE IF NOT EXISTS nss_params (
    obs_date       DATE     NOT NULL,
    beta0          REAL     NOT NULL,
    beta1          REAL     NOT NULL,
    beta2          REAL     NOT NULL,
    beta3          REAL     NOT NULL,
    lam1           REAL     NOT NULL,
    lam2           REAL     NOT NULL,
    rmse_bps       REAL     NOT NULL,
    max_resid_bps  REAL     NOT NULL,
    n_tenors_used  INTEGER  NOT NULL,
    fit_status     TEXT     NOT NULL,
    fitted_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (obs_date)
);

CREATE INDEX IF NOT EXISTS idx_nss_status ON nss_params(fit_status);

CREATE TABLE IF NOT EXISTS portfolio_holdings (
    holding_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_name  TEXT    NOT NULL,
    instrument_id   TEXT    NOT NULL,
    tenor_years     REAL    NOT NULL,
    coupon_pct      REAL    NOT NULL,
    face_value      REAL    NOT NULL,
    notional_inr    REAL    NOT NULL,
    weight_pct      REAL    NOT NULL,
    coupon_freq     INTEGER NOT NULL DEFAULT 2,
    UNIQUE (portfolio_name, instrument_id)
);

CREATE INDEX IF NOT EXISTS idx_portfolio_name ON portfolio_holdings(portfolio_name);

CREATE TABLE IF NOT EXISTS liability_cashflows (
    liability_book    TEXT    NOT NULL,
    period_index      INTEGER NOT NULL,
    time_to_cf_years  REAL    NOT NULL,
    cashflow_inr      REAL    NOT NULL,
    PRIMARY KEY (liability_book, period_index)
);

CREATE INDEX IF NOT EXISTS idx_liability_book ON liability_cashflows(liability_book);

CREATE TABLE IF NOT EXISTS scenario_definitions (
    scenario_id    TEXT    NOT NULL,
    tenor_years    REAL    NOT NULL,
    shock_bps      REAL    NOT NULL,
    scenario_type  TEXT    NOT NULL,
    description    TEXT,
    PRIMARY KEY (scenario_id, tenor_years)
);

CREATE INDEX IF NOT EXISTS idx_scenario_type ON scenario_definitions(scenario_type);

CREATE TABLE IF NOT EXISTS limit_breaches (
    run_id       INTEGER NOT NULL,
    obs_date     DATE    NOT NULL,
    limit_id     TEXT    NOT NULL,
    status       TEXT    NOT NULL,
    exposure     REAL    NOT NULL,
    limit_value  REAL    NOT NULL,
    utilisation  REAL    NOT NULL,
    excess       REAL    NOT NULL,
    owner        TEXT,
    logged_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (run_id, obs_date, limit_id)
);

CREATE INDEX IF NOT EXISTS idx_breach_status ON limit_breaches(status);

CREATE TABLE IF NOT EXISTS scenario_outputs (
    run_id            INTEGER NOT NULL,
    scenario_id       TEXT    NOT NULL,
    portfolio_name    TEXT    NOT NULL,
    liability_book    TEXT    NOT NULL,
    base_curve_date   DATE    NOT NULL,
    asset_pv_base     REAL    NOT NULL,
    asset_pv_shocked  REAL    NOT NULL,
    asset_pnl         REAL    NOT NULL,
    liab_pv_base      REAL    NOT NULL,
    liab_pv_shocked   REAL    NOT NULL,
    liab_pnl          REAL    NOT NULL,
    net_pnl           REAL    NOT NULL,
    run_timestamp     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (run_id, scenario_id, portfolio_name)
);
"""


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with sensible defaults."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_schema() -> None:
    """Create the yields_daily table and indexes. Idempotent."""
    with get_connection() as conn:
        conn.executescript(SCHEMA_SQL)


if __name__ == "__main__":
    initialize_schema()
    print(f"Schema initialized at {DB_PATH}")
