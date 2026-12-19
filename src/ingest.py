"""Ingest daily G-Sec yields into the yields_daily table.

Expected input: CSV files in data/raw/ with a date column and tenor columns
(3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 15Y, 20Y, 30Y). Column names are normalized
in _parse_csv() via TENOR_LABEL_MAP.

Run as a script: python -m src.ingest
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.db import get_connection, initialize_schema

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"

TENOR_LABEL_MAP = {
    "3M": 0.25, "3 Month": 0.25, "91 Days": 0.25, "91D": 0.25,
    "6M": 0.5, "6 Month": 0.5, "182 Days": 0.5, "182D": 0.5,
    "1Y": 1.0, "1 Year": 1.0, "364 Days": 1.0,
    "2Y": 2.0, "2 Year": 2.0,
    "3Y": 3.0, "3 Year": 3.0,
    "5Y": 5.0, "5 Year": 5.0,
    "7Y": 7.0, "7 Year": 7.0,
    "10Y": 10.0, "10 Year": 10.0,
    "15Y": 15.0, "15 Year": 15.0,
    "20Y": 20.0, "20 Year": 20.0,
    "30Y": 30.0, "30 Year": 30.0,
}

MIN_YIELD_PCT = 2.0
MAX_YIELD_PCT = 15.0
EXPECTED_TENORS = {0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0}


def _parse_csv(path: Path) -> pd.DataFrame:
    """Parse a wide-format yields CSV into long format.

    Returns columns: [obs_date, tenor_years, yield_pct].
    """
    df = pd.read_csv(path)

    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    if date_col is None:
        raise ValueError(f"No date column in {path.name}; columns: {list(df.columns)}")

    df["obs_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.date
    df = df.dropna(subset=["obs_date"])

    tenor_cols = {c: TENOR_LABEL_MAP[c.strip()] for c in df.columns if c.strip() in TENOR_LABEL_MAP}
    if not tenor_cols:
        raise ValueError(f"No recognized tenor columns in {path.name}; columns: {list(df.columns)}")

    long_df = df[["obs_date"] + list(tenor_cols.keys())].melt(
        id_vars="obs_date", var_name="tenor_label", value_name="yield_raw"
    )
    long_df["tenor_years"] = long_df["tenor_label"].map(tenor_cols)

    long_df["yield_pct"] = (
        long_df["yield_raw"].astype(str).str.replace(r"[^\d.\-]", "", regex=True).replace("", pd.NA)
    )
    long_df["yield_pct"] = pd.to_numeric(long_df["yield_pct"], errors="coerce")

    n_before = len(long_df)
    long_df = long_df.dropna(subset=["yield_pct"])
    if n_before > len(long_df):
        logger.info(f"{path.name}: dropped {n_before - len(long_df)} unparseable yield cells")

    return long_df[["obs_date", "tenor_years", "yield_pct"]].reset_index(drop=True)


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    """Apply sanity checks. Drops out-of-range rows; raises if >1% are dropped."""
    n_total = len(df)
    in_range = df["yield_pct"].between(MIN_YIELD_PCT, MAX_YIELD_PCT)
    n_dropped = (~in_range).sum()

    if n_dropped > 0:
        pct = 100 * n_dropped / n_total
        logger.warning(f"Dropping {n_dropped} rows ({pct:.2f}%) outside [{MIN_YIELD_PCT}, {MAX_YIELD_PCT}]%")
        if pct > 1.0:
            raise ValueError(f"More than 1% of rows failed range check ({pct:.2f}%)")

    df_valid = df.loc[in_range].copy()

    unexpected = set(df_valid["tenor_years"].unique()) - EXPECTED_TENORS
    if unexpected:
        logger.warning(f"Unexpected tenors dropped: {sorted(unexpected)}")
        df_valid = df_valid[df_valid["tenor_years"].isin(EXPECTED_TENORS)]

    return df_valid


def _flag_stale_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """Mark rows where yield equals the previous business day's yield to 4dp."""
    df = df.sort_values(["tenor_years", "obs_date"]).copy()
    df["yield_prev"] = df.groupby("tenor_years")["yield_pct"].shift(1)
    df["is_stale"] = (
        (df["yield_pct"].round(4) == df["yield_prev"].round(4)) & df["yield_prev"].notna()
    ).astype(int)
    n_stale = df["is_stale"].sum()
    if n_stale > 0:
        logger.info(f"Flagged {n_stale} rows as potentially stale")
    return df.drop(columns=["yield_prev"])


def _write_to_db(df: pd.DataFrame, source: str) -> int:
    """Idempotent write via INSERT OR REPLACE."""
    rows = [
        (str(r.obs_date), float(r.tenor_years), float(r.yield_pct), source, int(r.is_stale))
        for r in df.itertuples(index=False)
    ]
    with get_connection() as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO yields_daily
                (obs_date, tenor_years, yield_pct, source, is_stale)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def ingest_directory(raw_dir: Path = RAW_DIR, source: str = "SYNTHETIC") -> dict:
    """Top-level entry point. Ingests every CSV in raw_dir."""
    initialize_schema()

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files in {raw_dir}")

    all_dfs = []
    for path in csv_files:
        logger.info(f"Parsing {path.name}")
        all_dfs.append(_parse_csv(path))

    df = pd.concat(all_dfs, ignore_index=True)
    df = df.drop_duplicates(subset=["obs_date", "tenor_years"])
    df = _validate(df)
    df = _flag_stale_quotes(df)

    n_written = _write_to_db(df, source=source)

    return {
        "files_read": len(csv_files),
        "rows_written": n_written,
        "date_range": (str(df["obs_date"].min()), str(df["obs_date"].max())),
        "tenors_present": sorted(df["tenor_years"].unique().tolist()),
        "stale_flagged": int(df["is_stale"].sum()),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    stats = ingest_directory()
    print("\nIngestion complete:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
