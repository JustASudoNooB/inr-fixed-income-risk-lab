"""Portfolio layer.

A portfolio is a named collection of bond holdings stored in the
portfolio_holdings table. This module provides:
  1. A Holding dataclass wrapping a bond and its notional.
  2. A Portfolio class supporting aggregation queries on a given curve.
  3. Loaders and a definer for the default ₹100 Cr base portfolio.

Design choice: portfolios live in the database, not in code. This means
"what if you held a barbell instead?" is a config change (insert different
rows), not a code change.

Weighting conventions:
  - face_weight_pct: weight by notional held (input convention).
  - mv_weight_pct: weight by market value on the current curve (output).
    These differ when bonds trade away from par.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from src.curve import NSSParams
from src.db import get_connection, initialize_schema
from src.pricing import FixedCouponBond, price_bond

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Holding:
    """One position in a portfolio.

    Attributes:
        instrument_id: human-readable identifier (e.g., 'GSEC_10Y_BENCH').
        bond: the underlying FixedCouponBond.
        notional_inr: face amount held in rupees (NOT market value).
        weight_target_pct: the target face-value weight at construction.
    """
    instrument_id: str
    bond: FixedCouponBond
    notional_inr: float
    weight_target_pct: float

    def market_value(self, params: NSSParams) -> float:
        """Market value of this holding on the given curve.

        Returns ₹ amount. Computed as (notional / face_value) * dirty_price.
        """
        dirty_price_per_100 = price_bond(self.bond, params)
        return self.notional_inr * dirty_price_per_100 / self.bond.face_value


@dataclass
class Portfolio:
    """A named collection of holdings."""
    name: str
    holdings: list[Holding] = field(default_factory=list)

    @property
    def total_face_notional(self) -> float:
        return sum(h.notional_inr for h in self.holdings)

    def market_value(self, params: NSSParams) -> float:
        """Aggregate market value (dirty PV) on the given curve."""
        return sum(h.market_value(params) for h in self.holdings)

    def holdings_with_pv(self, params: NSSParams) -> pd.DataFrame:
        """Return per-holding breakdown with both face and market-value weights.

        Columns: instrument_id, tenor_years, coupon_pct, notional_inr,
                 dirty_price, market_value, face_weight_pct, mv_weight_pct.
        """
        rows = []
        total_mv = self.market_value(params)
        for h in self.holdings:
            dirty_price = price_bond(h.bond, params)
            mv = h.notional_inr * dirty_price / h.bond.face_value
            rows.append({
                "instrument_id": h.instrument_id,
                "tenor_years": h.bond.maturity_years,
                "coupon_pct": h.bond.coupon_pct,
                "notional_inr": h.notional_inr,
                "dirty_price": dirty_price,
                "market_value": mv,
                "face_weight_pct": 100.0 * h.notional_inr / self.total_face_notional,
                "mv_weight_pct": 100.0 * mv / total_mv,
            })
        return pd.DataFrame(rows)

    def summary(self, params: NSSParams) -> dict:
        """High-level summary on the given curve."""
        total_mv = self.market_value(params)
        df = self.holdings_with_pv(params)
        return {
            "portfolio_name": self.name,
            "n_holdings": len(self.holdings),
            "curve_date": params.obs_date,
            "total_face_notional": self.total_face_notional,
            "total_market_value": total_mv,
            "premium_or_discount_pct": 100.0 * (total_mv - self.total_face_notional) / self.total_face_notional,
            "weighted_avg_coupon_pct": float((df["coupon_pct"] * df["mv_weight_pct"]).sum() / 100.0),
            "weighted_avg_maturity_years": float((df["tenor_years"] * df["mv_weight_pct"]).sum() / 100.0),
        }


# =====================================================================
# Persistence — load/save portfolios from/to the database
# =====================================================================

def load_portfolio(name: str) -> Portfolio:
    """Load a named portfolio from portfolio_holdings."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT instrument_id, tenor_years, coupon_pct, face_value,
                   notional_inr, weight_pct, coupon_freq
            FROM portfolio_holdings
            WHERE portfolio_name = ?
            ORDER BY tenor_years
            """,
            (name,),
        ).fetchall()

    if not rows:
        raise ValueError(f"No portfolio named '{name}' in database")

    holdings = []
    for r in rows:
        bond = FixedCouponBond(
            coupon_pct=r["coupon_pct"],
            maturity_years=r["tenor_years"],
            face_value=r["face_value"],
            coupon_freq=r["coupon_freq"],
        )
        holdings.append(Holding(
            instrument_id=r["instrument_id"],
            bond=bond,
            notional_inr=r["notional_inr"],
            weight_target_pct=r["weight_pct"],
        ))

    return Portfolio(name=name, holdings=holdings)


def save_portfolio(portfolio: Portfolio) -> int:
    """Persist a Portfolio to the database. Idempotent on (portfolio_name, instrument_id)."""
    initialize_schema()

    # First, clear any existing rows for this portfolio so we don't accumulate stale holdings.
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM portfolio_holdings WHERE portfolio_name = ?",
            (portfolio.name,),
        )
        rows = [
            (
                portfolio.name,
                h.instrument_id,
                h.bond.maturity_years,
                h.bond.coupon_pct,
                h.bond.face_value,
                h.notional_inr,
                h.weight_target_pct,
                h.bond.coupon_freq,
            )
            for h in portfolio.holdings
        ]
        conn.executemany(
            """
            INSERT INTO portfolio_holdings
                (portfolio_name, instrument_id, tenor_years, coupon_pct,
                 face_value, notional_inr, weight_pct, coupon_freq)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


# =====================================================================
# Portfolio definitions
# =====================================================================

# The base ₹100 Cr portfolio per our Phase 0 design:
#   25% 5Y, 35% 10Y, 20% 15Y, 20% 30Y by face value.
# Coupon rates chosen to be near the current on-the-run zero rates,
# representing fresh benchmark issues.
TOTAL_NOTIONAL_INR = 100_00_00_000  # ₹100 Cr in rupees

BASE_PORTFOLIO_HOLDINGS = [
    # (instrument_id, tenor_years, coupon_pct, weight_pct)
    ("GSEC_5Y_BENCH",  5.0,  6.20, 25.0),
    ("GSEC_10Y_BENCH", 10.0, 6.45, 35.0),
    ("GSEC_15Y_BENCH", 15.0, 6.55, 20.0),
    ("GSEC_30Y_BENCH", 30.0, 6.65, 20.0),
]


def define_default_portfolio(name: str = "BASE_100CR",
                              total_notional: float = TOTAL_NOTIONAL_INR) -> Portfolio:
    """Build the default ₹100 Cr base portfolio in code, save it to the DB, return it.

    The weights here are by face value, matching our Phase 0 spec.
    """
    holdings = []
    for instrument_id, tenor, coupon, weight in BASE_PORTFOLIO_HOLDINGS:
        notional = total_notional * weight / 100.0
        bond = FixedCouponBond(coupon_pct=coupon, maturity_years=tenor)
        holdings.append(Holding(
            instrument_id=instrument_id,
            bond=bond,
            notional_inr=notional,
            weight_target_pct=weight,
        ))

    portfolio = Portfolio(name=name, holdings=holdings)
    save_portfolio(portfolio)
    logger.info(f"Defined and saved portfolio '{name}' with {len(holdings)} holdings, "
                f"total notional ₹{total_notional/1e7:.2f} Cr")
    return portfolio


# =====================================================================
# Alternative portfolio: barbell (interview talking point)
# =====================================================================

BARBELL_PORTFOLIO_HOLDINGS = [
    ("GSEC_2Y_BENCH",  2.0,  5.80, 30.0),
    ("GSEC_5Y_BENCH",  5.0,  6.20, 10.0),
    ("GSEC_30Y_BENCH", 30.0, 6.65, 60.0),
]


def define_barbell_portfolio(name: str = "BARBELL_100CR",
                              total_notional: float = TOTAL_NOTIONAL_INR) -> Portfolio:
    """A barbell — short and long concentrations, light in the belly.

    Useful as an alternative for the Streamlit dashboard and for interview talk:
    'what if you held a barbell instead of a bullet?' has a runnable answer.
    """
    holdings = []
    for instrument_id, tenor, coupon, weight in BARBELL_PORTFOLIO_HOLDINGS:
        notional = total_notional * weight / 100.0
        bond = FixedCouponBond(coupon_pct=coupon, maturity_years=tenor)
        holdings.append(Holding(
            instrument_id=instrument_id, bond=bond,
            notional_inr=notional, weight_target_pct=weight,
        ))
    portfolio = Portfolio(name=name, holdings=holdings)
    save_portfolio(portfolio)
    logger.info(f"Defined and saved barbell portfolio '{name}'")
    return portfolio


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    # Build and save the default portfolios.
    base = define_default_portfolio()
    barbell = define_barbell_portfolio()

    # Load and value on the most recent curve.
    from datetime import date as _date
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1"
        ).fetchone()
    obs_date_val = row["obs_date"]
    if isinstance(obs_date_val, str):
        obs_date_val = _date.fromisoformat(obs_date_val)
    p = NSSParams(
        beta0=row["beta0"], beta1=row["beta1"], beta2=row["beta2"], beta3=row["beta3"],
        lam1=row["lam1"], lam2=row["lam2"],
        obs_date=obs_date_val,
        rmse_bps=row["rmse_bps"], max_resid_bps=row["max_resid_bps"],
        n_tenors_used=row["n_tenors_used"], fit_status=row["fit_status"],
    )

    loaded = load_portfolio("BASE_100CR")
    print(f"\nLoaded portfolio: {loaded.name}")
    print(f"Number of holdings: {len(loaded.holdings)}")

    summary = loaded.summary(p)
    print(f"\nSummary on curve date {summary['curve_date']}:")
    print(f"  Total face notional:        ₹ {summary['total_face_notional']/1e7:>10.4f} Cr")
    print(f"  Total market value:         ₹ {summary['total_market_value']/1e7:>10.4f} Cr")
    print(f"  Premium/discount to face:   {summary['premium_or_discount_pct']:>10.4f}%")
    print(f"  Weighted avg coupon:        {summary['weighted_avg_coupon_pct']:>10.4f}%")
    print(f"  Weighted avg maturity:      {summary['weighted_avg_maturity_years']:>10.4f} years")

    print(f"\nHolding-level breakdown:")
    df = loaded.holdings_with_pv(p)
    df["notional_cr"] = df["notional_inr"] / 1e7
    df["mv_cr"] = df["market_value"] / 1e7
    print(df[["instrument_id", "tenor_years", "coupon_pct", "notional_cr",
              "dirty_price", "mv_cr", "face_weight_pct", "mv_weight_pct"]].to_string(index=False))
