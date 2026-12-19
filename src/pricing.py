"""Bond pricing engine.

Discounts fixed-coupon bullet bond cashflows on an NSS zero-rate curve.

Conventions (locked, do not change without discussion):
  - Coupon frequency: semi-annual (2 per year), INR G-Sec market standard.
  - Day count: ACT/365.
  - Compounding for discount: continuous. NSS yields are treated as
    continuously compounded zero rates. DF(tau) = exp(-y(tau) * tau / 100).
    The /100 is because we store yields in percent.
  - Face value: 100 per unit.
  - Price returned: dirty (PV of all future cashflows from valuation date).
  - Settlement: T+0 (priced on the observation date of the curve).

References for conventions: RBI Master Direction on G-Sec valuation;
ISDA documentation for ACT/365.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.curve import NSSParams, nss_yield


@dataclass(frozen=True)
class FixedCouponBond:
    """A fixed-coupon bullet bond paying coupons at fixed intervals until maturity.

    Attributes:
        coupon_pct: annual coupon rate in percent (e.g., 7.18 for a 7.18% bond).
        maturity_years: time from valuation date to maturity in years.
        face_value: redemption value at maturity. Default 100.
        coupon_freq: number of coupons per year. Default 2 (semi-annual, INR G-Sec).
    """
    coupon_pct: float
    maturity_years: float
    face_value: float = 100.0
    coupon_freq: int = 2

    def __post_init__(self):
        if self.coupon_pct < 0:
            raise ValueError(f"coupon_pct must be >= 0, got {self.coupon_pct}")
        if self.maturity_years <= 0:
            raise ValueError(f"maturity_years must be > 0, got {self.maturity_years}")
        if self.face_value <= 0:
            raise ValueError(f"face_value must be > 0, got {self.face_value}")
        if self.coupon_freq not in (1, 2, 4):
            raise ValueError(f"coupon_freq must be 1, 2, or 4, got {self.coupon_freq}")


def generate_cashflows(bond: FixedCouponBond) -> tuple[np.ndarray, np.ndarray]:
    """Generate the cashflow schedule for a bond.

    Returns:
        times: array of time-to-cashflow in years, ascending.
        amounts: array of cashflow amounts (coupon or coupon+face).

    Notes on schedule construction:
        - The last cashflow is at maturity_years and includes the face value.
        - We work backward from maturity to ensure the maturity date lines up
          exactly (forward-from-now construction can leave a stub if
          maturity_years isn't a clean multiple of the coupon period).
        - All intermediate cashflows are pure coupons.

    Worked example: a 5Y semi-annual bond with 7% coupon, face 100.
        Coupon period = 0.5 years. Coupon amount = 100 * 7% / 2 = 3.5.
        Cashflows: (0.5, 3.5), (1.0, 3.5), (1.5, 3.5), (2.0, 3.5), (2.5, 3.5),
                   (3.0, 3.5), (3.5, 3.5), (4.0, 3.5), (4.5, 3.5), (5.0, 103.5)
    """
    coupon_period = 1.0 / bond.coupon_freq
    coupon_amount = bond.face_value * bond.coupon_pct / 100.0 / bond.coupon_freq

    # Build times working backward from maturity. This avoids stub periods.
    n_coupons = int(round(bond.maturity_years / coupon_period))
    times = np.array([
        bond.maturity_years - i * coupon_period
        for i in range(n_coupons - 1, -1, -1)
    ])

    amounts = np.full(n_coupons, coupon_amount)
    amounts[-1] += bond.face_value  # Final cashflow includes face redemption.

    return times, amounts


def _discount_factors(times: np.ndarray, params: NSSParams) -> np.ndarray:
    """Compute discount factors at the given times using the NSS zero curve.

    DF(tau) = exp(-y(tau) * tau / 100)

    The /100 converts y from percent (the unit we store) to a decimal rate.
    """
    zero_rates_pct = nss_yield(times, params)
    # Continuous compounding. zero_rates_pct is in percent, so divide by 100.
    return np.exp(-zero_rates_pct * times / 100.0)


def price_bond(bond: FixedCouponBond, params: NSSParams) -> float:
    """Price a fixed-coupon bond on the NSS zero curve.

    Returns the dirty price per unit of face value. For face_value=100, this is
    the conventional "per 100" price quote (e.g., 102.345).
    """
    times, amounts = generate_cashflows(bond)
    discount_factors = _discount_factors(times, params)
    return float(np.sum(amounts * discount_factors))


def yield_to_maturity(bond: FixedCouponBond, dirty_price: float,
                      tol: float = 1e-8, max_iter: int = 100) -> float:
    """Solve for the bond's yield-to-maturity given a dirty price.

    YTM is the constant rate y such that:
        price = sum(cf_i * exp(-y * t_i))

    This is the standard bond yield convention but stated with continuous
    compounding (consistent with our discount factor convention).

    Used primarily for cross-validation: if we price a bond on the NSS curve
    and then back out its YTM, the YTM should be close to the NSS yield at the
    bond's modified duration (Macaulay duration would be exact for a zero).
    """
    times, amounts = generate_cashflows(bond)

    # Newton-Raphson. Starting guess: coupon rate (decent first approximation).
    y = bond.coupon_pct / 100.0
    for _ in range(max_iter):
        df = np.exp(-y * times)
        price = np.sum(amounts * df)
        # Derivative of price wrt y: -sum(t * cf * exp(-y * t))
        dprice_dy = -np.sum(times * amounts * df)
        diff = price - dirty_price
        if abs(diff) < tol:
            return y * 100.0  # back to percent
        y -= diff / dprice_dy

    raise RuntimeError(
        f"YTM did not converge in {max_iter} iterations; last y={y*100:.4f}%, "
        f"last price diff={diff:.6f}"
    )


if __name__ == "__main__":
    # Smoke test: price a benchmark 10Y G-Sec on the most recent curve.
    from src.db import get_connection

    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM nss_params ORDER BY obs_date DESC LIMIT 1"
        ).fetchone()
    from datetime import date
    obs_date_val = row["obs_date"]
    if isinstance(obs_date_val, str):
        obs_date_val = date.fromisoformat(obs_date_val)
    p = NSSParams(
        beta0=row["beta0"], beta1=row["beta1"], beta2=row["beta2"], beta3=row["beta3"],
        lam1=row["lam1"], lam2=row["lam2"],
        obs_date=obs_date_val,
        rmse_bps=row["rmse_bps"], max_resid_bps=row["max_resid_bps"],
        n_tenors_used=row["n_tenors_used"], fit_status=row["fit_status"],
    )

    bond = FixedCouponBond(coupon_pct=6.5, maturity_years=10.0)
    price = price_bond(bond, p)
    ytm = yield_to_maturity(bond, price)
    nss_10y = float(nss_yield(np.array([10.0]), p)[0])

    print(f"Curve date: {p.obs_date}")
    print(f"NSS yield at 10Y: {nss_10y:.4f}%")
    print(f"10Y bond with 6.5% coupon:")
    print(f"  Dirty price: {price:.4f}")
    print(f"  YTM (back-solved): {ytm:.4f}%")
    print(f"  Note: YTM ~ NSS yield at the bond's effective duration, not at maturity.")
