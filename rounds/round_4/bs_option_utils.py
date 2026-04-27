import math
from dataclasses import dataclass
from typing import Optional


_INV_SQRT_TWO = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class CallGreeks:
    price: float
    intrinsic: float
    time_value: float
    sigma: float
    d1: float
    d2: float
    delta: float
    gamma: float
    theta: float
    vega: float


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) * _INV_SQRT_TWO))


def normal_pdf(x: float) -> float:
    x = float(x)
    return math.exp(-0.5 * x * x) * _INV_SQRT_2PI


def bs_call_price(
    spot: float,
    strike: float,
    tte_years: float,
    sigma: float,
) -> float:
    spot = float(spot)
    strike = float(strike)
    tte_years = float(tte_years)
    sigma = float(sigma)

    if spot <= 0.0 or strike <= 0.0 or tte_years <= 0.0:
        return max(spot - strike, 0.0)

    intrinsic = max(spot - strike, 0.0)
    vol_time = sigma * math.sqrt(tte_years)
    if vol_time <= 0.0:
        return intrinsic

    log_moneyness = math.log(spot / strike)
    half_tte = 0.5 * tte_years
    d1 = (log_moneyness + sigma * sigma * half_tte) / vol_time
    d2 = d1 - vol_time
    return spot * normal_cdf(d1) - strike * normal_cdf(d2)


def bs_call_implied_vol(
    spot: float,
    strike: float,
    tte_years: float,
    option_price: float,
    min_sigma: float = 0.12,
    max_sigma: float = 5.0,
    iterations: int = 28,
    iv_high_cap: float = 10.0,
) -> Optional[float]:
    spot = float(spot)
    strike = float(strike)
    tte_years = float(tte_years)
    option_price = float(option_price)
    min_sigma = float(min_sigma)
    max_sigma = float(max_sigma)

    if spot <= 0.0 or strike <= 0.0 or tte_years <= 0.0:
        return None

    intrinsic = max(spot - strike, 0.0)
    if option_price < intrinsic - 1e-9:
        return None
    if option_price <= intrinsic + 1e-9:
        return min_sigma

    low = 1e-6
    high = max(max_sigma, min_sigma)
    high_price = bs_call_price(spot, strike, tte_years, high)
    while high_price < option_price and high < float(iv_high_cap):
        high *= 2.0
        high_price = bs_call_price(spot, strike, tte_years, high)
    if high_price < option_price:
        return None

    for _ in range(int(iterations)):
        mid = 0.5 * (low + high)
        mid_price = bs_call_price(spot, strike, tte_years, mid)
        if mid_price < option_price:
            low = mid
        else:
            high = mid
    return max(0.5 * (low + high), min_sigma)


def bs_call_greeks(
    spot: float,
    strike: float,
    tte_years: float,
    sigma: float,
) -> Optional[CallGreeks]:
    spot = float(spot)
    strike = float(strike)
    tte_years = float(tte_years)
    sigma = float(sigma)

    if spot <= 0.0 or strike <= 0.0 or tte_years <= 0.0 or sigma < 0.0:
        return None

    intrinsic = max(spot - strike, 0.0)
    sqrt_tte = math.sqrt(tte_years)
    vol_time = sigma * sqrt_tte

    if vol_time <= 0.0:
        delta = 1.0 if spot > strike else 0.0
        return CallGreeks(
            price=intrinsic,
            intrinsic=intrinsic,
            time_value=0.0,
            sigma=sigma,
            d1=float("inf") if spot > strike else float("-inf"),
            d2=float("inf") if spot > strike else float("-inf"),
            delta=delta,
            gamma=0.0,
            theta=0.0,
            vega=0.0,
        )

    log_moneyness = math.log(spot / strike)
    half_tte = 0.5 * tte_years
    d1 = (log_moneyness + sigma * sigma * half_tte) / vol_time
    d2 = d1 - vol_time
    cdf_d1 = normal_cdf(d1)
    cdf_d2 = normal_cdf(d2)
    pdf_d1 = normal_pdf(d1)
    price = spot * cdf_d1 - strike * cdf_d2
    return CallGreeks(
        price=price,
        intrinsic=intrinsic,
        time_value=price - intrinsic,
        sigma=sigma,
        d1=d1,
        d2=d2,
        delta=cdf_d1,
        gamma=pdf_d1 / (spot * sigma * sqrt_tte),
        theta=-spot * pdf_d1 * sigma / (2.0 * sqrt_tte),
        vega=spot * pdf_d1 * sqrt_tte,
    )


def bs_call_iv_and_greeks(
    spot: float,
    strike: float,
    tte_years: float,
    option_price: float,
    min_sigma: float = 0.12,
    max_sigma: float = 5.0,
    iterations: int = 28,
    iv_high_cap: float = 10.0,
) -> Optional[CallGreeks]:
    sigma = bs_call_implied_vol(
        spot=spot,
        strike=strike,
        tte_years=tte_years,
        option_price=option_price,
        min_sigma=min_sigma,
        max_sigma=max_sigma,
        iterations=iterations,
        iv_high_cap=iv_high_cap,
    )
    if sigma is None:
        return None
    return bs_call_greeks(
        spot=spot,
        strike=strike,
        tte_years=tte_years,
        sigma=sigma,
    )


def effective_moneyness(
    spot: float,
    strike: float,
    tte_years: float,
) -> Optional[float]:
    spot = float(spot)
    strike = float(strike)
    tte_years = float(tte_years)
    if spot <= 0.0 or strike <= 0.0 or tte_years <= 0.0:
        return None
    return math.log(strike / spot) / math.sqrt(tte_years)
