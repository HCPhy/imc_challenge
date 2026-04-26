from __future__ import annotations

import math
from typing import Optional


SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)

HISTORICAL_TTE_DAYS = {
    0: 8.0,
    1: 7.0,
    2: 6.0,
}
HISTORICAL_TTE_DAYS_BY_ROUND = {
    (3, 0): 8.0,
    (3, 1): 7.0,
    (3, 2): 6.0,
    (4, 1): 7.0,
    (4, 2): 6.0,
    (4, 3): 5.0,
}
LIVE_TTE_DAYS_BY_ROUND = {
    3: 5.0,
    4: 4.0,
}
LIVE_ROUND3_TTE_DAYS = 5.0


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / SQRT_2))


def norm_pdf(x: float) -> float:
    x = float(x)
    return math.exp(-0.5 * x * x) / SQRT_2PI


def historical_tte_days(day: int, round_id: int = 3) -> float:
    return float(HISTORICAL_TTE_DAYS_BY_ROUND[(int(round_id), int(day))])


def live_round_tte_days(round_id: int) -> float:
    return float(LIVE_TTE_DAYS_BY_ROUND[int(round_id)])


def live_round3_tte_days() -> float:
    return live_round_tte_days(3)


def d1_d2(
    spot: float,
    strike: float,
    tte_years: float,
    sigma: float,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    vol_time = float(sigma) * math.sqrt(float(tte_years))
    if vol_time <= 0.0:
        raise ValueError("sigma and tte_years must be positive")
    numerator = (
        math.log(float(spot) / float(strike))
        + (float(rate) - float(dividend_yield) + 0.5 * float(sigma) * float(sigma)) * float(tte_years)
    )
    d1 = numerator / vol_time
    d2 = d1 - vol_time
    return d1, d2


def bs_call_price(
    spot: float,
    strike: float,
    tte_years: float,
    sigma: float,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> float:
    if tte_years <= 0.0 or sigma <= 0.0:
        return max(float(spot) - float(strike), 0.0)
    d1, d2 = d1_d2(spot, strike, tte_years, sigma, rate=rate, dividend_yield=dividend_yield)
    disc_q = math.exp(-float(dividend_yield) * float(tte_years))
    disc_r = math.exp(-float(rate) * float(tte_years))
    return float(spot) * disc_q * norm_cdf(d1) - float(strike) * disc_r * norm_cdf(d2)


def bs_call_delta(
    spot: float,
    strike: float,
    tte_years: float,
    sigma: float,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> float:
    if tte_years <= 0.0 or sigma <= 0.0:
        return 1.0 if float(spot) > float(strike) else 0.0
    d1, _ = d1_d2(spot, strike, tte_years, sigma, rate=rate, dividend_yield=dividend_yield)
    disc_q = math.exp(-float(dividend_yield) * float(tte_years))
    return disc_q * norm_cdf(d1)


def bs_call_gamma(
    spot: float,
    strike: float,
    tte_years: float,
    sigma: float,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> float:
    if tte_years <= 0.0 or sigma <= 0.0 or spot <= 0.0:
        return 0.0
    d1, _ = d1_d2(spot, strike, tte_years, sigma, rate=rate, dividend_yield=dividend_yield)
    disc_q = math.exp(-float(dividend_yield) * float(tte_years))
    return disc_q * norm_pdf(d1) / (float(spot) * float(sigma) * math.sqrt(float(tte_years)))


def bs_call_vega(
    spot: float,
    strike: float,
    tte_years: float,
    sigma: float,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> float:
    if tte_years <= 0.0 or sigma <= 0.0:
        return 0.0
    d1, _ = d1_d2(spot, strike, tte_years, sigma, rate=rate, dividend_yield=dividend_yield)
    disc_q = math.exp(-float(dividend_yield) * float(tte_years))
    return float(spot) * disc_q * norm_pdf(d1) * math.sqrt(float(tte_years))


def bs_call_theta(
    spot: float,
    strike: float,
    tte_years: float,
    sigma: float,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
) -> float:
    if tte_years <= 0.0 or sigma <= 0.0:
        return 0.0
    d1, d2 = d1_d2(spot, strike, tte_years, sigma, rate=rate, dividend_yield=dividend_yield)
    disc_q = math.exp(-float(dividend_yield) * float(tte_years))
    disc_r = math.exp(-float(rate) * float(tte_years))
    first = -float(spot) * disc_q * norm_pdf(d1) * float(sigma) / (2.0 * math.sqrt(float(tte_years)))
    second = float(dividend_yield) * float(spot) * disc_q * norm_cdf(d1)
    third = -float(rate) * float(strike) * disc_r * norm_cdf(d2)
    return first + second + third


def implied_vol_call(
    spot: float,
    strike: float,
    tte_years: float,
    option_price: float,
    rate: float = 0.0,
    dividend_yield: float = 0.0,
    min_sigma: float = 0.12,
    max_sigma: float = 5.0,
    max_iter: int = 80,
    price_tol: float = 1e-9,
) -> Optional[float]:
    lower_bound = max(float(spot) - float(strike), 0.0)
    if option_price < lower_bound - price_tol:
        return None
    if option_price <= lower_bound + price_tol:
        return float(min_sigma)

    low = 1e-6
    high = float(max_sigma)
    high_price = bs_call_price(
        spot,
        strike,
        tte_years,
        high,
        rate=rate,
        dividend_yield=dividend_yield,
    )
    while high_price < option_price and high < 10.0:
        high *= 2.0
        high_price = bs_call_price(
            spot,
            strike,
            tte_years,
            high,
            rate=rate,
            dividend_yield=dividend_yield,
        )

    if high_price < option_price:
        return None

    for _ in range(int(max_iter)):
        mid = 0.5 * (low + high)
        mid_price = bs_call_price(
            spot,
            strike,
            tte_years,
            mid,
            rate=rate,
            dividend_yield=dividend_yield,
        )
        if mid_price < option_price:
            low = mid
        else:
            high = mid

    value = 0.5 * (low + high)
    if value < float(min_sigma):
        return float(min_sigma)
    return value
