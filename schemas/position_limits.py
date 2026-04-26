from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Iterable


ROUND_POSITION_LIMITS: Dict[int, Dict[str, int]] = {
    0: {
        "EMERALDS": 80,
        "TOMATOES": 80,
    },
    1: {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    },
    2: {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    },
    3: {
        "HYDROGEL_PACK": 200,
        "VELVETFRUIT_EXTRACT": 200,
        "VEV_4000": 300,
        "VEV_4500": 300,
        "VEV_5000": 300,
        "VEV_5100": 300,
        "VEV_5200": 300,
        "VEV_5300": 300,
        "VEV_5400": 300,
        "VEV_5500": 300,
        "VEV_6000": 300,
        "VEV_6500": 300,
    },
    4: {
        "HYDROGEL_PACK": 200,
        "VELVETFRUIT_EXTRACT": 200,
        "VEV_4000": 300,
        "VEV_4500": 300,
        "VEV_5000": 300,
        "VEV_5100": 300,
        "VEV_5200": 300,
        "VEV_5300": 300,
        "VEV_5400": 300,
        "VEV_5500": 300,
        "VEV_6000": 300,
        "VEV_6500": 300,
    },
}


class PositionLimitError(ValueError):
    pass


def normalize_position_limits(limits: Mapping[str, Any]) -> Dict[str, int]:
    normalized: Dict[str, int] = {}

    for product, limit in limits.items():
        if not isinstance(product, str):
            raise PositionLimitError("Position-limit product keys must be strings.")

        try:
            normalized_limit = int(limit)
        except Exception as exc:
            raise PositionLimitError(
                f"Position limit for {product} must be int-like, got {limit!r}."
            ) from exc

        if normalized_limit < 0:
            raise PositionLimitError(f"Position limit for {product} must be non-negative.")

        normalized[product] = normalized_limit

    return dict(sorted(normalized.items()))


def get_round_position_limits(round_no: int) -> Dict[str, int]:
    round_limits = ROUND_POSITION_LIMITS.get(int(round_no))
    if round_limits is None:
        raise PositionLimitError(f"No shared position limits configured for round {round_no}.")
    return normalize_position_limits(round_limits)


def get_position_limits_for_products(round_no: int, products: Iterable[str]) -> Dict[str, int]:
    round_limits = get_round_position_limits(round_no)
    requested_products = sorted({str(product) for product in products})
    missing_products = [product for product in requested_products if product not in round_limits]
    if missing_products:
        joined = ", ".join(missing_products)
        raise PositionLimitError(
            f"Shared position limits for round {round_no} are missing products: {joined}."
        )
    return {product: round_limits[product] for product in requested_products}


def _trader_limit_candidates(trader: Any) -> Dict[str, Dict[str, int]]:
    candidates: Dict[str, Dict[str, int]] = {}

    direct_limits = getattr(trader, "POSITION_LIMITS", None)
    if isinstance(direct_limits, Mapping):
        candidates["Trader.POSITION_LIMITS"] = normalize_position_limits(direct_limits)

    params = getattr(trader, "params", None)
    if isinstance(params, Mapping):
        params_limits = params.get("POSITION_LIMITS")
        if isinstance(params_limits, Mapping):
            candidates["Trader.params['POSITION_LIMITS']"] = normalize_position_limits(params_limits)

    return candidates


def validate_trader_position_limits(trader: Any, expected_limits: Mapping[str, Any]) -> Dict[str, int]:
    normalized_expected = normalize_position_limits(expected_limits)
    candidates = _trader_limit_candidates(trader)

    if not candidates:
        raise PositionLimitError(
            "Trader must declare bot position limits via POSITION_LIMITS or params['POSITION_LIMITS']."
        )

    mismatches = [
        f"{source}={candidate}"
        for source, candidate in sorted(candidates.items())
        if candidate != normalized_expected
    ]

    if mismatches:
        joined = "; ".join(mismatches)
        raise PositionLimitError(
            "Bot-declared position limits do not match the shared schema limits. "
            f"expected={normalized_expected}; found {joined}"
        )

    return dict(normalized_expected)
