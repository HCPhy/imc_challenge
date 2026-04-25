from hydro_smooth_inventory_mm import Trader as BaseTrader


class Trader(BaseTrader):
    # Empirical HYDR CDF from round 3 days 0 and 1 only. The target inventory is
    # a continuous function of historical rarity instead of a hand-picked branch.
    HYDR_CDF_PROBS = (
        0.000,
        0.005,
        0.010,
        0.020,
        0.030,
        0.050,
        0.075,
        0.100,
        0.150,
        0.200,
        0.250,
        0.300,
        0.350,
        0.400,
        0.450,
        0.500,
        0.550,
        0.600,
        0.650,
        0.700,
        0.750,
        0.800,
        0.850,
        0.900,
        0.925,
        0.950,
        0.970,
        0.980,
        0.990,
        0.995,
        1.000,
    )
    HYDR_CDF_PRICES = (
        9908.5,
        9922.0,
        9926.5,
        9933.0,
        9937.0,
        9942.0,
        9946.0,
        9949.0,
        9955.0,
        9960.0,
        9966.0,
        9971.0,
        9977.0,
        9982.0,
        9989.0,
        9994.0,
        9999.0,
        10002.0,
        10006.0,
        10009.0,
        10013.0,
        10017.0,
        10024.0,
        10032.0,
        10038.0,
        10046.0,
        10055.0,
        10062.0,
        10068.0,
        10072.0,
        10079.0,
    )

    HYDR_QUOTE_WIDTH = 8.0
    HYDR_TARGET_SKEW = 0.06
    HYDR_CDF_TARGET_SCALE = 320
    HYDR_CDF_TAIL_LOW_PROB = 0.05
    HYDR_CDF_TAIL_HIGH_PROB = 0.95

    def _linear_hydr_target(self, mid: float) -> int:
        cdf = self._hydr_cdf(mid)
        target = -float(self.HYDR_CDF_TARGET_SCALE) * (2.0 * cdf - 1.0)
        return int(round(target))

    def _is_hydr_tail(self, mid: float) -> bool:
        cdf = self._hydr_cdf(mid)
        return cdf <= float(self.HYDR_CDF_TAIL_LOW_PROB) or cdf >= float(self.HYDR_CDF_TAIL_HIGH_PROB)

    def _hydr_cdf(self, mid: float) -> float:
        prices = self.HYDR_CDF_PRICES
        probs = self.HYDR_CDF_PROBS

        if mid <= prices[0]:
            return float(probs[0])
        if mid >= prices[-1]:
            return float(probs[-1])

        for i in range(1, len(prices)):
            right_price = float(prices[i])
            if mid > right_price:
                continue

            left_price = float(prices[i - 1])
            left_prob = float(probs[i - 1])
            right_prob = float(probs[i])

            if right_price == left_price:
                return right_prob

            weight = (mid - left_price) / (right_price - left_price)
            return left_prob + weight * (right_prob - left_prob)

        return float(probs[-1])
