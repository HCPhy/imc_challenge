import math

from hydro_smooth_inventory_mm import Trader as BaseTrader


class Trader(BaseTrader):
    # Parametric version of the CDF inventory curve:
    # target = -scale * erf((mid - center) / width), clipped by the base trader.
    HYDR_QUOTE_WIDTH = 7.0
    HYDR_TARGET_SKEW = 0.04

    HYDR_ERF_CENTER = 9997.0
    HYDR_ERF_WIDTH = 32.0
    HYDR_ERF_TARGET_SCALE = 400
    HYDR_ERF_TAIL_ABS = 0.90

    def _linear_hydr_target(self, mid: float) -> int:
        erf_value = self._hydr_erf_value(mid)
        target = -float(self.HYDR_ERF_TARGET_SCALE) * erf_value
        return int(round(target))

    def _is_hydr_tail(self, mid: float) -> bool:
        return abs(self._hydr_erf_value(mid)) >= float(self.HYDR_ERF_TAIL_ABS)

    def _hydr_erf_value(self, mid: float) -> float:
        width = max(1e-9, float(self.HYDR_ERF_WIDTH))
        z = (mid - float(self.HYDR_ERF_CENTER)) / width
        return math.erf(z)
