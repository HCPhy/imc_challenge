from __future__ import annotations

from portfolio_base import PortfolioEwmResidualTrader


class Trader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "SLEEP_POD_SUEDE",
        "SLEEP_POD_LAMB_WOOL",
        "SLEEP_POD_POLYESTER",
        "SLEEP_POD_NYLON",
        "SLEEP_POD_COTTON",
    )

    EWM_SPAN = 300
    TAKER_EDGE = 200.0
    TAKER_SIZE = 5
    RESIDUAL_ENTRY_Z = 1.25
    RESIDUAL_TARGET_SCALE = 2.0
    RESIDUAL_DEVIATION_LIMIT = 8.0

    SLOW_ENTRY_Z = 1.6
    SLOW_TARGET_POSITION = 10
    SLOW_CENTER = {
        "SLEEP_POD_SUEDE": 479.78821875,
        "SLEEP_POD_LAMB_WOOL": -88.2786875,
        "SLEEP_POD_POLYESTER": 828.56465625,
        "SLEEP_POD_NYLON": -1656.78003125,
        "SLEEP_POD_COTTON": 436.70584375,
    }
    SLOW_SCALE = {
        "SLEEP_POD_SUEDE": 674.5247064463205,
        "SLEEP_POD_LAMB_WOOL": 666.9839531196311,
        "SLEEP_POD_POLYESTER": 568.5091562641396,
        "SLEEP_POD_NYLON": 618.2493431440164,
        "SLEEP_POD_COTTON": 330.07110069565556,
    }

    def __init__(self):
        super().__init__()
        self.slow_targets = {}

    def run(self, state):
        self.slow_targets = self._slow_family_targets(state.order_depths)
        return super().run(state)

    def _guard_allows(self, *, product, delta, positions, target_positions):
        if not super()._guard_allows(
            product=product,
            delta=delta,
            positions=positions,
            target_positions=target_positions,
        ):
            return False

        target = self.slow_targets.get(product)
        if target is None:
            return True

        current_position = int(positions.get(product, 0))
        if target == current_position:
            return True

        next_position = current_position + int(delta)
        return abs(next_position - target) <= abs(current_position - target)

    def _slow_family_targets(self, order_depths):
        quotes = self._quotes(order_depths)
        if len(quotes) != len(self.PRODUCTS):
            return {}

        mids = {product: float(quote[4]) for product, quote in quotes.items()}
        targets = {}
        for product in self.PRODUCTS:
            other_mids = [
                mid
                for other_product, mid in mids.items()
                if other_product != product
            ]
            if len(other_mids) != len(self.PRODUCTS) - 1:
                continue
            family_mid = sum(other_mids) / len(other_mids)
            premium = mids[product] - family_mid
            z_score = (premium - self.SLOW_CENTER[product]) / self.SLOW_SCALE[product]
            if z_score >= float(self.SLOW_ENTRY_Z):
                targets[product] = -int(self.SLOW_TARGET_POSITION)
            elif z_score <= -float(self.SLOW_ENTRY_Z):
                targets[product] = int(self.SLOW_TARGET_POSITION)
        return targets
