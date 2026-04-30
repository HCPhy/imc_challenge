from __future__ import annotations

from portfolio_base import PortfolioEwmResidualTrader


class Trader(PortfolioEwmResidualTrader):
    PRODUCTS = (
        "PANEL_1X2",
        "PANEL_2X2",
        "PANEL_1X4",
        "PANEL_2X4",
        "PANEL_4X4",
    )

    EWM_SPAN = 50
    TAKER_EDGE = 80.0
    TAKER_SIZE = 2
    RESIDUAL_ENTRY_Z = 1.5
    RESIDUAL_TARGET_SCALE = 3.0
    RESIDUAL_DEVIATION_LIMIT = 6.0

    SLOW_ENTRY_Z = 2.0
    SLOW_TARGET_POSITION = 10
    SLOW_CENTER = {
        "PANEL_1X2": -1385.92726875,
        "PANEL_2X2": 152.46366875,
        "PANEL_1X4": -46.91126875,
        "PANEL_2X4": 1369.03329375,
        "PANEL_4X4": -88.658425,
    }
    SLOW_SCALE = {
        "PANEL_1X2": 790.702853295585,
        "PANEL_2X2": 622.1175694144199,
        "PANEL_1X4": 850.14825557257,
        "PANEL_2X4": 717.7696717133449,
        "PANEL_4X4": 468.53933224442494,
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
