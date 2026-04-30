from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import json
import math


class Trader:
    """
    UV-Visors baseline strategy only.

    Market-structure hypothesis:
        UV_VISOR_i(t) = common UV family value
                      + stable color premium_i
                      + temporary deviation_i(t)

    Signal:
        family_mid_i = average(mid_price of the other four UV-Visors)
        premium_i = mid_i - family_mid_i
        z_i = (premium_i - historical_center_i) / historical_scale_i

    Rule:
        z_i > ENTRY_Z   -> visor is expensive versus family -> target short
        z_i < -ENTRY_Z  -> visor is cheap versus family     -> target long

    Exit:
        Long exits when z_i >= -EXIT_Z
        Short exits when z_i <= +EXIT_Z

    This is a baseline, not optimized.
    """

    UV_PRODUCTS = [
        "UV_VISOR_YELLOW",
        "UV_VISOR_AMBER",
        "UV_VISOR_ORANGE",
        "UV_VISOR_RED",
        "UV_VISOR_MAGENTA",
    ]

    POSITION_LIMITS = {
        "GALAXY_SOUNDS_DARK_MATTER": 10,
        "GALAXY_SOUNDS_BLACK_HOLES": 10,
        "GALAXY_SOUNDS_PLANETARY_RINGS": 10,
        "GALAXY_SOUNDS_SOLAR_WINDS": 10,
        "GALAXY_SOUNDS_SOLAR_FLAMES": 10,
        "SLEEP_POD_SUEDE": 10,
        "SLEEP_POD_LAMB_WOOL": 10,
        "SLEEP_POD_POLYESTER": 10,
        "SLEEP_POD_NYLON": 10,
        "SLEEP_POD_COTTON": 10,
        "MICROCHIP_CIRCLE": 10,
        "MICROCHIP_OVAL": 10,
        "MICROCHIP_SQUARE": 10,
        "MICROCHIP_RECTANGLE": 10,
        "MICROCHIP_TRIANGLE": 10,
        "PEBBLES_XS": 10,
        "PEBBLES_S": 10,
        "PEBBLES_M": 10,
        "PEBBLES_L": 10,
        "PEBBLES_XL": 10,
        "ROBOT_VACUUMING": 10,
        "ROBOT_MOPPING": 10,
        "ROBOT_DISHES": 10,
        "ROBOT_LAUNDRY": 10,
        "ROBOT_IRONING": 10,
        "UV_VISOR_YELLOW": 10,
        "UV_VISOR_AMBER": 10,
        "UV_VISOR_ORANGE": 10,
        "UV_VISOR_RED": 10,
        "UV_VISOR_MAGENTA": 10,
        "TRANSLATOR_SPACE_GRAY": 10,
        "TRANSLATOR_ASTRO_BLACK": 10,
        "TRANSLATOR_ECLIPSE_CHARCOAL": 10,
        "TRANSLATOR_GRAPHITE_MIST": 10,
        "TRANSLATOR_VOID_BLUE": 10,
        "PANEL_1X2": 10,
        "PANEL_2X2": 10,
        "PANEL_1X4": 10,
        "PANEL_2X4": 10,
        "PANEL_4X4": 10,
        "OXYGEN_SHAKE_MORNING_BREATH": 10,
        "OXYGEN_SHAKE_EVENING_BREATH": 10,
        "OXYGEN_SHAKE_MINT": 10,
        "OXYGEN_SHAKE_CHOCOLATE": 10,
        "OXYGEN_SHAKE_GARLIC": 10,
        "SNACKPACK_CHOCOLATE": 10,
        "SNACKPACK_VANILLA": 10,
        "SNACKPACK_PISTACHIO": 10,
        "SNACKPACK_STRAWBERRY": 10,
        "SNACKPACK_RASPBERRY": 10,
    }

    POSITION_LIMIT = 10

    # Baseline parameters.
    ENTRY_Z = 2.0
    EXIT_Z = 0.25
    TARGET_POSITION = 10

    # Historical premium centers/scales fit on Round 5 train days 2 and 3 only.
    # premium_i = mid_i - average(mid of other four UV products)
    PREMIUM_CENTER = {
        "UV_VISOR_YELLOW": 1042.0806,
        "UV_VISOR_AMBER": -2301.1239625,
        "UV_VISOR_ORANGE": -50.48430625,
        "UV_VISOR_RED": 543.64894375,
        "UV_VISOR_MAGENTA": 765.878725,
    }

    PREMIUM_SCALE = {
        "UV_VISOR_YELLOW": 642.1285231247231,
        "UV_VISOR_AMBER": 1135.4802404361203,
        "UV_VISOR_ORANGE": 487.4823058821365,
        "UV_VISOR_RED": 388.9204329512805,
        "UV_VISOR_MAGENTA": 649.3152381151118,
    }

    # Keep False for competition submission unless debugging.
    ENABLE_PRINTS = False

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {}
        conversions = 0

        diagnostics = {
            "strategy": "uv_family_premium_baseline",
            "timestamp": state.timestamp,
            "z": {},
            "premium": {},
            "target": {},
            "orders": {},
        }

        # ------------------------------------------------------------
        # 1. Read current mids from visible order books
        # ------------------------------------------------------------

        mids = {}

        for product in self.UV_PRODUCTS:
            if product not in state.order_depths:
                continue

            order_depth = state.order_depths[product]
            best_bid, best_ask = self.get_best_bid_ask(order_depth)

            if best_bid is None or best_ask is None:
                continue

            mids[product] = (best_bid + best_ask) / 2.0

        # Need all five mids for the leave-one-out family signal.
        if len(mids) < len(self.UV_PRODUCTS):
            traderData = self.encode_trader_data(diagnostics)
            return result, conversions, traderData

        # ------------------------------------------------------------
        # 2. Compute premium z-score for each UV-Visor
        # ------------------------------------------------------------

        z_scores = {}
        premiums = {}

        for product in self.UV_PRODUCTS:
            other_products = [p for p in self.UV_PRODUCTS if p != product]
            family_mid = sum(mids[p] for p in other_products) / len(other_products)

            premium = mids[product] - family_mid
            center = self.PREMIUM_CENTER[product]
            scale = self.PREMIUM_SCALE[product]

            if scale <= 0:
                continue

            z = (premium - center) / scale

            premiums[product] = premium
            z_scores[product] = z

            diagnostics["premium"][product] = round(premium, 4)
            diagnostics["z"][product] = round(z, 4)

        # ------------------------------------------------------------
        # 3. Decide target position per product
        # ------------------------------------------------------------

        targets = {}

        for product in self.UV_PRODUCTS:
            if product not in z_scores:
                continue

            z = z_scores[product]
            current_position = state.position.get(product, 0)

            target_position = current_position

            # Entry / reversal logic.
            if z >= self.ENTRY_Z:
                # Product is expensive versus UV family.
                target_position = -self.TARGET_POSITION

            elif z <= -self.ENTRY_Z:
                # Product is cheap versus UV family.
                target_position = self.TARGET_POSITION

            else:
                # Exit / flattening logic.
                if current_position > 0 and z >= -self.EXIT_Z:
                    target_position = 0

                elif current_position < 0 and z <= self.EXIT_Z:
                    target_position = 0

            # Hard clamp target to position limits.
            target_position = max(-self.POSITION_LIMIT, min(self.POSITION_LIMIT, target_position))
            targets[product] = target_position
            diagnostics["target"][product] = target_position

        # ------------------------------------------------------------
        # 4. Generate aggressive best-level orders
        # ------------------------------------------------------------

        for product, target_position in targets.items():
            if product not in state.order_depths:
                continue

            order_depth = state.order_depths[product]
            current_position = state.position.get(product, 0)
            desired_delta = target_position - current_position

            orders: List[Order] = []

            if desired_delta > 0:
                # Need to buy.
                buy_orders = self.buy_to_target(
                    product=product,
                    order_depth=order_depth,
                    desired_buy_qty=desired_delta,
                    current_position=current_position,
                )
                orders.extend(buy_orders)

            elif desired_delta < 0:
                # Need to sell.
                sell_orders = self.sell_to_target(
                    product=product,
                    order_depth=order_depth,
                    desired_sell_qty=-desired_delta,
                    current_position=current_position,
                )
                orders.extend(sell_orders)

            if orders:
                result[product] = orders
                diagnostics["orders"][product] = [
                    {"price": order.price, "quantity": order.quantity}
                    for order in orders
                ]

        if self.ENABLE_PRINTS:
            print(json.dumps({"UV_DIAG": diagnostics}, separators=(",", ":")))

        traderData = self.encode_trader_data(diagnostics)
        return result, conversions, traderData

    # ============================================================
    # Helpers
    # ============================================================

    def get_best_bid_ask(self, order_depth: OrderDepth):
        best_bid = None
        best_ask = None

        if len(order_depth.buy_orders) > 0:
            best_bid = max(order_depth.buy_orders.keys())

        if len(order_depth.sell_orders) > 0:
            best_ask = min(order_depth.sell_orders.keys())

        return best_bid, best_ask

    def buy_to_target(
        self,
        product: str,
        order_depth: OrderDepth,
        desired_buy_qty: int,
        current_position: int,
    ) -> List[Order]:
        """
        Buy at the best ask, capped by:
        1. desired quantity,
        2. visible best ask quantity,
        3. remaining room before position limit.
        """

        orders: List[Order] = []

        if desired_buy_qty <= 0:
            return orders

        if len(order_depth.sell_orders) == 0:
            return orders

        max_allowed_buy = self.POSITION_LIMIT - current_position
        if max_allowed_buy <= 0:
            return orders

        best_ask = min(order_depth.sell_orders.keys())

        # In Prosperity data/order_depths, sell order quantities are negative.
        visible_ask_qty = -order_depth.sell_orders[best_ask]

        buy_qty = min(desired_buy_qty, visible_ask_qty, max_allowed_buy)

        if buy_qty > 0:
            orders.append(Order(product, int(best_ask), int(buy_qty)))

        return orders

    def sell_to_target(
        self,
        product: str,
        order_depth: OrderDepth,
        desired_sell_qty: int,
        current_position: int,
    ) -> List[Order]:
        """
        Sell at the best bid, capped by:
        1. desired quantity,
        2. visible best bid quantity,
        3. remaining room before short position limit.
        """

        orders: List[Order] = []

        if desired_sell_qty <= 0:
            return orders

        if len(order_depth.buy_orders) == 0:
            return orders

        max_allowed_sell = self.POSITION_LIMIT + current_position
        if max_allowed_sell <= 0:
            return orders

        best_bid = max(order_depth.buy_orders.keys())

        # In Prosperity data/order_depths, buy order quantities are positive.
        visible_bid_qty = order_depth.buy_orders[best_bid]

        sell_qty = min(desired_sell_qty, visible_bid_qty, max_allowed_sell)

        if sell_qty > 0:
            orders.append(Order(product, int(best_bid), -int(sell_qty)))

        return orders

    def encode_trader_data(self, diagnostics: dict) -> str:
        """
        traderData is not required for this baseline strategy,
        but we store small diagnostics so logs/backtests are easier to inspect.
        Keep this compact to avoid traderData size issues.
        """

        compact = {
            "uv_z": diagnostics.get("z", {}),
            "uv_target": diagnostics.get("target", {}),
        }

        try:
            return json.dumps(compact, separators=(",", ":"))
        except Exception:
            return ""
