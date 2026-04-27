
from datamodel import Order, TradingState
from typing import Dict, List, Any, Optional
import json


class Trader:
    """
    VEV_6000 / VEV_6500 tail-voucher zero-bid strategies.

    Evidence base:
    - VEV_6000 and VEV_6500 quotes are historically pinned at bid=0, ask=1.
    - Every observed market trade in these products occurs at price 0.
    - The two products trade at identical timestamps with small sizes, suggesting
      repeated zero-price seller flow rather than normal option price discovery.

    Hard rules used by all modes:
    - Never buy at ask=1.
    - Never sell/short at bid=0.
    - Only post passive BUY orders at price 0.
    - Respect the Prosperity voucher position limit of 300 per voucher.

    Strategy modes:
    1. "probe"    : conservative fill-mechanics test.
    2. "adaptive" : probe first, then scale after own zero-price fills confirm executability.
    3. "priority" : prioritize VEV_6000 capacity; keep VEV_6500 smaller unless Velvetfruit rallies.

    To use the mode-switch file, edit STRATEGY_MODE below.
    The separate generated files already set STRATEGY_MODE for you.
    """

    # EDIT THIS IN THE mode-switch file ONLY.
    STRATEGY_MODE = "adaptive"  # "probe", "adaptive", or "priority"

    PRODUCTS = ("VEV_6000", "VEV_6500")
    UNDERLYING = "VELVETFRUIT_EXTRACT"

    # IMPORTANT: local backtester validates this against the full Round 3 schema.
    # The bot only trades PRODUCTS above, but the declared schema must be complete.
    POSITION_LIMITS: Dict[str, int] = {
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
    }

    # Strategy 1: conservative zero-bid probe.
    PROBE_CAPS: Dict[str, int] = {
        "VEV_6000": 50,
        "VEV_6500": 50,
    }
    PROBE_CLIPS: Dict[str, int] = {
        "VEV_6000": 2,
        "VEV_6500": 2,
    }

    # Strategy 2: self-scaling collector.
    ADAPTIVE_CAPS: Dict[str, int] = {
        "VEV_6000": 400,
        "VEV_6500": 350,
    }
    ADAPTIVE_PROBE_CLIPS: Dict[str, int] = {
        "VEV_6000": 2,
        "VEV_6500": 2,
    }
    ADAPTIVE_CONFIRMED_CLIPS: Dict[str, int] = {
        "VEV_6000": 6,
        "VEV_6500": 6,
    }
    CONFIRM_AFTER_FILLS = 1

    # Strategy 3: priority-weighted collector.
    PRIORITY_BASE_CAPS: Dict[str, int] = {
        "VEV_6000": 300,
        "VEV_6500": 100,
    }
    PRIORITY_CLIPS: Dict[str, int] = {
        "VEV_6000": 6,
        "VEV_6500": 3,
    }
    # Optional cap expansion for VEV_6500 if the underlying rallies closer to tail strikes.
    # This is risk-budgeting, not a forecast signal.
    VEV6500_CAP_IF_VF_GT_5400 = 200
    VEV6500_CAP_IF_VF_GT_5600 = 300

    # Absolute safety guard: no one order larger than this even if params are edited.
    MAX_ORDER_CLIP = 10

    # Print compact diagnostics every N timestamps. Set 0 to disable stdout logs.
    LOG_EVERY = 1000

    @staticmethod
    def _empty_product_stats() -> Dict[str, Any]:
        return {
            "fills": 0,
            "filled_qty": 0,
            "attempts": 0,
            "attempted_qty": 0,
            "last_fill_ts": None,
            "last_mode": None,
            "last_order_qty": 0,
            "last_cap": 0,
            "last_clip": 0,
        }

    def _load_trader_data(self, trader_data: str) -> Dict[str, Any]:
        data: Dict[str, Any] = {}
        if trader_data:
            try:
                decoded = json.loads(trader_data)
                if isinstance(decoded, dict):
                    data = decoded
            except Exception:
                data = {}

        # Keep state separated by strategy mode so switching modes does not reuse stale stats.
        expected_key = "vev_tail_zero_bid_" + self.STRATEGY_MODE
        if data.get("strategy") != expected_key:
            data = {
                "strategy": expected_key,
                "mode": self.STRATEGY_MODE,
                "products": {},
                "last_vf_mid": None,
                "errors": 0,
            }

        products = data.setdefault("products", {})
        for product in self.PRODUCTS:
            stats = products.setdefault(product, self._empty_product_stats())
            for k, v in self._empty_product_stats().items():
                stats.setdefault(k, v)

        return data

    def _update_own_fill_stats(self, state: TradingState, data: Dict[str, Any]) -> None:
        """Update fill diagnostics from own_trades since previous TradingState."""
        for product in self.PRODUCTS:
            stats = data["products"][product]
            for trade in state.own_trades.get(product, []):
                price = getattr(trade, "price", None)
                qty = abs(int(getattr(trade, "quantity", 0)))

                # This bot only submits buys at 0. In own_trades, a price-0 trade is a
                # successful free-long fill for our purposes. Buyer/seller fields can vary
                # across local tools, so price and quantity are the robust checks.
                if price == 0 and qty > 0:
                    stats["fills"] = int(stats.get("fills", 0)) + 1
                    stats["filled_qty"] = int(stats.get("filled_qty", 0)) + qty
                    stats["last_fill_ts"] = int(state.timestamp)

    def _get_underlying_mid(self, state: TradingState) -> Optional[float]:
        """Best-bid/best-ask midpoint for Velvetfruit, used only by priority mode."""
        depth = state.order_depths.get(self.UNDERLYING)
        if depth is None:
            return None
        try:
            if not depth.buy_orders or not depth.sell_orders:
                return None
            best_bid = max(depth.buy_orders.keys())
            best_ask = min(depth.sell_orders.keys())
            return (float(best_bid) + float(best_ask)) / 2.0
        except Exception:
            return None

    def _mode_params(self, product: str, stats: Dict[str, Any], vf_mid: Optional[float]) -> tuple[int, int, str]:
        """Return (internal_cap, order_clip, submode_label)."""
        mode = self.STRATEGY_MODE

        if mode == "probe":
            cap = self.PROBE_CAPS[product]
            clip = self.PROBE_CLIPS[product]
            submode = "probe_fixed"

        elif mode == "adaptive":
            cap = self.ADAPTIVE_CAPS[product]
            if int(stats.get("fills", 0)) >= self.CONFIRM_AFTER_FILLS:
                clip = self.ADAPTIVE_CONFIRMED_CLIPS[product]
                submode = "confirmed"
            else:
                clip = self.ADAPTIVE_PROBE_CLIPS[product]
                submode = "probe_until_fill"

        elif mode == "priority":
            cap = self.PRIORITY_BASE_CAPS[product]
            if product == "VEV_6500" and vf_mid is not None:
                if vf_mid > 5600:
                    cap = self.VEV6500_CAP_IF_VF_GT_5600
                elif vf_mid > 5400:
                    cap = self.VEV6500_CAP_IF_VF_GT_5400
            clip = self.PRIORITY_CLIPS[product]
            submode = "priority_6000" if product == "VEV_6000" else "priority_6500"

        else:
            # Unknown mode: fail safe by sending no orders.
            cap = 0
            clip = 0
            submode = "disabled_unknown_mode"

        clip = min(int(clip), int(self.MAX_ORDER_CLIP))
        cap = min(int(cap), int(self.POSITION_LIMITS[product]))
        return cap, clip, submode

    def _build_zero_bid_order(
        self,
        state: TradingState,
        product: str,
        stats: Dict[str, Any],
        internal_cap: int,
        clip: int,
        submode: str,
    ) -> List[Order]:
        """Create at most one guarded passive buy order at price 0."""
        orders: List[Order] = []
        stats["last_mode"] = submode
        stats["last_cap"] = int(internal_cap)
        stats["last_clip"] = int(clip)

        if product not in state.order_depths:
            stats["last_order_qty"] = 0
            return orders

        position = int(state.position.get(product, 0))
        exchange_limit = int(self.POSITION_LIMITS[product])

        # Long-position guards. If accidental short inventory exists, this allows buying
        # back toward the internal cap while still respecting the exchange limit.
        remaining_exchange_buy = max(0, exchange_limit - position)
        remaining_internal_buy = max(0, int(internal_cap) - position)
        qty = min(int(clip), remaining_exchange_buy, remaining_internal_buy)

        if qty > 0:
            orders.append(Order(product, 0, int(qty)))
            stats["attempts"] = int(stats.get("attempts", 0)) + 1
            stats["attempted_qty"] = int(stats.get("attempted_qty", 0)) + int(qty)
            stats["last_order_qty"] = int(qty)
        else:
            stats["last_order_qty"] = 0

        return orders

    def run(self, state: TradingState):
        data = self._load_trader_data(state.traderData)
        self._update_own_fill_stats(state, data)

        vf_mid = self._get_underlying_mid(state)
        data["last_vf_mid"] = vf_mid

        result: Dict[str, List[Order]] = {}
        for product in self.PRODUCTS:
            stats = data["products"][product]
            cap, clip, submode = self._mode_params(product, stats, vf_mid)
            result[product] = self._build_zero_bid_order(
                state=state,
                product=product,
                stats=stats,
                internal_cap=cap,
                clip=clip,
                submode=submode,
            )

        if self.LOG_EVERY and state.timestamp % self.LOG_EVERY == 0:
            try:
                diag = {
                    "TAIL_ZERO_BID": {
                        "ts": state.timestamp,
                        "mode": self.STRATEGY_MODE,
                        "vf_mid": vf_mid,
                        "pos": {p: state.position.get(p, 0) for p in self.PRODUCTS},
                        "stats": data["products"],
                    }
                }
                print(json.dumps(diag, separators=(",", ":")))
            except Exception:
                pass

        trader_data = json.dumps(data, separators=(",", ":"))
        conversions = 0
        return result, conversions, trader_data
