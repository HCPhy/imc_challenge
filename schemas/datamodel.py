from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


Symbol = str
UserId = str
Time = int
Product = str
Position = int
ObservationValue = int


@dataclass
class Order:
    symbol: Symbol
    price: int
    quantity: int


@dataclass
class Trade:
    symbol: Symbol
    price: int
    quantity: int
    buyer: Optional[UserId] = None
    seller: Optional[UserId] = None
    timestamp: int = 0


@dataclass
class OrderDepth:
    buy_orders: Dict[int, int] = field(default_factory=dict)
    sell_orders: Dict[int, int] = field(default_factory=dict)

    # price - > qty


@dataclass
class TradingState:
    traderData: str 
    #  json
    timestamp: Time
    listings: Dict = field(default_factory=dict)
    order_depths: Dict[Symbol, OrderDepth] = field(default_factory=dict)
    own_trades: Dict[Symbol, List[Trade]] = field(default_factory=dict)
    market_trades: Dict[Symbol, List[Trade]] = field(default_factory=dict)
    position: Dict[Product, Position] = field(default_factory=dict)
    observations: Dict = field(default_factory=dict)


# backtester
#   data -> trading state

#   trader class
#       function run(state) -> orders


#    order match (how much order is succ. )