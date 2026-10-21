"""Deterministic simulated broker: MOO orders fill at the open with slippage + commission."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time

from aqp.core.errors import BrokerError
from aqp.core.schemas import AccountSnapshot, Fill, Order, Position, Side


@dataclass
class _SimOrder:
    order: Order
    broker_id: str
    open: bool = True


class SimBroker:
    name = "sim"

    def __init__(
        self, initial_cash: float, commission_bps: float = 1.0, slippage_bps: float = 5.0
    ) -> None:
        self.cash = float(initial_cash)
        self.commission_bps = commission_bps
        self.slippage_bps = slippage_bps
        self.trading_date: date | None = None
        self._open_prices: dict[str, float] = {}
        self._last_prices: dict[str, float] = {}
        self._orders: dict[str, _SimOrder] = {}  # by order.id (insertion ordered)
        self._by_broker_id: dict[str, str] = {}
        self._positions: dict[str, tuple[int, float]] = {}  # symbol -> (qty, avg_cost)
        self._pending_fills: list[Fill] = []

    # ------------------------------------------------------------------ market
    def set_market(self, trading_date: date, open_prices: Mapping[str, float]) -> None:
        self.trading_date = trading_date
        self._open_prices = {k: float(v) for k, v in open_prices.items()}
        self._last_prices.update(self._open_prices)

    def process(self) -> list[Fill]:
        """Fill every open order whose symbol has an open price; returns the new fills."""
        if self.trading_date is None:
            return []
        at = datetime.combine(self.trading_date, time(14, 30), tzinfo=UTC)
        new: list[Fill] = []
        for so in self._orders.values():
            if not so.open:
                continue
            o = so.order
            px = self._open_prices.get(o.symbol)
            if px is None or px <= 0:
                continue
            slip = self.slippage_bps / 1e4
            fill_px = px * (1 + slip) if o.side == Side.BUY else px * (1 - slip)
            commission = o.quantity * fill_px * self.commission_bps / 1e4
            sign = 1 if o.side == Side.BUY else -1
            self.cash -= sign * o.quantity * fill_px + commission
            self._apply_position(o.symbol, sign * o.quantity, fill_px)
            so.open = False
            fill = Fill(
                id=f"fill_{o.id}",
                order_id=o.id,
                symbol=o.symbol,
                side=o.side,
                quantity=o.quantity,
                price=fill_px,
                fees=commission,
                at=at,
            )
            new.append(fill)
        self._pending_fills.extend(new)
        return new

    def _apply_position(self, symbol: str, signed_qty: int, price: float) -> None:
        qty, avg = self._positions.get(symbol, (0, 0.0))
        new_qty = qty + signed_qty
        if new_qty == 0:
            self._positions.pop(symbol, None)
            return
        if qty == 0 or (qty > 0) == (signed_qty > 0):  # opening / adding
            avg = (abs(qty) * avg + abs(signed_qty) * price) / abs(new_qty)
        elif (new_qty > 0) != (qty > 0):  # flipped through zero: new basis is the fill price
            avg = price
        self._positions[symbol] = (new_qty, avg)

    # ------------------------------------------------------------ state (persistence)
    def load_state(self, cash: float, positions: Mapping[str, tuple[int, float]]) -> None:
        """Replace cash and positions (used by brokers that persist the account)."""
        self.cash = float(cash)
        self._positions = {k: (int(q), float(a)) for k, (q, a) in positions.items() if q != 0}

    def export_state(self) -> tuple[float, dict[str, tuple[int, float]]]:
        return self.cash, dict(self._positions)

    # ---------------------------------------------------------- Broker protocol
    def submit(self, order: Order) -> str:
        existing = self._orders.get(order.id)
        if existing is not None:
            return existing.broker_id
        broker_id = f"sim_{order.id}"
        self._orders[order.id] = _SimOrder(order=order.model_copy(), broker_id=broker_id)
        self._by_broker_id[broker_id] = order.id
        return broker_id

    def cancel(self, broker_order_id: str) -> None:
        oid = self._by_broker_id.get(broker_order_id)
        if oid is None:
            raise BrokerError(f"unknown broker order {broker_order_id}")
        so = self._orders[oid]
        if not so.open:
            raise BrokerError(f"order {broker_order_id} is not open")
        so.open = False

    def poll_fills(self) -> list[Fill]:
        self.process()
        out, self._pending_fills = self._pending_fills, []
        return out

    def account(self) -> AccountSnapshot:
        positions: dict[str, Position] = {}
        equity = self.cash
        for sym, (qty, avg) in sorted(self._positions.items()):
            px = self._last_prices.get(sym)
            positions[sym] = Position(symbol=sym, quantity=qty, avg_cost=avg, market_price=px)
            equity += qty * (px if px is not None else avg)
        return AccountSnapshot(
            as_of=datetime.combine(self.trading_date, time(0), tzinfo=UTC)
            if self.trading_date
            else datetime(1970, 1, 1, tzinfo=UTC),
            cash=self.cash,
            equity=equity,
            positions=positions,
            broker=self.name,
            trading_date=self.trading_date,
        )
