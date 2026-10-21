"""Persistent local paper broker: a simulated account that survives between CLI runs.

The in-memory ``SimBroker`` is fine for tests and the synthetic demo, but a daily local
deployment runs ``aqp orders submit`` and ``aqp orders reconcile`` as separate processes, so
its account, positions and queued orders vanish between them. This broker keeps the same
fill arithmetic (it reuses ``SimBroker``) and stores cash, positions, orders and fills in
the platform database. Fills come from real stored market data:

* An order is a market-on-open order for the next session whose open is still in the
  future at submission time (New York clock): submitted before 09:30 ET on day ``D`` it is
  eligible for ``D``'s open, otherwise for the next calendar day's. It fills at the open of
  the first stored bar on or after that date, adjusted for slippage and commission, as soon
  as that bar has been ingested (so the daily ingest + reconcile is what advances the
  account). An order is therefore never given a price its approver could already have seen.
* An order whose symbol has no bar yet stays open; one that never gets a bar (delisted)
  stays open until cancelled. Surfacing those is the operator's job (``orders show``).

Single-writer: run one process at a time (the daily scheduled task is that process).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import JSON, DateTime, Engine, Float, Integer, String, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from aqp.core.db import Base
from aqp.core.errors import BrokerError
from aqp.core.schemas import AccountSnapshot, Fill, Order, Position
from aqp.execution.brokers.sim_broker import SimBroker

#: Fills newer than this are re-delivered on every poll. The OMS applies each fill id at most
#: once (``ExecutionStore.save_fill``), so re-delivery makes a crash between "broker
#: recorded the fill" and "OMS stored it" self-healing instead of losing the fill.
REDELIVERY_WINDOW = timedelta(days=7)
LOOKAHEAD_DAYS = 30
NY = ZoneInfo("America/New_York")
MARKET_OPEN = time(9, 30)


def eligible_from(now: datetime) -> date:
    """First calendar date whose open is still in the future at ``now`` (assumed NY time)."""
    local = now.astimezone(NY)
    return local.date() if local.time() < MARKET_OPEN else local.date() + timedelta(days=1)


class PriceLookup(Protocol):
    def first_open_after(
        self, symbols: Collection[str], after: date
    ) -> dict[str, tuple[date, float]]:
        """symbol -> (date, open) of its first bar strictly after ``after`` (if any)."""
        ...

    def last_close(self, symbols: Collection[str]) -> tuple[date | None, dict[str, float]]:
        """(latest bar date in the store, symbol -> most recent close)."""
        ...


class StorePriceLookup:
    """``PriceLookup`` backed by the Parquet price store."""

    def __init__(self, store: Any) -> None:
        self.store = store

    def first_open_after(
        self, symbols: Collection[str], after: date
    ) -> dict[str, tuple[date, float]]:
        if not symbols:
            return {}
        df = self.store.read_prices(sorted(symbols), after + timedelta(days=1),
                                    after + timedelta(days=LOOKAHEAD_DAYS))
        if df.empty:
            return {}
        df = df[df["open"].notna() & (df["open"] > 0)].sort_values("date")
        first = df.groupby("symbol", sort=False).head(1)
        return {str(r.symbol): (pd.Timestamp(r.date).date(), float(r.open))
                for r in first.itertuples()}

    def last_close(self, symbols: Collection[str]) -> tuple[date | None, dict[str, float]]:
        today = date.today()
        df = self.store.read_prices(sorted(symbols) if symbols else None,
                                    today - timedelta(days=14), today)
        if df.empty:
            return None, {}
        latest = pd.Timestamp(df["date"].max()).date()
        df = df[df["close"].notna()].sort_values("date")
        last = df.groupby("symbol", sort=False).tail(1)
        wanted = set(symbols)
        return latest, {str(r.symbol): float(r.close) for r in last.itertuples()
                        if not wanted or str(r.symbol) in wanted}


# ----------------------------------------------------------------------- tables
class PaperAccountRow(Base):
    __tablename__ = "paper_account"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    cash: Mapped[float] = mapped_column(Float)


class PaperPositionRow(Base):
    __tablename__ = "paper_positions"

    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    quantity: Mapped[int] = mapped_column(Integer)
    avg_cost: Mapped[float] = mapped_column(Float)


class PaperOrderRow(Base):
    __tablename__ = "paper_orders"

    order_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    broker_id: Mapped[str] = mapped_column(String(48))
    eligible_from: Mapped[datetime] = mapped_column(DateTime(timezone=False), index=True)
    status: Mapped[str] = mapped_column(String(12), index=True)  # open | filled | cancelled
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)


class PaperFillRow(Base):
    __tablename__ = "paper_fills"

    fill_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    order_id: Mapped[str] = mapped_column(String(40), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)


_TABLES = (PaperAccountRow, PaperPositionRow, PaperOrderRow, PaperFillRow)


class LocalPaperBroker:
    """Implements ``aqp.core.interfaces.Broker`` on top of the platform database."""

    name = "local_paper"

    def __init__(
        self,
        engine: Engine,
        prices: PriceLookup,
        initial_cash: float,
        *,
        commission_bps: float = 1.0,
        slippage_bps: float = 5.0,
        clock: Callable[[], datetime] = lambda: datetime.now(NY),
    ) -> None:
        self.engine = engine
        self.prices = prices
        self.initial_cash = float(initial_cash)
        self.commission_bps = commission_bps
        self.slippage_bps = slippage_bps
        self._clock = clock
        for t in _TABLES:
            t.__table__.create(engine, checkfirst=True)  # type: ignore[attr-defined]
        with Session(engine) as s:
            if s.get(PaperAccountRow, 1) is None:
                s.add(PaperAccountRow(id=1, cash=self.initial_cash))
                s.commit()

    # -------------------------------------------------------------- Broker protocol
    def submit(self, order: Order) -> str:
        with Session(self.engine) as s:
            row = s.get(PaperOrderRow, order.id)
            if row is not None:  # idempotent on order.id
                return row.broker_id
            broker_id = f"paper_{order.id}"
            s.add(PaperOrderRow(
                order_id=order.id, broker_id=broker_id,
                eligible_from=datetime.combine(eligible_from(self._clock()), datetime.min.time()),
                status="open", payload=order.model_dump(mode="json")))
            s.commit()
        return broker_id

    def cancel(self, broker_order_id: str) -> None:
        with Session(self.engine) as s:
            row = s.scalar(select(PaperOrderRow).where(PaperOrderRow.broker_id == broker_order_id))
            if row is None:
                raise BrokerError(f"unknown broker order {broker_order_id}")
            if row.status != "open":
                raise BrokerError(f"order {broker_order_id} is not open")
            row.status = "cancelled"
            s.commit()

    def poll_fills(self) -> list[Fill]:
        self._process_open_orders()
        cutoff = datetime.now(UTC) - REDELIVERY_WINDOW
        with Session(self.engine) as s:
            rows = s.scalars(select(PaperFillRow).where(PaperFillRow.created_at >= cutoff)
                             .order_by(PaperFillRow.created_at)).all()
            return [Fill.model_validate(r.payload) for r in rows]

    def account(self) -> AccountSnapshot:
        with Session(self.engine) as s:
            cash = float(s.get(PaperAccountRow, 1).cash)  # type: ignore[union-attr]
            held = {r.symbol: (r.quantity, r.avg_cost)
                    for r in s.scalars(select(PaperPositionRow))}
        latest, closes = self.prices.last_close(held.keys())
        positions: dict[str, Position] = {}
        equity = cash
        for sym, (qty, avg) in sorted(held.items()):
            px = closes.get(sym)
            positions[sym] = Position(symbol=sym, quantity=qty, avg_cost=avg, market_price=px)
            equity += qty * (px if px is not None else avg)
        as_of = datetime.combine(latest, datetime.min.time(), tzinfo=UTC) if latest else \
            datetime.now(UTC)
        return AccountSnapshot(as_of=as_of, cash=cash, equity=equity, positions=positions,
                               broker=self.name, trading_date=latest)

    # ------------------------------------------------------------------ internals
    def _process_open_orders(self) -> None:
        with Session(self.engine) as s:
            stmt = (select(PaperOrderRow).where(PaperOrderRow.status == "open")
                    .order_by(PaperOrderRow.eligible_from, PaperOrderRow.order_id))
            open_rows = list(s.scalars(stmt))
            if not open_rows:
                return
            orders = {r.order_id: Order.model_validate(r.payload) for r in open_rows}
            # fill session per order: first bar of its symbol on/after its eligible date
            plan: dict[date, dict[str, float]] = {}
            by_date: dict[date, list[str]] = {}
            by_submit: dict[date, list[PaperOrderRow]] = {}
            for r in open_rows:
                by_submit.setdefault(pd.Timestamp(r.eligible_from).date(), []).append(r)
            for submitted, rows in by_submit.items():
                syms = {orders[r.order_id].symbol for r in rows}
                bars = self.prices.first_open_after(syms, submitted - timedelta(days=1))
                for r in rows:
                    bar = bars.get(orders[r.order_id].symbol)
                    if bar is None:
                        continue
                    d, px = bar
                    plan.setdefault(d, {})[orders[r.order_id].symbol] = px
                    by_date.setdefault(d, []).append(r.order_id)
            if not plan:
                return

            cash = float(s.get(PaperAccountRow, 1).cash)  # type: ignore[union-attr]
            pos_rows = {r.symbol: r for r in s.scalars(select(PaperPositionRow))}
            sim = SimBroker(cash, self.commission_bps, self.slippage_bps)
            sim.load_state(cash, {k: (v.quantity, v.avg_cost) for k, v in pos_rows.items()})
            now = datetime.now(UTC)
            for d in sorted(plan):
                sim.set_market(d, plan[d])
                for oid in by_date[d]:
                    sim.submit(orders[oid])
                for fill in sim.process():
                    s.merge(PaperFillRow(fill_id=fill.id, order_id=fill.order_id, created_at=now,
                                         payload=fill.model_dump(mode="json")))
                    s.get(PaperOrderRow, fill.order_id).status = "filled"  # type: ignore[union-attr]
            new_cash, new_pos = sim.export_state()
            s.get(PaperAccountRow, 1).cash = new_cash  # type: ignore[union-attr]
            for sym in set(pos_rows) - set(new_pos):
                s.delete(pos_rows[sym])
            for sym, (qty, avg) in new_pos.items():
                if sym in pos_rows:
                    pos_rows[sym].quantity, pos_rows[sym].avg_cost = qty, avg
                else:
                    s.add(PaperPositionRow(symbol=sym, quantity=qty, avg_cost=avg))
            s.commit()


def snapshot_orders(engine: Engine) -> Mapping[str, str]:
    """order_id -> status, for diagnostics."""
    with Session(engine) as s:
        return {r.order_id: r.status for r in s.scalars(select(PaperOrderRow))}
