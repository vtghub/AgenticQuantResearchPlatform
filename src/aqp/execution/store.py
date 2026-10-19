"""SQLAlchemy persistence for order batches, orders and fills (contracts as JSON payloads)."""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any

from sqlalchemy import DateTime, Engine, ForeignKey, Integer, String, Text, select
from sqlalchemy.orm import Mapped, Session, mapped_column, sessionmaker

from aqp.core.db import Base
from aqp.core.schemas import BatchStatus, Fill, Order, OrderBatch
from aqp.core.schemas.base import utcnow


class OrderBatchRow(Base):
    __tablename__ = "order_batches"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    strategy: Mapped[str] = mapped_column(String(128), index=True)
    as_of: Mapped[date]
    status: Mapped[str] = mapped_column(String(32), index=True)
    payload_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class OrderRow(Base):
    __tablename__ = "orders"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    batch_id: Mapped[str] = mapped_column(ForeignKey("order_batches.id"), index=True)
    seq: Mapped[int] = mapped_column(Integer, default=0)
    symbol: Mapped[str] = mapped_column(String(32), index=True)
    side: Mapped[str] = mapped_column(String(8))
    quantity: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32), index=True)
    payload_json: Mapped[str] = mapped_column(Text)


class FillRow(Base):
    __tablename__ = "fills"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    order_id: Mapped[str] = mapped_column(ForeignKey("orders.id"), index=True)
    symbol: Mapped[str] = mapped_column(String(32))
    qty: Mapped[int] = mapped_column(Integer)
    price: Mapped[float]
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload_json: Mapped[str] = mapped_column(Text)


def _dumps(model: Any) -> str:
    return json.dumps(model.model_dump(mode="json"))


class ExecutionStore:
    """Repository over the execution tables. Creates the tables if missing."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        names = {"order_batches", "orders", "fills"}
        tables = [t for t in Base.metadata.sorted_tables if t.name in names]
        Base.metadata.create_all(engine, tables=tables)
        self._factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)

    # ---------------------------------------------------------------- batches
    def save_batch(self, batch: OrderBatch) -> None:
        """Upsert batch + its orders (orders keep their position in the batch)."""
        now = utcnow()
        with self._factory.begin() as s:
            row = s.get(OrderBatchRow, batch.id)
            payload = _dumps(batch)
            if row is None:
                s.add(
                    OrderBatchRow(
                        id=batch.id,
                        strategy=batch.strategy,
                        as_of=batch.as_of,
                        status=batch.status.value,
                        payload_json=payload,
                        created_at=batch.created_at,
                        updated_at=now,
                    )
                )
                s.flush()
            else:
                row.status = batch.status.value
                row.payload_json = payload
                row.updated_at = now
            for i, o in enumerate(batch.orders):
                self._upsert_order(s, o, batch.id, i)

    def get_batch(self, batch_id: str) -> OrderBatch | None:
        with self._factory() as s:
            row = s.get(OrderBatchRow, batch_id)
            return None if row is None else self._hydrate(s, row)

    def list_batches(self, status: BatchStatus | None = None) -> list[OrderBatch]:
        with self._factory() as s:
            stmt = select(OrderBatchRow).order_by(OrderBatchRow.created_at, OrderBatchRow.id)
            if status is not None:
                stmt = stmt.where(OrderBatchRow.status == status.value)
            return [self._hydrate(s, r) for r in s.scalars(stmt)]

    @staticmethod
    def _hydrate(s: Session, row: OrderBatchRow) -> OrderBatch:
        batch = OrderBatch.model_validate_json(row.payload_json)
        rows = s.scalars(
            select(OrderRow).where(OrderRow.batch_id == row.id).order_by(OrderRow.seq)
        ).all()
        if rows:  # order rows are the source of truth for fill state
            batch.orders = [Order.model_validate_json(r.payload_json) for r in rows]
        batch.status = BatchStatus(row.status)
        return batch

    # ----------------------------------------------------------------- orders
    @staticmethod
    def _upsert_order(s: Session, order: Order, batch_id: str, seq: int | None) -> None:
        row = s.get(OrderRow, order.id)
        if row is None:
            s.add(
                OrderRow(
                    id=order.id,
                    batch_id=batch_id,
                    seq=seq or 0,
                    symbol=order.symbol,
                    side=order.side.value,
                    quantity=order.quantity,
                    status=order.status.value,
                    payload_json=_dumps(order),
                )
            )
        else:
            row.status = order.status.value
            row.payload_json = _dumps(order)

    def save_order(self, order: Order) -> None:
        with self._factory.begin() as s:
            row = s.get(OrderRow, order.id)
            batch_id = row.batch_id if row is not None else order.batch_id
            if batch_id is None:
                raise ValueError("order has no batch_id")
            self._upsert_order(s, order, batch_id, None)

    def get_order(self, order_id: str) -> Order | None:
        with self._factory() as s:
            row = s.get(OrderRow, order_id)
            return None if row is None else Order.model_validate_json(row.payload_json)

    # ------------------------------------------------------------------ fills
    def save_fill(self, fill: Fill) -> bool:
        """Insert a fill; returns False if already stored (idempotent)."""
        with self._factory.begin() as s:
            if s.get(FillRow, fill.id) is not None:
                return False
            s.add(
                FillRow(
                    id=fill.id,
                    order_id=fill.order_id,
                    symbol=fill.symbol,
                    qty=fill.quantity,
                    price=fill.price,
                    at=fill.at,
                    payload_json=_dumps(fill),
                )
            )
            return True

    def fills_for_order(self, order_id: str) -> list[Fill]:
        with self._factory() as s:
            rows = s.scalars(
                select(FillRow).where(FillRow.order_id == order_id).order_by(FillRow.at, FillRow.id)
            )
            return [Fill.model_validate_json(r.payload_json) for r in rows]
