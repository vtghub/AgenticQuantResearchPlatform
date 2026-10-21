"""Daily account snapshots: the history behind the dashboard's equity curve.

Broker accounts only know *now*. The daily job records one row per day (upserted, so
re-running the job never duplicates) after fills are applied, which gives the dashboard
a real history of equity, cash and exposure.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import DateTime, Engine, Float, Integer, String, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from aqp.core.db import Base
from aqp.core.schemas import AccountSnapshot


class AccountSnapshotRow(Base):
    __tablename__ = "account_snapshots"

    day: Mapped[str] = mapped_column(String(10), primary_key=True)  # YYYY-MM-DD
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    broker: Mapped[str] = mapped_column(String(32))
    cash: Mapped[float] = mapped_column(Float)
    equity: Mapped[float] = mapped_column(Float)
    gross: Mapped[float] = mapped_column(Float)  # sum |market value|
    net: Mapped[float] = mapped_column(Float)  # sum market value
    n_positions: Mapped[int] = mapped_column(Integer)


def record_snapshot(engine: Engine, account: AccountSnapshot, day: date | None = None) -> str:
    """Upsert today's snapshot; returns its day key."""
    AccountSnapshotRow.__table__.create(engine, checkfirst=True)  # type: ignore[attr-defined]
    key = (day or date.today()).isoformat()
    values = [p.market_value for p in account.positions.values()]
    row = AccountSnapshotRow(
        day=key, recorded_at=datetime.now(UTC), broker=account.broker, cash=account.cash,
        equity=account.equity, gross=float(sum(abs(v) for v in values)),
        net=float(sum(values)), n_positions=len(values))
    with Session(engine) as s:
        s.merge(row)
        s.commit()
    return key


def list_snapshots(engine: Engine) -> list[AccountSnapshotRow]:
    AccountSnapshotRow.__table__.create(engine, checkfirst=True)  # type: ignore[attr-defined]
    with Session(engine) as s:
        return list(s.scalars(select(AccountSnapshotRow).order_by(AccountSnapshotRow.day)))
