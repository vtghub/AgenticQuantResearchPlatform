"""Ingestion catalog: which dataset partitions were written, when, from where."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import DateTime, Engine, Integer, String, select
from sqlalchemy.orm import Mapped, mapped_column

from aqp.core.db import Base, get_engine, session_scope


class DataPartition(Base):
    __tablename__ = "data_partitions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset: Mapped[str] = mapped_column(String(64), index=True)
    partition_key: Mapped[str] = mapped_column(String(128), index=True)
    rows: Mapped[int] = mapped_column(Integer)
    checksum: Mapped[str] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(64))
    ingested_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(UTC))


def frame_checksum(df: pd.DataFrame) -> str:
    """Stable content hash of a frame (order-insensitive over rows)."""
    if df.empty:
        return hashlib.sha256(b"empty").hexdigest()
    h = pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).to_numpy().copy()
    h.sort()
    return hashlib.sha256(h.tobytes()).hexdigest()


class Catalog:
    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_engine()
        Base.metadata.create_all(self.engine, tables=[DataPartition.__table__])  # type: ignore[list-item]

    def record(
        self, dataset: str, partition_key: str, rows: int, checksum: str, source: str
    ) -> DataPartition:
        row = DataPartition(
            dataset=dataset,
            partition_key=partition_key,
            rows=rows,
            checksum=checksum,
            source=source,
            ingested_at=datetime.now(UTC).replace(tzinfo=None),
        )
        with session_scope(self.engine) as s:
            s.add(row)
        return row

    def latest(self, dataset: str, partition_key: str | None = None) -> DataPartition | None:
        stmt = select(DataPartition).where(DataPartition.dataset == dataset)
        if partition_key is not None:
            stmt = stmt.where(DataPartition.partition_key == partition_key)
        stmt = stmt.order_by(DataPartition.ingested_at.desc(), DataPartition.id.desc()).limit(1)
        with session_scope(self.engine) as s:
            return s.execute(stmt).scalars().first()

    def all(self, dataset: str | None = None) -> list[DataPartition]:
        stmt = select(DataPartition).order_by(DataPartition.id)
        if dataset is not None:
            stmt = stmt.where(DataPartition.dataset == dataset)
        with session_scope(self.engine) as s:
            return list(s.execute(stmt).scalars().all())
