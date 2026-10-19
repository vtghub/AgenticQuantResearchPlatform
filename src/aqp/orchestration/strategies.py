"""Strategy registry: a strategy = a SignalSpec + lifecycle status.

Research produces DRAFT strategies. Only a human can mark one ACTIVE, and only
ACTIVE strategies may be rebalanced (i.e. generate order batches).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import JSON, DateTime, String, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, mapped_column

from aqp.core.db import Base, session_scope
from aqp.core.errors import ApprovalRequired, AQPError
from aqp.core.schemas import SignalSpec, utcnow


class StrategyStatus(StrEnum):
    DRAFT = "draft"
    ACTIVE = "active"
    RETIRED = "retired"


class StrategyRow(Base):
    __tablename__ = "strategies"

    name: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), index=True)
    signal_spec: Mapped[dict[str, Any]] = mapped_column(JSON)
    backtest: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    approved_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class StrategyStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        StrategyRow.__table__.create(engine, checkfirst=True)  # type: ignore[attr-defined]

    def save_draft(self, spec: SignalSpec, backtest: dict[str, Any] | None = None) -> None:
        with session_scope(self.engine) as s:
            row = s.get(StrategyRow, spec.name)
            if row is not None and row.status == StrategyStatus.ACTIVE:
                raise AQPError(f"strategy '{spec.name}' is ACTIVE; retire it before replacing")
            s.merge(StrategyRow(name=spec.name, status=StrategyStatus.DRAFT.value,
                                signal_spec=spec.model_dump(mode="json"), backtest=backtest,
                                approved_by=None, updated_at=utcnow()))

    def activate(self, name: str, approver: str) -> None:
        if not approver.startswith("human:") or len(approver) <= len("human:"):
            raise ApprovalRequired("only a human ('human:<id>') can activate a strategy")
        with session_scope(self.engine) as s:
            row = s.get(StrategyRow, name)
            if row is None:
                raise AQPError(f"unknown strategy '{name}'")
            if row.status != StrategyStatus.DRAFT.value:
                raise AQPError(f"strategy '{name}' is {row.status}; only DRAFT can be activated "
                               "(re-run research to create a new draft)")
            row.status, row.approved_by, row.updated_at = (
                StrategyStatus.ACTIVE.value, approver, utcnow())

    def retire(self, name: str) -> None:
        with session_scope(self.engine) as s:
            row = s.get(StrategyRow, name)
            if row is not None:
                row.status, row.updated_at = StrategyStatus.RETIRED.value, utcnow()

    def get(self, name: str) -> tuple[SignalSpec, StrategyStatus, dict[str, Any] | None]:
        with session_scope(self.engine) as s:
            row = s.get(StrategyRow, name)
            if row is None:
                raise AQPError(f"unknown strategy '{name}'")
            return (SignalSpec.model_validate(row.signal_spec), StrategyStatus(row.status),
                    row.backtest)

    def list(self, status: StrategyStatus | None = None) -> list[dict[str, Any]]:
        with session_scope(self.engine) as s:
            q = select(StrategyRow)
            if status is not None:
                q = q.where(StrategyRow.status == status.value)
            return [{"name": r.name, "status": r.status, "approved_by": r.approved_by,
                     "signal_spec": r.signal_spec, "backtest": r.backtest,
                     "updated_at": r.updated_at.isoformat()} for r in s.scalars(q)]
