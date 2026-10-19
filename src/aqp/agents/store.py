"""Persistence of agent run audit records."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, Integer, String, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Mapped, mapped_column

from aqp.core.db import Base, session_scope
from aqp.core.schemas import AgentRunRecord


class AgentRunRow(Base):
    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    agent: Mapped[str] = mapped_column(String(64), index=True)
    model: Mapped[str] = mapped_column(String(128))
    prompt_version: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), index=True)
    steps: Mapped[int] = mapped_column(Integer)
    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    cost_usd: Mapped[float] = mapped_column(Float)
    latency_ms: Mapped[float] = mapped_column(Float)
    payload: Mapped[dict[str, object]] = mapped_column(JSON)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class AgentRunStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def record(self, rec: AgentRunRecord) -> None:
        with session_scope(self.engine) as s:
            s.merge(AgentRunRow(
                id=rec.id, agent=rec.agent, model=rec.model, prompt_version=rec.prompt_version,
                status=rec.status.value, steps=rec.steps, input_tokens=rec.input_tokens,
                output_tokens=rec.output_tokens, cost_usd=rec.cost_usd,
                latency_ms=rec.latency_ms, payload=rec.model_dump(mode="json"),
                started_at=rec.started_at,
            ))

    def recent(self, agent: str | None = None, limit: int = 50) -> list[AgentRunRecord]:
        with session_scope(self.engine) as s:
            q = select(AgentRunRow).order_by(AgentRunRow.started_at.desc()).limit(limit)
            if agent:
                q = q.where(AgentRunRow.agent == agent)
            return [AgentRunRecord.model_validate(r.payload) for r in s.scalars(q)]
