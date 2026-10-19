"""Persistent log of backtest trials, used to deflate Sharpe for multiple testing."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime

import numpy as np
from sqlalchemy import JSON, DateTime, Engine, Float, Integer, String, func, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from aqp.core.db import Base
from aqp.core.schemas import BacktestResult, utcnow


class BacktestTrial(Base):
    __tablename__ = "backtest_trials"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    family: Mapped[str] = mapped_column(String(128), index=True)
    strategy: Mapped[str] = mapped_column(String(128))
    config_hash: Mapped[str] = mapped_column(String(64))
    sharpe: Mapped[float] = mapped_column(Float)
    n_obs: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    result_json: Mapped[dict[str, object]] = mapped_column(JSON)


def config_hash(result: BacktestResult) -> str:
    payload = json.dumps(result.config.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


class TrialRegistry:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        Base.metadata.create_all(engine, tables=[BacktestTrial.__table__])  # type: ignore[list-item]

    def record(self, result: BacktestResult, family: str) -> str:
        """Persist one trial (idempotent on ``result.run_id``); returns its id."""
        row = BacktestTrial(
            id=result.run_id,
            family=family,
            strategy=result.strategy,
            config_hash=config_hash(result),
            sharpe=result.metrics.sharpe,
            n_obs=result.metrics.n_days,
            created_at=utcnow(),
            result_json=result.model_dump(mode="json"),
        )
        with Session(self.engine) as s:
            s.merge(row)
            s.commit()
        return row.id

    def n_trials(self, family: str) -> int:
        with Session(self.engine) as s:
            stmt = select(func.count()).select_from(BacktestTrial)
            n = s.scalar(stmt.where(BacktestTrial.family == family))
        return int(n or 0)

    def sharpes(self, family: str) -> list[float]:
        with Session(self.engine) as s:
            rows = s.scalars(
                select(BacktestTrial.sharpe).where(BacktestTrial.family == family)
            ).all()
        return [float(x) for x in rows]

    def sharpe_std(self, family: str) -> float:
        """Std (ddof=1) of annualised trial Sharpes in the family; 0.0 with < 2 trials."""
        sr = self.sharpes(family)
        return float(np.std(sr, ddof=1)) if len(sr) >= 2 else 0.0
