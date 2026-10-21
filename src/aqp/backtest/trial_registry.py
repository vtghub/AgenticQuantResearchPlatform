"""Persistent log of backtest trials, used to deflate Sharpe for multiple testing."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime

import numpy as np
from sqlalchemy import JSON, DateTime, Engine, Float, Integer, String, func, select
from sqlalchemy.orm import Mapped, Session, mapped_column

from aqp.core.db import Base
from aqp.core.schemas import BacktestResult, utcnow

SCREEN_TAG = "screen"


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

    def record_screen(self, family: str, name: str, sharpe: float, n_obs: int,
                      payload: dict[str, object] | None = None, *,
                      key: str | None = None) -> str:
        """Record a non-backtest trial (e.g. a factor screen) for multiple-testing counts.

        Every hypothesis looked at counts toward the Deflated Sharpe of whatever is
        finally selected, not just full backtests. ``sharpe`` should be the screen's
        annualised Sharpe (e.g. the factor's long-short Sharpe).

        ``key`` identifies the *hypothesis* (e.g. factor name + expression hash). Looking
        at the same hypothesis again, such as re-screening a library factor each research
        cycle, is not a new trial: with a key already recorded in this family the call is a
        no-op that returns the existing id.
        """
        tag = f"{SCREEN_TAG}:{key}" if key else SCREEN_TAG
        if key:
            with Session(self.engine) as s:
                existing = s.scalar(select(BacktestTrial.id).where(
                    BacktestTrial.family == family, BacktestTrial.config_hash == tag))
                if existing is None:  # a legacy (unkeyed) look at the same named hypothesis
                    existing = s.scalar(select(BacktestTrial.id).where(
                        BacktestTrial.family == family,
                        BacktestTrial.config_hash == SCREEN_TAG,
                        BacktestTrial.strategy == name))
            if existing:
                return str(existing)
        trial_id = f"screen_{uuid.uuid4().hex[:16]}"
        row = BacktestTrial(
            id=trial_id, family=family, strategy=name,
            config_hash=tag, sharpe=float(sharpe), n_obs=int(n_obs),
            created_at=utcnow(), result_json=payload or {},
        )
        with Session(self.engine) as s:
            s.add(row)
            s.commit()
        return trial_id

    def consolidate_screens(self, family: str) -> int:
        """Delete duplicate *legacy* screen rows (same hypothesis name), keeping the earliest.

        Before keyed screens existed every research cycle re-recorded the same library
        factors, inflating N. Returns the number of rows removed.
        """
        with Session(self.engine) as s:
            rows = s.execute(
                select(BacktestTrial.id, BacktestTrial.strategy)
                .where(BacktestTrial.family == family,
                       BacktestTrial.config_hash == SCREEN_TAG)
                .order_by(BacktestTrial.created_at)).all()
            seen: set[str] = set()
            drop: list[str] = []
            for tid, name in rows:
                if name in seen:
                    drop.append(tid)
                seen.add(name)
            # keyed rows that merely repeat an earlier legacy look at the same named hypothesis
            legacy_names = seen
            keyed = s.execute(
                select(BacktestTrial.id, BacktestTrial.strategy)
                .where(BacktestTrial.family == family,
                       BacktestTrial.config_hash.startswith(SCREEN_TAG + ":"))).all()
            drop += [tid for tid, name in keyed if name in legacy_names]
            for tid in drop:
                s.delete(s.get(BacktestTrial, tid))
            s.commit()
        return len(drop)

    def n_trials(self, family: str) -> int:
        with Session(self.engine) as s:
            stmt = select(func.count()).select_from(BacktestTrial)
            n = s.scalar(stmt.where(BacktestTrial.family == family))
        return int(n or 0)

    def sharpes(self, family: str, kind: str = "all") -> list[float]:
        """Trial Sharpes; ``kind`` = "all" | "backtest" (excludes screens) | "screen"."""
        stmt = select(BacktestTrial.sharpe).where(BacktestTrial.family == family)
        if kind == "backtest":
            stmt = stmt.where(~BacktestTrial.config_hash.startswith(SCREEN_TAG))
        elif kind == "screen":
            stmt = stmt.where(BacktestTrial.config_hash.startswith(SCREEN_TAG))
        with Session(self.engine) as s:
            rows = s.scalars(stmt).all()
        return [float(x) for x in rows]

    def sharpe_std(self, family: str) -> float:
        """Std (ddof=1) of annualised trial Sharpes in the family; 0.0 with < 2 trials."""
        sr = self.sharpes(family)
        return float(np.std(sr, ddof=1)) if len(sr) >= 2 else 0.0
