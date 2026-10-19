"""SQLAlchemy persistence for decisions, their outcomes and fitted calibrators.

``decisions.payload_json`` holds ``{"result": <as returned>, "raw": <pre-calibration or null>}``;
calibrators are always fitted on the *raw* result so refits do not compound.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import JSON, DateTime, Engine, ForeignKey, Integer, String, select
from sqlalchemy.orm import Mapped, Session, mapped_column, sessionmaker

from aqp.core.db import Base
from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionResult
from aqp.core.schemas.base import utcnow

UNCACHEABLE_PROVIDERS = frozenset({"fallback", "disabled"})


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=utcnow().tzinfo)


class DecisionRow(Base):
    __tablename__ = "decisions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    decision_type: Mapped[str] = mapped_column(String(128), index=True)
    provider: Mapped[str] = mapped_column(String(128), index=True)
    kind: Mapped[str] = mapped_column(String(16))
    action: Mapped[str | None] = mapped_column(String(16), nullable=True)
    probability: Mapped[float | None] = mapped_column(nullable=True)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    inputs_hash: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class DecisionOutcomeRow(Base):
    __tablename__ = "decision_outcomes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    decision_id: Mapped[str] = mapped_column(ForeignKey("decisions.id"), index=True)
    label_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source: Mapped[str] = mapped_column(String(64), default="system")


class DecisionCalibratorRow(Base):
    __tablename__ = "decision_calibrators"

    decision_type: Mapped[str] = mapped_column(String(128), primary_key=True)
    provider: Mapped[str] = mapped_column(String(128), primary_key=True)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    n_samples: Mapped[int] = mapped_column(Integer)
    fitted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class DecisionStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        Base.metadata.create_all(
            engine,
            tables=[
                DecisionRow.__table__,  # type: ignore[list-item]
                DecisionOutcomeRow.__table__,  # type: ignore[list-item]
                DecisionCalibratorRow.__table__,  # type: ignore[list-item]
            ],
        )
        self._sessions = sessionmaker(bind=engine, expire_on_commit=False, future=True)

    def _session(self) -> Session:
        return self._sessions()

    # ------------------------------------------------------------ decisions
    def save(self, result: DecisionResult, raw: DecisionResult | None = None) -> None:
        row = DecisionRow(
            id=result.id,
            request_id=result.request_id,
            decision_type=result.decision_type,
            provider=result.provider,
            kind=result.kind.value,
            action=result.action.value if result.action else None,
            probability=result.probability,
            payload_json={
                "result": result.model_dump(mode="json"),
                "raw": raw.model_dump(mode="json") if raw is not None else None,
            },
            inputs_hash=result.inputs_hash,
            created_at=result.created_at,
        )
        with self._session() as s:
            s.add(row)
            s.commit()

    def get(self, decision_id: str) -> DecisionResult | None:
        with self._session() as s:
            row = s.get(DecisionRow, decision_id)
            return DecisionResult(**row.payload_json["result"]) if row else None

    def cached(self, inputs_hash: str, max_age: timedelta) -> DecisionResult | None:
        """Most recent usable decision for identical inputs within ``max_age``."""
        cutoff = utcnow() - max_age
        with self._session() as s:
            stmt = (
                select(DecisionRow)
                .where(
                    DecisionRow.inputs_hash == inputs_hash,
                    DecisionRow.provider.not_in(UNCACHEABLE_PROVIDERS),
                )
                .order_by(DecisionRow.created_at.desc())
                .limit(1)
            )
            row = s.scalars(stmt).first()
            if row is None or _aware(row.created_at) < cutoff:
                return None
            return DecisionResult(**row.payload_json["result"])

    # ------------------------------------------------------------- outcomes
    def record_outcome(
        self, decision_id: str, label: bool | str | float, source: str = "system"
    ) -> None:
        with self._session() as s:
            if s.get(DecisionRow, decision_id) is None:
                raise DecisionError(f"unknown decision id {decision_id!r}")
            s.add(
                DecisionOutcomeRow(
                    decision_id=decision_id, label_json={"label": label},
                    recorded_at=utcnow(), source=source,
                )
            )
            s.commit()

    def labeled(
        self, decision_type: str, provider: str | None = None
    ) -> list[tuple[DecisionResult, bool | str | float]]:
        """(raw pre-calibration result, latest outcome label) pairs."""
        with self._session() as s:
            stmt = (
                select(DecisionRow, DecisionOutcomeRow)
                .join(DecisionOutcomeRow, DecisionOutcomeRow.decision_id == DecisionRow.id)
                .where(DecisionRow.decision_type == decision_type)
                .order_by(DecisionOutcomeRow.recorded_at, DecisionOutcomeRow.id)
            )
            if provider is not None:
                stmt = stmt.where(DecisionRow.provider == provider)
            latest: dict[str, tuple[DecisionResult, bool | str | float]] = {}
            for drow, orow in s.execute(stmt).all():
                payload = drow.payload_json
                res = DecisionResult(**(payload.get("raw") or payload["result"]))
                latest[drow.id] = (res, orow.label_json["label"])
            return list(latest.values())

    # ---------------------------------------------------------- calibrators
    def save_calibrator(
        self, decision_type: str, provider: str, payload: dict[str, Any], n_samples: int
    ) -> None:
        with self._session() as s:
            row = s.get(DecisionCalibratorRow, (decision_type, provider))
            if row is None:
                s.add(
                    DecisionCalibratorRow(
                        decision_type=decision_type, provider=provider, payload_json=payload,
                        n_samples=n_samples, fitted_at=utcnow(),
                    )
                )
            else:
                row.payload_json, row.n_samples, row.fitted_at = payload, n_samples, utcnow()
            s.commit()

    def load_calibrator(self, decision_type: str, provider: str) -> dict[str, Any] | None:
        with self._session() as s:
            row = s.get(DecisionCalibratorRow, (decision_type, provider))
            return dict(row.payload_json) if row else None
