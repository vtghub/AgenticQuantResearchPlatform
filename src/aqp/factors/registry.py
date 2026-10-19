"""Factor registry: versioned factor definitions, evaluations and lifecycle status.

Lifecycle: PROPOSED -> EVALUATED -> CANDIDATE | REJECTED -> PROMOTED -> RETIRED.
PROMOTED is reachable only through :meth:`FactorRegistry.promote` with a human approver.
"""

from __future__ import annotations

import builtins
import math
from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import Any, cast

import pandas as pd
from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Engine,
    Integer,
    String,
    Table,
    UniqueConstraint,
    select,
)
from sqlalchemy.orm import Mapped, mapped_column

from aqp.core.db import Base, session_scope
from aqp.core.errors import AQPError, DSLError
from aqp.core.logging import get_logger
from aqp.core.panel import PanelData
from aqp.core.schemas import FactorEvaluation, FactorSpec, FactorStatus
from aqp.core.stats import cs_rank
from aqp.features.dsl import evaluate, parse, to_string

log = get_logger(__name__)

S = FactorStatus
ALLOWED_TRANSITIONS: Mapping[FactorStatus, frozenset[FactorStatus]] = {
    S.PROPOSED: frozenset({S.EVALUATED, S.REJECTED, S.RETIRED}),
    S.EVALUATED: frozenset({S.CANDIDATE, S.REJECTED, S.RETIRED}),
    # CANDIDATE/REJECTED -> EVALUATED: periodic re-screening on new data.
    S.CANDIDATE: frozenset({S.PROMOTED, S.REJECTED, S.EVALUATED, S.RETIRED}),
    S.REJECTED: frozenset({S.EVALUATED, S.RETIRED}),
    S.PROMOTED: frozenset({S.RETIRED}),
    S.RETIRED: frozenset(),
}


class RegistryError(AQPError):
    """Unknown factor, illegal status transition, or unauthorised promotion."""


def _now() -> datetime:
    return datetime.now(UTC)


class FactorRow(Base):
    __tablename__ = "factors"
    __table_args__ = (UniqueConstraint("name", "version", name="uq_factor_name_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[int] = mapped_column(Integer)
    expression: Mapped[str] = mapped_column(String(2000))
    expression_hash: Mapped[str] = mapped_column(String(32), index=True)
    family: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), index=True)
    status_reason: Mapped[str] = mapped_column(String(1000), default="")
    author: Mapped[str] = mapped_column(String(128))
    spec_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class FactorEvaluationRow(Base):
    __tablename__ = "factor_evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    factor_name: Mapped[str] = mapped_column(String(64), index=True)
    version: Mapped[int] = mapped_column(Integer)
    eval_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    start: Mapped[date] = mapped_column(Date)
    end: Mapped[date] = mapped_column(Date)
    passed: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


def _to_spec(row: FactorRow) -> FactorSpec:
    spec = FactorSpec.model_validate(row.spec_json)
    return spec.model_copy(update={"status": FactorStatus(row.status), "version": row.version})


def _canonical(expression: str) -> str | None:
    try:
        return to_string(parse(expression))
    except DSLError:
        return None


def max_corr(corrs: Mapping[str, float]) -> float | None:
    """Largest absolute correlation in ``corrs`` (None when empty)."""
    vals = [abs(v) for v in corrs.values() if not math.isnan(v)]
    return max(vals) if vals else None


class FactorRegistry:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        for tbl in (FactorRow.__table__, FactorEvaluationRow.__table__):
            cast(Table, tbl).create(engine, checkfirst=True)

    # ------------------------------------------------------------- internals
    def _latest_row(self, session: Any, name: str) -> FactorRow | None:
        stmt = select(FactorRow).where(FactorRow.name == name).order_by(FactorRow.version.desc())
        return cast("FactorRow | None", session.scalars(stmt).first())

    def _require_latest(self, session: Any, name: str) -> FactorRow:
        row = self._latest_row(session, name)
        if row is None:
            raise RegistryError(f"Unknown factor '{name}'.")
        return row

    # ----------------------------------------------------------------- write
    def register(self, spec: FactorSpec) -> FactorSpec:
        """Store ``spec``. Same name + identical expression: returns the existing version.

        A different expression under an existing name creates ``version + 1``.
        New versions always start as PROPOSED regardless of ``spec.status``.
        """
        canonical = to_string(parse(spec.expression))  # rejects invalid expressions early
        with session_scope(self.engine) as s:
            latest = self._latest_row(s, spec.name)
            if latest is not None and (
                latest.expression_hash == spec.expression_hash
                or _canonical(latest.expression) == canonical
            ):
                return _to_spec(latest)
            version = 1 if latest is None else latest.version + 1
            now = _now()
            stored = spec.model_copy(
                update={"version": version, "status": FactorStatus.PROPOSED, "created_at": now}
            )
            s.add(
                FactorRow(
                    name=stored.name,
                    version=version,
                    expression=stored.expression,
                    expression_hash=stored.expression_hash,
                    family=stored.family.value,
                    status=stored.status.value,
                    author=stored.author,
                    spec_json=stored.model_dump(mode="json"),
                    created_at=now,
                    updated_at=now,
                )
            )
            log.info("factor_registered", name=stored.name, version=version)
            return stored

    def update_status(self, name: str, status: FactorStatus, reason: str = "") -> FactorSpec:
        if status == FactorStatus.PROMOTED:
            raise RegistryError(
                "PROMOTED can only be set via promote(name, approver) with a human approver."
            )
        return self._set_status(name, status, reason)

    def promote(self, name: str, approver: str) -> FactorSpec:
        if not approver.startswith("human:") or len(approver) <= len("human:"):
            raise RegistryError(
                "Promotion requires explicit human approval: approver must look like "
                f"'human:<id>', got '{approver}'."
            )
        return self._set_status(name, FactorStatus.PROMOTED, f"approved by {approver}")

    def _set_status(self, name: str, status: FactorStatus, reason: str) -> FactorSpec:
        with session_scope(self.engine) as s:
            row = self._require_latest(s, name)
            current = FactorStatus(row.status)
            if current == status:
                return _to_spec(row)
            if status not in ALLOWED_TRANSITIONS[current]:
                allowed = sorted(x.value for x in ALLOWED_TRANSITIONS[current]) or ["none"]
                raise RegistryError(
                    f"Illegal status transition for '{name}': {current.value} -> "
                    f"{status.value}. Allowed from {current.value}: {', '.join(allowed)}."
                )
            row.status = status.value
            row.status_reason = reason[:1000]
            row.updated_at = _now()
            payload = dict(row.spec_json)
            payload["status"] = status.value
            row.spec_json = payload
            log.info("factor_status", name=name, old=current.value, new=status.value,
                     reason=reason)
            return _to_spec(row)

    def add_evaluation(self, evaluation: FactorEvaluation) -> None:
        """Attach an evaluation to the version whose expression hash matches (else latest)."""
        with session_scope(self.engine) as s:
            rows = list(
                s.scalars(
                    select(FactorRow)
                    .where(FactorRow.name == evaluation.factor_name)
                    .order_by(FactorRow.version.desc())
                )
            )
            if not rows:
                raise RegistryError(f"Unknown factor '{evaluation.factor_name}'.")
            match = next((r for r in rows if r.expression_hash == evaluation.expression_hash),
                         rows[0])
            s.add(
                FactorEvaluationRow(
                    factor_name=evaluation.factor_name,
                    version=match.version,
                    eval_json=evaluation.model_dump(mode="json"),
                    start=evaluation.start,
                    end=evaluation.end,
                    passed=evaluation.passed,
                    created_at=_now(),
                )
            )

    # ------------------------------------------------------------------ read
    def get(self, name: str, version: int | None = None) -> FactorSpec:
        with session_scope(self.engine) as s:
            if version is None:
                return _to_spec(self._require_latest(s, name))
            row = s.scalars(
                select(FactorRow).where(FactorRow.name == name, FactorRow.version == version)
            ).first()
            if row is None:
                raise RegistryError(f"Unknown factor '{name}' version {version}.")
            return _to_spec(row)

    def list(self, status: FactorStatus | None = None) -> builtins.list[FactorSpec]:
        """Latest version of every factor, optionally filtered by status."""
        with session_scope(self.engine) as s:
            rows = s.scalars(select(FactorRow).order_by(FactorRow.name, FactorRow.version))
            latest: dict[str, FactorRow] = {}
            for r in rows:
                latest[r.name] = r  # ascending version: last wins
            out = [_to_spec(r) for r in latest.values()]
        return [x for x in out if status is None or x.status == status]

    def latest_evaluation(self, name: str) -> FactorEvaluation | None:
        with session_scope(self.engine) as s:
            row = s.scalars(
                select(FactorEvaluationRow)
                .where(FactorEvaluationRow.factor_name == name)
                .order_by(FactorEvaluationRow.id.desc())
            ).first()
            return None if row is None else FactorEvaluation.model_validate(row.eval_json)

    # ----------------------------------------------------------- correlation
    def correlation_to_existing(
        self,
        spec: FactorSpec,
        panel: PanelData,
        statuses: tuple[FactorStatus, ...] = (FactorStatus.CANDIDATE, FactorStatus.PROMOTED),
    ) -> dict[str, float]:
        """Mean per-date cross-sectional Spearman correlation vs registered factors."""
        mine = evaluate(spec.expression, panel)
        out: dict[str, float] = {}
        for other in self.list():
            if other.status not in statuses or other.name == spec.name:
                continue
            try:
                theirs = evaluate(other.expression, panel)
            except DSLError as exc:
                log.warning("corr_skip_factor", name=other.name, error=str(exc))
                continue
            out[other.name] = _mean_rank_corr(mine, theirs)
        return out

    def max_corr(
        self,
        spec: FactorSpec,
        panel: PanelData,
        statuses: tuple[FactorStatus, ...] = (FactorStatus.CANDIDATE, FactorStatus.PROMOTED),
    ) -> float | None:
        return max_corr(self.correlation_to_existing(spec, panel, statuses))


def _mean_rank_corr(a: pd.DataFrame, b: pd.DataFrame, min_obs: int = 10) -> float:
    valid = a.notna() & b.notna()
    ra = cs_rank(a.where(valid))
    rb = cs_rank(b.where(valid))
    c = ra.corrwith(rb, axis=1).where(valid.sum(axis=1) >= min_obs).dropna()
    return float(c.mean()) if len(c) else float("nan")
