"""Shared helpers for decision providers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionKind, DecisionRequest, DecisionResult


def clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


def as_float(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise DecisionError(f"{what}: expected a number, got {value!r}")
    if not math.isfinite(value):
        raise DecisionError(f"{what}: non-finite number")
    return float(value)


def normalise_choice_probs(raw: Mapping[str, Any], options: list[str]) -> dict[str, float]:
    """Reject unknown options, clip negatives, fill missing with 0 and renormalise to sum 1."""
    unknown = [k for k in raw if k not in options]
    if unknown:
        raise DecisionError(f"unknown options returned: {unknown}")
    probs = {o: max(0.0, as_float(raw.get(o, 0.0), f"prob[{o}]")) for o in options}
    total = sum(probs.values())
    if total <= 0:
        raise DecisionError("choice probabilities sum to zero")
    return {o: p / total for o, p in probs.items()}


def confidence_of(
    kind: DecisionKind, probability: float | None, choice_probs: Mapping[str, float] | None
) -> float:
    if kind == DecisionKind.PREDICATE and probability is not None:
        return max(probability, 1 - probability)
    if kind == DecisionKind.CHOICE and choice_probs:
        return max(choice_probs.values())
    return 0.5


def make_result(
    request: DecisionRequest,
    provider: str,
    *,
    probability: float | None = None,
    choice_probs: dict[str, float] | None = None,
    score: float | None = None,
    confidence: float | None = None,
    rationale: str = "",
    latency_ms: float = 0.0,
) -> DecisionResult:
    if confidence is None:
        confidence = confidence_of(request.kind, probability, choice_probs)
    return DecisionResult(
        request_id=request.id,
        decision_type=request.decision_type,
        kind=request.kind,
        provider=provider,
        probability=probability,
        choice_probs=choice_probs,
        score=score,
        confidence=clip01(confidence),
        calibrated=False,
        rationale=rationale[:500],
        latency_ms=latency_ms,
        inputs_hash=request.inputs_hash,
    )
