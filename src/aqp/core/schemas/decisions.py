"""Typed decisions: a question with a closed answer space and calibrated probabilities.

Providers (local LLM, TypeSafe Jev, OpenAI Decisions API) all speak this contract.
A decision is *advisory*: deterministic policy maps it to ACT / ESCALATE / REJECT.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import Field, model_validator

from aqp.core.schemas.base import Contract, new_id, utcnow


class DecisionKind(StrEnum):
    PREDICATE = "predicate"  # P(statement is true)
    CHOICE = "choice"  # distribution over a closed set of options
    SCORE = "score"  # value on an ordered numeric scale


class PolicyAction(StrEnum):
    ACT = "act"
    ESCALATE = "escalate"
    REJECT = "reject"


class DecisionRequest(Contract):
    id: str = Field(default_factory=lambda: new_id("dreq"))
    decision_type: str  # registry key, e.g. "data.price_jump_is_error"
    version: int = 1
    kind: DecisionKind
    question: str
    context: dict[str, Any] = Field(default_factory=dict)  # JSON-serialisable facts
    options: list[str] | None = None  # CHOICE only
    scale_min: float | None = None  # SCORE only
    scale_max: float | None = None

    @model_validator(mode="after")
    def _shape(self) -> DecisionRequest:
        if self.kind == DecisionKind.CHOICE and (not self.options or len(self.options) < 2):
            raise ValueError("choice decisions need >= 2 options")
        if self.kind == DecisionKind.SCORE and (
            self.scale_min is None or self.scale_max is None or self.scale_max <= self.scale_min
        ):
            raise ValueError("score decisions need scale_min < scale_max")
        return self

    @property
    def inputs_hash(self) -> str:
        payload = json.dumps(
            {"t": self.decision_type, "v": self.version, "q": self.question,
             "c": self.context, "o": self.options, "s": [self.scale_min, self.scale_max]},
            sort_keys=True, default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:24]


class DecisionResult(Contract):
    id: str = Field(default_factory=lambda: new_id("dec"))
    request_id: str
    decision_type: str
    kind: DecisionKind
    provider: str  # "local:ollama/llama3.2", "jev", "openai_decisions", "rule", ...
    probability: float | None = Field(default=None, ge=0, le=1)  # PREDICATE
    choice_probs: dict[str, float] | None = None  # CHOICE (sums to ~1)
    score: float | None = None  # SCORE
    confidence: float = Field(default=0.5, ge=0, le=1)  # provider's (calibrated) confidence
    calibrated: bool = False
    rationale: str = ""  # optional short reason (local providers only)
    latency_ms: float = 0.0
    inputs_hash: str
    created_at: datetime = Field(default_factory=utcnow)
    action: PolicyAction | None = None  # filled by policy layer

    @property
    def top_choice(self) -> str | None:
        if not self.choice_probs:
            return None
        return max(self.choice_probs.items(), key=lambda kv: kv[1])[0]


class DecisionOutcome(Contract):
    """Ground truth recorded later, used for calibration (Brier / reliability)."""

    decision_id: str
    decision_type: str
    label: bool | str | float
    recorded_at: datetime = Field(default_factory=utcnow)
    source: str = "system"
