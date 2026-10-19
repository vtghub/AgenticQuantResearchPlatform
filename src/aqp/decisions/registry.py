"""Decision-type registry loaded from ``config/decisions.yaml``.

Each type declares a closed answer space (predicate / choice / score), a provider chain and the
policy thresholds. Types whose names suggest they would *authorise* an action (approve orders,
change limits...) are refused at load time: decisions are advisory and can never drive those.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from aqp.core.config import Settings, get_settings
from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionKind, DecisionRequest

# Substrings (case-insensitive) that may never appear in a decision type name.
FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "approve",
    "submit_order",
    "place_order",
    "set_limit",
    "change_limit",
    "raise_limit",
    "override_limit",
    "disable_risk",
)


class DecisionTypeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: DecisionKind
    question: str
    options: list[str] | None = None
    scale: tuple[float, float] | None = None
    providers: list[str] = Field(default_factory=lambda: ["rule"])
    act_threshold: float = Field(default=0.8, ge=0, le=1)
    reject_threshold: float = Field(default=0.2, ge=0, le=1)
    version: int = 1

    @model_validator(mode="after")
    def _check(self) -> DecisionTypeConfig:
        if self.kind == DecisionKind.CHOICE:
            if not self.options or len(self.options) < 2:
                raise ValueError(f"{self.name}: choice type needs >= 2 options")
            if len(set(self.options)) != len(self.options):
                raise ValueError(f"{self.name}: duplicate options")
        if self.kind == DecisionKind.SCORE and (
            self.scale is None or self.scale[1] <= self.scale[0]
        ):
            raise ValueError(f"{self.name}: score type needs scale [min, max] with min < max")
        if self.kind == DecisionKind.PREDICATE and self.reject_threshold > self.act_threshold:
            raise ValueError(f"{self.name}: reject_threshold must be <= act_threshold")
        if not self.providers:
            raise ValueError(f"{self.name}: empty provider chain")
        return self

    def build_request(
        self, context: Mapping[str, Any], question: str | None = None
    ) -> DecisionRequest:
        is_choice = self.kind == DecisionKind.CHOICE
        is_score = self.kind == DecisionKind.SCORE and self.scale is not None
        return DecisionRequest(
            decision_type=self.name,
            version=self.version,
            kind=self.kind,
            question=question or self.question,
            context=dict(context),
            options=list(self.options) if is_choice and self.options else None,
            scale_min=self.scale[0] if is_score and self.scale else None,
            scale_max=self.scale[1] if is_score and self.scale else None,
        )


class DecisionRegistry:
    def __init__(self, types: Mapping[str, DecisionTypeConfig]) -> None:
        for name in types:
            check_name_allowed(name)
        self._types = dict(types)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> DecisionRegistry:
        defaults = raw.get("defaults") or {}
        types_raw = raw.get("types")
        if not isinstance(defaults, Mapping):
            raise DecisionError("decisions config: 'defaults' must be a mapping")
        if not isinstance(types_raw, Mapping) or not types_raw:
            raise DecisionError("decisions config: 'types' must be a non-empty mapping")
        types: dict[str, DecisionTypeConfig] = {}
        for key, body in types_raw.items():
            name = str(key)
            check_name_allowed(name)
            if not isinstance(body, Mapping):
                raise DecisionError(f"decision type {name!r}: definition must be a mapping")
            merged = {**defaults, **body, "name": name}
            try:
                types[name] = DecisionTypeConfig(**merged)
            except (ValidationError, TypeError) as exc:
                raise DecisionError(f"invalid decision type {name!r}: {exc}") from exc
        return cls(types)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> DecisionRegistry:
        return cls.from_mapping((settings or get_settings()).load_yaml("decisions"))

    def get(self, name: str) -> DecisionTypeConfig:
        try:
            return self._types[name]
        except KeyError:
            raise DecisionError(f"unknown decision type {name!r}") from None

    def names(self) -> list[str]:
        return sorted(self._types)

    def __contains__(self, name: object) -> bool:
        return name in self._types

    def build_request(
        self, name: str, context: Mapping[str, Any], question: str | None = None
    ) -> DecisionRequest:
        return self.get(name).build_request(context, question)


def check_name_allowed(name: str) -> None:
    low = name.lower()
    for pat in FORBIDDEN_PATTERNS:
        if pat in low:
            raise DecisionError(
                f"decision type {name!r} refused: matches forbidden pattern {pat!r} "
                "(decisions are advisory and cannot authorise orders or limits)"
            )
