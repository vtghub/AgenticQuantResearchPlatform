"""Load hard risk limits from config/limits.yaml (default + per-strategy overrides).

Limits are policy: only humans change the YAML (code review). Nothing here accepts
runtime overrides from agents or decision providers.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from aqp.core.config import Settings, get_settings
from aqp.core.errors import ConfigError
from aqp.core.schemas import RiskLimits


def load_limits(strategy: str | None = None, settings: Settings | None = None) -> RiskLimits:
    """``default`` merged with ``strategies.<strategy>`` (unknown strategy -> defaults)."""
    s = settings or get_settings()
    data = s.load_yaml("limits")
    merged: dict[str, Any] = dict(data.get("default") or {})
    if strategy:
        overrides = (data.get("strategies") or {}).get(strategy) or {}
        if not isinstance(overrides, dict):
            raise ConfigError(f"limits for strategy '{strategy}' must be a mapping")
        merged.update(overrides)
    try:
        limits = RiskLimits.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(f"invalid risk limits: {exc}") from exc
    if limits.target_ann_vol > limits.max_ann_vol:
        raise ConfigError("target_ann_vol must not exceed max_ann_vol")
    return limits
