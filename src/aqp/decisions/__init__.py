"""Typed decision layer: closed-set answers with calibrated probabilities (advisory only)."""

from __future__ import annotations

from aqp.decisions.adapters.jev import JevProvider
from aqp.decisions.adapters.local import LocalLLMProvider
from aqp.decisions.adapters.openai_decisions import OpenAIDecisionsProvider
from aqp.decisions.adapters.rule import RULES, RuleProvider
from aqp.decisions.calibration import (
    CalibrationReport,
    IsotonicCalibrator,
    ReliabilityBin,
    brier_score,
    log_loss,
    reliability_bins,
)
from aqp.decisions.policy import apply_policy
from aqp.decisions.registry import (
    FORBIDDEN_PATTERNS,
    DecisionRegistry,
    DecisionTypeConfig,
)
from aqp.decisions.service import DecisionService, default_decision_service
from aqp.decisions.store import DecisionStore

__all__ = [
    "FORBIDDEN_PATTERNS",
    "RULES",
    "CalibrationReport",
    "DecisionRegistry",
    "DecisionService",
    "DecisionStore",
    "DecisionTypeConfig",
    "IsotonicCalibrator",
    "JevProvider",
    "LocalLLMProvider",
    "OpenAIDecisionsProvider",
    "ReliabilityBin",
    "RuleProvider",
    "apply_policy",
    "brier_score",
    "default_decision_service",
    "log_loss",
    "reliability_bins",
]
