"""Deterministic policy: DecisionResult -> ACT / ESCALATE / REJECT.

Advisory only. The type's thresholds must always be met to ACT (or REJECT, predicates only); being
uncalibrated never lowers the bar, so an uncalibrated LLM result can ACT only if it clears the
type's ``act_threshold`` on its own. CHOICE and SCORE never REJECT. Anything malformed or out of
range escalates (fail safe).
"""

from __future__ import annotations

from aqp.core.schemas import DecisionKind, DecisionResult, PolicyAction
from aqp.decisions.registry import DecisionTypeConfig


def apply_policy(result: DecisionResult, cfg: DecisionTypeConfig) -> PolicyAction:
    if result.kind == DecisionKind.PREDICATE:
        p = result.probability
        if p is None:
            return PolicyAction.ESCALATE
        if p >= cfg.act_threshold:
            return PolicyAction.ACT
        if p <= cfg.reject_threshold:
            return PolicyAction.REJECT
        return PolicyAction.ESCALATE
    if result.kind == DecisionKind.CHOICE:
        if not result.choice_probs:
            return PolicyAction.ESCALATE
        top = max(result.choice_probs.values())
        return PolicyAction.ACT if top >= cfg.act_threshold else PolicyAction.ESCALATE
    # SCORE: normalise over the scale; confidence decides whether the score may be acted on.
    if result.score is None or cfg.scale is None:
        return PolicyAction.ESCALATE
    lo, hi = cfg.scale
    norm = (result.score - lo) / (hi - lo)
    if not 0.0 <= norm <= 1.0:
        return PolicyAction.ESCALATE
    return PolicyAction.ACT if result.confidence >= cfg.act_threshold else PolicyAction.ESCALATE
