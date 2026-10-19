from __future__ import annotations

from typing import Any

import pytest

from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionKind, DecisionResult, PolicyAction
from aqp.decisions import DecisionRegistry, apply_policy


def test_repo_config_loads(registry: DecisionRegistry) -> None:
    assert "risk.regime" in registry.names()
    cfg = registry.get("data.price_jump_is_error")
    assert cfg.providers == ["rule", "local"]
    assert cfg.act_threshold == 0.8  # default merged
    assert registry.get("critic.lookahead_risk").act_threshold == 0.95
    assert registry.get("factor.novelty").scale == (0, 1)
    assert registry.get("risk.regime").options is not None


def test_unknown_type(registry: DecisionRegistry) -> None:
    with pytest.raises(DecisionError):
        registry.get("nope")


@pytest.mark.parametrize("name", ["execution.approve_batch", "x.submit_order", "risk.set_limit_x"])
def test_forbidden_names(name: str) -> None:
    raw = {"types": {name: {"kind": "predicate", "question": "q"}}}
    with pytest.raises(DecisionError, match="forbidden"):
        DecisionRegistry.from_mapping(raw)


@pytest.mark.parametrize(
    "body",
    [
        {"kind": "choice", "question": "q"},
        {"kind": "choice", "question": "q", "options": ["a"]},
        {"kind": "score", "question": "q"},
        {"kind": "score", "question": "q", "scale": [3, 1]},
        {"kind": "bogus", "question": "q"},
        {"kind": "predicate"},
        {"kind": "predicate", "question": "q", "act_threshold": 0.1, "reject_threshold": 0.5},
        {"kind": "predicate", "question": "q", "mystery": 1},
    ],
)
def test_malformed_rejected(body: dict[str, object]) -> None:
    with pytest.raises(DecisionError):
        DecisionRegistry.from_mapping({"types": {"a.b": body}})


def test_malformed_top_level() -> None:
    with pytest.raises(DecisionError):
        DecisionRegistry.from_mapping({})
    with pytest.raises(DecisionError):
        DecisionRegistry.from_mapping({"types": {"a.b": "not-a-mapping"}})


def _res(kind: DecisionKind, **kw: Any) -> DecisionResult:
    return DecisionResult(
        request_id="r", decision_type="t", kind=kind, provider="rule", inputs_hash="h", **kw
    )


def test_policy_predicate(registry: DecisionRegistry) -> None:
    cfg = registry.get("data.price_jump_is_error")
    k = DecisionKind.PREDICATE
    assert apply_policy(_res(k, probability=0.9), cfg) == PolicyAction.ACT
    assert apply_policy(_res(k, probability=0.8), cfg) == PolicyAction.ACT
    assert apply_policy(_res(k, probability=0.5), cfg) == PolicyAction.ESCALATE
    assert apply_policy(_res(k, probability=0.2), cfg) == PolicyAction.REJECT
    assert apply_policy(_res(k), cfg) == PolicyAction.ESCALATE


def test_policy_choice_never_rejects(registry: DecisionRegistry) -> None:
    cfg = registry.get("risk.regime")
    k = DecisionKind.CHOICE
    hi = {"risk_on": 0.9, "neutral": 0.05, "risk_off": 0.03, "crisis": 0.02}
    lo = {"risk_on": 0.25, "neutral": 0.25, "risk_off": 0.25, "crisis": 0.25}
    assert apply_policy(_res(k, choice_probs=hi), cfg) == PolicyAction.ACT
    assert apply_policy(_res(k, choice_probs=lo), cfg) == PolicyAction.ESCALATE


def test_policy_score(registry: DecisionRegistry) -> None:
    cfg = registry.get("reporting.alert_severity")
    k = DecisionKind.SCORE
    assert apply_policy(_res(k, score=4.0, confidence=0.9), cfg) == PolicyAction.ACT
    assert apply_policy(_res(k, score=4.0, confidence=0.5), cfg) == PolicyAction.ESCALATE
    assert apply_policy(_res(k, score=9.0, confidence=0.99), cfg) == PolicyAction.ESCALATE
