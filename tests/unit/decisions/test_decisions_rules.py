from __future__ import annotations

from typing import Any

import pytest

from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionResult
from aqp.decisions import RULES, DecisionRegistry, RuleProvider

PROV = RuleProvider()

JUMP = {"ret": 0.3, "robust_z": 10.0, "volume_ratio": 1.0, "next_day_reversal": 0.0}
REGIME = {"vix": 18.0, "vix_change_20d": 0.0, "credit_spread": 3.5, "trend_63d": 0.0}
BATCH = {
    "n_hard_breaches": 0,
    "n_warn_breaches": 0,
    "gross_notional_frac_nav": 0.1,
    "n_orders": 10,
    "max_order_frac_nav": 0.02,
}
OVERFIT = {"deflated_sharpe": 0.9, "n_trials": 10, "fold_sharpe_std": 0.2, "sharpe": 1.5}


def run(reg: DecisionRegistry, name: str, ctx: dict[str, Any]) -> DecisionResult:
    return PROV.decide(reg.build_request(name, ctx))


def test_all_rules_exist_in_config(registry: DecisionRegistry) -> None:
    for name in RULES:
        assert name in registry
        assert PROV.supports(name)
    assert not PROV.supports("factor.family")


def test_price_jump_monotone(registry: DecisionRegistry) -> None:
    t = "data.price_jump_is_error"
    base = run(registry, t, JUMP).probability
    big = run(registry, t, {**JUMP, "ret": 0.8, "robust_z": 25.0}).probability
    rev = run(registry, t, {**JUMP, "next_day_reversal": 1.0}).probability
    both_res = run(
        registry, t, {**JUMP, "ret": 0.8, "robust_z": 25.0, "next_day_reversal": 1.0}
    )
    both = both_res.probability
    highvol = run(registry, t, {**JUMP, "volume_ratio": 20.0}).probability
    assert base is not None and big is not None and rev is not None and both is not None
    assert highvol is not None
    assert big > base and rev > base
    assert both > max(big, rev)
    assert highvol < base
    assert not both_res.calibrated


def test_regime_monotone_in_vix(registry: DecisionRegistry) -> None:
    def stress(vix: float) -> float:
        r = run(registry, "risk.regime", {**REGIME, "vix": vix}).choice_probs
        assert r is not None and abs(sum(r.values()) - 1) < 1e-9
        return r["risk_off"] + r["crisis"]

    vals = [stress(v) for v in (10, 15, 20, 30, 45, 70)]
    assert vals == sorted(vals) and vals[-1] > vals[0] + 0.5
    calm = run(registry, "risk.regime", {**REGIME, "vix": 11, "trend_63d": 0.1}).top_choice
    panic = run(registry, "risk.regime", {**REGIME, "vix": 60, "credit_spread": 8}).top_choice
    assert calm == "risk_on" and panic == "crisis"


def test_overfit_monotone(registry: DecisionRegistry) -> None:
    def risk(**kw: float) -> float:
        s = run(registry, "backtest.overfit_risk", {**OVERFIT, **kw}).score
        assert s is not None and 0 <= s <= 1
        return s

    assert risk(n_trials=1000) > risk(n_trials=10) > risk(n_trials=1)
    assert risk(deflated_sharpe=0.2) > risk(deflated_sharpe=0.95)
    assert risk(fold_sharpe_std=1.5) > risk(fold_sharpe_std=0.1)


def test_blend_method(registry: DecisionRegistry) -> None:
    t = "signal.blend_method"
    few = run(registry, t, {"n_factors": 3, "ic_stability": 0.1}).top_choice
    stable = run(registry, t, {"n_factors": 6, "ic_stability": 0.95}).top_choice
    many = run(registry, t, {"n_factors": 30, "ic_stability": 0.3}).top_choice
    assert (few, stable, many) == ("equal", "ic_weighted", "ridge")


def test_risk_aversion_bucket(registry: DecisionRegistry) -> None:
    t = "portfolio.risk_aversion_bucket"
    calm = run(registry, t, {"regime_probs": {"risk_on": 0.9, "neutral": 0.1}}).choice_probs
    crisis = run(registry, t, {"regime_probs": {"crisis": 0.7, "risk_off": 0.3}}).choice_probs
    assert calm and crisis
    assert calm["low"] > crisis["low"] and crisis["high"] > calm["high"]
    assert abs(sum(crisis.values()) - 1) < 1e-9


def test_escalate_batch(registry: DecisionRegistry) -> None:
    def p(**kw: float) -> float:
        r = run(registry, "execution.escalate_batch", {**BATCH, **kw}).probability
        assert r is not None
        return r

    assert p() < 0.3
    assert p(n_hard_breaches=1) >= 0.5
    assert p(n_hard_breaches=2) > p(n_hard_breaches=1)
    assert p(n_warn_breaches=3) > p()


def test_fill_anomaly(registry: DecisionRegistry) -> None:
    def p(fill: float) -> float:
        ctx = {"fill_price": fill, "reference_price": 100.0, "daily_vol": 0.02}
        r = run(registry, "execution.fill_anomaly", ctx).probability
        assert r is not None
        return r

    assert p(100.05) < 0.1
    assert p(110.0) > 0.9
    with pytest.raises(DecisionError):
        run(registry, "execution.fill_anomaly",
            {"fill_price": 1, "reference_price": 100.0, "daily_vol": 0})


def test_route_task(registry: DecisionRegistry) -> None:
    def top(**kw: object) -> str | None:
        ctx = {"task_type": "classify", "has_structured_answer": True, "complexity": 0.1, **kw}
        return run(registry, "orchestration.route_task", ctx).top_choice

    assert top() == "decision_only"
    assert top(has_structured_answer=False, complexity=0.4) == "light_llm"
    assert top(has_structured_answer=False, complexity=1.0) == "reasoning_llm"
    assert top(task_type="noop") == "skip"


def test_alert_severity(registry: DecisionRegistry) -> None:
    t = "reporting.alert_severity"
    lo = run(registry, t, {"n_hard_breaches": 0, "n_warn_breaches": 0, "drawdown": 0.0}).score
    hi = run(registry, t, {"n_hard_breaches": 2, "n_warn_breaches": 3, "drawdown": 0.2}).score
    assert lo == 1.0 and hi == 5.0


@pytest.mark.parametrize("name", sorted(RULES))
def test_missing_inputs_raise(registry: DecisionRegistry, name: str) -> None:
    with pytest.raises(DecisionError):
        run(registry, name, {})


def test_non_numeric_input_raises(registry: DecisionRegistry) -> None:
    with pytest.raises(DecisionError):
        run(registry, "risk.regime", {**REGIME, "vix": "high"})
