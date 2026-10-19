"""Deterministic rule provider: always available, free, fully reproducible.

Each rule is a pure function of a documented set of context inputs. Missing or non-numeric inputs
raise ``DecisionError``. Rules are heuristics (hand-set logistic weights), so results are
``calibrated=False`` until a calibrator is fitted from recorded outcomes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionKind, DecisionRequest, DecisionResult
from aqp.decisions.adapters.base import as_float, clip01, make_result


@dataclass(frozen=True)
class RuleOutput:
    probability: float | None = None
    choice_probs: dict[str, float] | None = None
    score: float | None = None
    confidence: float | None = None
    rationale: str = ""


RuleFn = Callable[[Mapping[str, Any]], RuleOutput]


@dataclass(frozen=True)
class Rule:
    kind: DecisionKind
    inputs: tuple[str, ...]
    fn: RuleFn
    native_scale: tuple[float, float] = (0.0, 1.0)  # SCORE rules: scale the rule emits on

    @property
    def doc(self) -> str:
        return self.fn.__doc__ or ""


def _logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def _num(ctx: Mapping[str, Any], key: str) -> float:
    if key not in ctx:
        raise DecisionError(f"missing input {key!r}")
    return as_float(ctx[key], key)


def _softmax(logits: Mapping[str, float]) -> dict[str, float]:
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    z = sum(exps.values())
    return {k: v / z for k, v in exps.items()}


# ------------------------------------------------------------------ rules
def price_jump_is_error(ctx: Mapping[str, Any]) -> RuleOutput:
    """Inputs: ret (fractional daily return), robust_z (MAD z-score of the return),
    volume_ratio (volume / trailing median), next_day_reversal (fraction of the jump reversed
    next day, 0 = none, 1 = fully). Errors tend to be large, low-volume and reversed."""
    ret, z = abs(_num(ctx, "ret")), abs(_num(ctx, "robust_z"))
    vr, rev = max(0.0, _num(ctx, "volume_ratio")), _num(ctx, "next_day_reversal")
    x = (
        -3.0
        + 0.12 * min(z, 30.0)
        + 4.0 * min(max(rev, 0.0), 1.5)
        + 3.0 * min(ret, 1.0)
        - 0.8 * math.log1p(vr)
    )
    return RuleOutput(probability=_logistic(x), rationale=f"logit={x:.2f}")


def overfit_risk(ctx: Mapping[str, Any]) -> RuleOutput:
    """Inputs: deflated_sharpe (DSR probability 0..1), n_trials, fold_sharpe_std, sharpe.
    Risk rises with low DSR, many trials and dispersion of fold Sharpes relative to Sharpe."""
    dsr = clip01(_num(ctx, "deflated_sharpe"))
    n = max(1.0, _num(ctx, "n_trials"))
    std = max(0.0, _num(ctx, "fold_sharpe_std"))
    sharpe = abs(_num(ctx, "sharpe"))
    risk = (
        0.5 * (1 - dsr)
        + 0.25 * min(math.log10(n) / 3.0, 1.0)
        + 0.25 * min(std / (sharpe + 0.5), 1.0)
    )
    return RuleOutput(score=clip01(risk), confidence=0.6, rationale=f"risk={risk:.2f}")


def blend_method(ctx: Mapping[str, Any]) -> RuleOutput:
    """Inputs: n_factors, ic_stability (0..1; stability of per-factor IC across time).
    Few factors -> equal; stable ICs -> ic_weighted; many noisy factors -> ridge."""
    n, stab = _num(ctx, "n_factors"), clip01(_num(ctx, "ic_stability"))
    many = min(max((n - 4.0) / 12.0, 0.0), 1.0)
    logits = {
        "equal": 1.0 * (1 - many) + 1.0 * (1 - stab),
        "ic_weighted": 2.0 * stab * (1 - 0.5 * many),
        "ridge": 2.0 * many * (1 - 0.5 * stab) + 0.2,
    }
    return RuleOutput(choice_probs=_softmax(logits))


_REGIME_CENTRES = {"risk_on": -1.0, "neutral": 0.0, "risk_off": 1.0, "crisis": 2.5}


def regime(ctx: Mapping[str, Any]) -> RuleOutput:
    """Inputs: vix, vix_change_20d (fractional), credit_spread (percentage points),
    trend_63d (fractional index return). Standardised stress score -> Gaussian likelihood per
    regime centre (equal widths, so stress mass moves monotonically to riskier regimes)."""
    vix, dvix = _num(ctx, "vix"), _num(ctx, "vix_change_20d")
    cs, trend = _num(ctx, "credit_spread"), _num(ctx, "trend_63d")
    s = 1.5 * ((vix - 18.0) / 8.0 + dvix / 0.25 + (cs - 3.5) / 1.5 - trend / 0.10) / 4.0
    logits = {k: -((s - c) ** 2) / (2 * 0.6**2) for k, c in _REGIME_CENTRES.items()}
    return RuleOutput(choice_probs=_softmax(logits), rationale=f"stress={s:.2f}")


_BUCKET_BY_REGIME = {
    "risk_on": {"low": 0.8, "medium": 0.2, "high": 0.0},
    "neutral": {"low": 0.2, "medium": 0.6, "high": 0.2},
    "risk_off": {"low": 0.0, "medium": 0.3, "high": 0.7},
    "crisis": {"low": 0.0, "medium": 0.05, "high": 0.95},
}


def risk_aversion_bucket(ctx: Mapping[str, Any]) -> RuleOutput:
    """Inputs: regime_probs (mapping over risk_on/neutral/risk_off/crisis). Mixes a fixed
    regime -> bucket matrix."""
    rp = ctx.get("regime_probs")
    if not isinstance(rp, Mapping):
        raise DecisionError("missing input 'regime_probs'")
    w = {k: max(0.0, as_float(rp.get(k, 0.0), f"regime_probs[{k}]")) for k in _BUCKET_BY_REGIME}
    tot = sum(w.values())
    if tot <= 0:
        raise DecisionError("regime_probs sum to zero")
    buckets = ("low", "medium", "high")
    out = {b: sum(w[r] / tot * _BUCKET_BY_REGIME[r][b] for r in w) for b in buckets}
    return RuleOutput(choice_probs=out)


def escalate_batch(ctx: Mapping[str, Any]) -> RuleOutput:
    """Inputs: n_hard_breaches, n_warn_breaches, gross_notional_frac_nav, n_orders,
    max_order_frac_nav. Any hard breach pushes P(escalate) above 0.5."""
    hard, warn = _num(ctx, "n_hard_breaches"), _num(ctx, "n_warn_breaches")
    gross, n = _num(ctx, "gross_notional_frac_nav"), _num(ctx, "n_orders")
    mx = _num(ctx, "max_order_frac_nav")
    x = (
        -2.5
        + 3.5 * min(max(hard, 0.0), 3.0)
        + 0.5 * min(max(warn, 0.0), 6.0)
        + 1.5 * min(max(gross, 0.0), 3.0)
        + 0.02 * min(max(n, 0.0), 200.0)
        + 6.0 * min(max(mx, 0.0), 1.0)
    )
    return RuleOutput(probability=_logistic(x), rationale=f"logit={x:.2f}")


def fill_anomaly(ctx: Mapping[str, Any]) -> RuleOutput:
    """Inputs: fill_price, reference_price, daily_vol (fractional). Slippage measured in daily
    vol units; anomalies beyond a few sigma."""
    fill, ref, vol = _num(ctx, "fill_price"), _num(ctx, "reference_price"), _num(ctx, "daily_vol")
    if ref <= 0 or vol <= 0:
        raise DecisionError("reference_price and daily_vol must be positive")
    dev = abs(fill - ref) / ref / vol
    return RuleOutput(probability=_logistic(-4.0 + 1.5 * dev), rationale=f"dev={dev:.2f} sigma")


def route_task(ctx: Mapping[str, Any]) -> RuleOutput:
    """Inputs: task_type (str; 'noop'/'skip' -> skip), has_structured_answer (bool: closed answer
    space exists), complexity (0..1)."""
    tt = ctx.get("task_type")
    if not isinstance(tt, str):
        raise DecisionError("missing input 'task_type'")
    if "has_structured_answer" not in ctx:
        raise DecisionError("missing input 'has_structured_answer'")
    structured = bool(ctx["has_structured_answer"])
    cx = clip01(_num(ctx, "complexity"))
    logits = {
        "decision_only": (2.0 if structured else -1.0) - 2.0 * cx,
        "light_llm": 1.0 - 3.0 * abs(cx - 0.4),
        "reasoning_llm": 4.0 * (cx - 0.5),
        "skip": 3.0 if tt.lower() in {"noop", "skip"} else -4.0,
    }
    return RuleOutput(choice_probs=_softmax(logits))


def alert_severity(ctx: Mapping[str, Any]) -> RuleOutput:
    """Inputs: n_hard_breaches, n_warn_breaches, drawdown (positive fraction). Score 1..5."""
    hard, warn = _num(ctx, "n_hard_breaches"), _num(ctx, "n_warn_breaches")
    dd = max(0.0, _num(ctx, "drawdown"))
    s = 1.0 + 2.0 * min(max(hard, 0.0), 2.0) + 0.5 * min(max(warn, 0.0), 4.0) + 8.0 * dd
    return RuleOutput(score=min(5.0, s), confidence=0.6)


RULES: dict[str, Rule] = {
    "data.price_jump_is_error": Rule(
        DecisionKind.PREDICATE,
        ("ret", "robust_z", "volume_ratio", "next_day_reversal"),
        price_jump_is_error,
    ),
    "backtest.overfit_risk": Rule(
        DecisionKind.SCORE,
        ("deflated_sharpe", "n_trials", "fold_sharpe_std", "sharpe"),
        overfit_risk,
    ),
    "signal.blend_method": Rule(
        DecisionKind.CHOICE, ("n_factors", "ic_stability"), blend_method
    ),
    "risk.regime": Rule(
        DecisionKind.CHOICE, ("vix", "vix_change_20d", "credit_spread", "trend_63d"), regime
    ),
    "portfolio.risk_aversion_bucket": Rule(
        DecisionKind.CHOICE, ("regime_probs",), risk_aversion_bucket
    ),
    "execution.escalate_batch": Rule(
        DecisionKind.PREDICATE,
        (
            "n_hard_breaches",
            "n_warn_breaches",
            "gross_notional_frac_nav",
            "n_orders",
            "max_order_frac_nav",
        ),
        escalate_batch,
    ),
    "execution.fill_anomaly": Rule(
        DecisionKind.PREDICATE, ("fill_price", "reference_price", "daily_vol"), fill_anomaly
    ),
    "orchestration.route_task": Rule(
        DecisionKind.CHOICE, ("task_type", "has_structured_answer", "complexity"), route_task
    ),
    "reporting.alert_severity": Rule(
        DecisionKind.SCORE,
        ("n_hard_breaches", "n_warn_breaches", "drawdown"),
        alert_severity,
        native_scale=(1.0, 5.0),
    ),
}


class RuleProvider:
    name = "rule"

    def __init__(self, rules: Mapping[str, Rule] | None = None) -> None:
        self._rules = dict(rules if rules is not None else RULES)

    def available(self) -> bool:
        return True

    def supports(self, decision_type: str) -> bool:
        return decision_type in self._rules

    def decide(self, request: DecisionRequest) -> DecisionResult:
        rule = self._rules.get(request.decision_type)
        if rule is None:
            raise DecisionError(f"no rule for decision type {request.decision_type!r}")
        if rule.kind != request.kind:
            raise DecisionError(f"rule kind {rule.kind} != request kind {request.kind}")
        out = rule.fn(request.context)
        if request.kind == DecisionKind.CHOICE and (
            out.choice_probs is None or set(out.choice_probs) != set(request.options or [])
        ):
            raise DecisionError(f"rule options do not match request options {request.options}")
        score = out.score
        if request.kind == DecisionKind.SCORE:
            if score is None or request.scale_min is None or request.scale_max is None:
                raise DecisionError("score rule produced no score / request has no scale")
            n_lo, n_hi = rule.native_scale
            frac = clip01((score - n_lo) / (n_hi - n_lo))
            score = request.scale_min + frac * (request.scale_max - request.scale_min)
        return make_result(
            request,
            self.name,
            probability=out.probability,
            choice_probs=out.choice_probs,
            score=score,
            confidence=out.confidence,
            rationale=out.rationale,
        )
