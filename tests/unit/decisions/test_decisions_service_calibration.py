from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionKind, DecisionRequest, DecisionResult, PolicyAction
from aqp.decisions import (
    DecisionRegistry,
    DecisionService,
    DecisionStore,
    IsotonicCalibrator,
    RuleProvider,
    brier_score,
    log_loss,
    reliability_bins,
)
from aqp.decisions.adapters.base import make_result

JUMP = {"ret": 0.3, "robust_z": 10.0, "volume_ratio": 1.0, "next_day_reversal": 0.0}
T = "data.price_jump_is_error"


class Fake:
    def __init__(self, name: str, *, avail: bool = True, error: bool = False, p: float = 0.9):
        self.name, self._avail, self._error, self._p = name, avail, error, p
        self.calls = 0

    def available(self) -> bool:
        return self._avail

    def supports(self, decision_type: str) -> bool:
        return True

    def decide(self, request: DecisionRequest) -> DecisionResult:
        self.calls += 1
        if self._error:
            raise DecisionError("boom")
        return make_result(request, self.name, probability=self._p)


def svc(
    registry: DecisionRegistry, providers: list, store: DecisionStore | None = None, **kw  # type: ignore[type-arg]
) -> DecisionService:
    return DecisionService(registry, providers, store, enabled=kw.pop("enabled", True), **kw)


def test_chain_falls_through(registry: DecisionRegistry, store: DecisionStore) -> None:
    bad, off, good = Fake("rule", error=True), Fake("local:m", avail=False), Fake("zzz", p=0.1)
    # chain is [rule, local]: rule raises, local unavailable -> nothing left
    s = svc(registry, [bad, off, good], store)
    res = s.decide(T, JUMP)
    assert res.provider == "fallback" and res.action == PolicyAction.ESCALATE
    assert bad.calls == 1 and off.calls == 0 and good.calls == 0
    # now local available -> used after rule fails
    ok = Fake("local:m", p=0.95)
    res2 = svc(registry, [Fake("rule", error=True), ok], store).decide(T, {**JUMP, "ret": 0.31})
    assert res2.provider == "local:m" and res2.action == PolicyAction.ACT


def test_all_fail_never_acts(registry: DecisionRegistry) -> None:
    for name in ("data.price_jump_is_error", "risk.regime", "reporting.alert_severity"):
        res = svc(registry, [Fake("rule", error=True), Fake("local:m", error=True)]).decide(
            name, {}
        )
        assert res.action == PolicyAction.ESCALATE and res.provider == "fallback"
        assert res.confidence == 0.0


def test_real_rule_end_to_end(registry: DecisionRegistry, store: DecisionStore) -> None:
    s = svc(registry, [RuleProvider()], store)
    res = s.decide(T, {**JUMP, "ret": 0.9, "robust_z": 30, "next_day_reversal": 1.0})
    assert res.provider == "rule" and res.action == PolicyAction.ACT
    assert store.get(res.id) is not None
    calm = s.decide(T, {"ret": 0.001, "robust_z": 0.5, "volume_ratio": 3, "next_day_reversal": 0})
    assert calm.action == PolicyAction.REJECT


def test_cache_hit_on_identical_inputs(registry: DecisionRegistry, store: DecisionStore) -> None:
    f = Fake("rule")
    s = svc(registry, [f], store)
    a = s.decide(T, JUMP)
    b = s.decide(T, dict(JUMP))
    assert f.calls == 1 and a.id == b.id
    s.decide(T, {**JUMP, "ret": 0.5})
    assert f.calls == 2
    expired = svc(registry, [f], store, cache_ttl=timedelta(seconds=-1))
    expired.decide(T, JUMP)
    assert f.calls == 3


def test_fallback_not_cached(registry: DecisionRegistry, store: DecisionStore) -> None:
    svc(registry, [Fake("rule", error=True)], store).decide(T, JUMP)
    f = Fake("rule")
    res = svc(registry, [f], store).decide(T, JUMP)
    assert f.calls == 1 and res.provider == "rule"


def test_disabled(registry: DecisionRegistry, store: DecisionStore) -> None:
    f = Fake("rule")
    res = svc(registry, [f], store, enabled=False).decide(T, JUMP)
    assert res.provider == "disabled" and res.action == PolicyAction.ESCALATE and f.calls == 0


def test_unknown_type(registry: DecisionRegistry) -> None:
    with pytest.raises(DecisionError):
        svc(registry, []).decide("nope", {})


def test_question_override_changes_hash(registry: DecisionRegistry, store: DecisionStore) -> None:
    f = Fake("rule")
    s = svc(registry, [f], store)
    s.decide(T, JUMP)
    s.decide(T, JUMP, question="Different?")
    assert f.calls == 2


# -------------------------------------------------------------- calibration
def test_metrics_and_bins() -> None:
    p = np.array([0.1, 0.1, 0.9, 0.9])
    y = np.array([0, 0, 1, 1])
    assert brier_score(p, y) == pytest.approx(0.01)
    assert log_loss(p, y) == pytest.approx(-np.log(0.9))
    bins = reliability_bins([0.05, 0.15, 0.95, 1.0], [0, 0, 1, 1], n_bins=10)
    assert [b.n for b in bins] == [1, 1, 2]
    assert bins[-1].hi == 1.0 and bins[-1].frac_pos == 1.0
    with pytest.raises(DecisionError):
        brier_score([], [])


def _miscalibrated(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true_p = rng.uniform(0.02, 0.98, n)
    y = (rng.uniform(size=n) < true_p).astype(float)
    reported = np.clip(0.5 + 2.0 * (true_p - 0.5), 0.001, 0.999)  # overconfident
    return reported, y


def test_isotonic_improves_brier() -> None:
    p, y = _miscalibrated()
    cal = IsotonicCalibrator.fit(DecisionKind.PREDICATE, p[:2000], y[:2000])
    before = brier_score(p[2000:], y[2000:])
    after = brier_score(cal.transform(p[2000:]), y[2000:])
    assert after < before - 0.01
    assert np.all(np.diff(cal.transform(np.linspace(0, 1, 50))) >= -1e-12)
    clone = IsotonicCalibrator.from_json(cal.to_json())
    assert np.allclose(clone.transform(p[:50]), cal.transform(p[:50]))


def test_fit_requires_samples() -> None:
    with pytest.raises(DecisionError):
        IsotonicCalibrator.fit(DecisionKind.PREDICATE, [0.5] * 5, [1] * 5)
    with pytest.raises(DecisionError):
        IsotonicCalibrator.fit(DecisionKind.SCORE, [0.5] * 50, [1] * 50)


def test_service_fits_and_applies_calibrator(
    registry: DecisionRegistry, store: DecisionStore
) -> None:
    p, y = _miscalibrated(400)
    for i, (pi, yi) in enumerate(zip(p, y, strict=True)):
        f = Fake("rule", p=float(pi))
        s = svc(registry, [f], store)
        res = s.decide(T, {"i": i})
        s.record_outcome(res.id, bool(yi))
    s = svc(registry, [Fake("rule", p=0.99)], store)
    before = s.calibration_report(T, "rule")
    assert before.n == 400 and before.brier is not None and not before.calibrator_fitted
    cal = s.fit_calibrator(T, "rule")
    rep = s.calibration_report(T, "rule")
    assert rep.calibrator_fitted and rep.brier_calibrated is not None
    assert rep.brier_calibrated < rep.brier  # type: ignore[operator]
    out = s.decide(T, {"i": "new"})
    assert out.calibrated and out.probability == pytest.approx(float(cal.transform(0.99)))
    # a fresh service reloads the persisted calibrator
    s2 = svc(registry, [Fake("rule", p=0.99)], store)
    assert s2.decide(T, {"i": "new2"}).calibrated


def test_choice_calibration_and_report(registry: DecisionRegistry, store: DecisionStore) -> None:
    rng = np.random.default_rng(1)
    opts = ["primary", "secondary", "neither"]
    t = "data.source_conflict_winner"

    class ChoiceFake(Fake):
        def decide(self, request: DecisionRequest) -> DecisionResult:
            return make_result(
                request, "rule", choice_probs={"primary": 0.9, "secondary": 0.07, "neither": 0.03}
            )

    s = svc(registry, [ChoiceFake("rule")], store)
    for i in range(120):
        res = s.decide(t, {"i": i})
        s.record_outcome(res.id, "primary" if rng.uniform() < 0.6 else opts[1 + i % 2])
    rep = s.calibration_report(t, "rule")
    assert rep.kind == DecisionKind.CHOICE and rep.brier is not None and rep.bins
    s.fit_calibrator(t, "rule")
    out = s.decide(t, {"i": "x"})
    assert out.calibrated and out.choice_probs is not None
    assert out.choice_probs["primary"] == pytest.approx(0.6, abs=0.15)
    assert sum(out.choice_probs.values()) == pytest.approx(1.0)


def test_record_outcome_unknown_id(registry: DecisionRegistry, store: DecisionStore) -> None:
    with pytest.raises(DecisionError):
        svc(registry, [], store).record_outcome("dec_missing", True)
