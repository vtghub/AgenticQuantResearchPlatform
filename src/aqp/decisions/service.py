"""DecisionService: registry + provider chain + calibration + policy + persistence.

Advisory only: the service returns a ``DecisionResult`` whose ``action`` is ACT / ESCALATE / REJECT.
It has no handle on brokers, order approval or risk limits. When nothing can answer (or decisions
are disabled) the result is a conservative ESCALATE -- never ACT.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from datetime import timedelta
from typing import Any

from sqlalchemy import Engine

from aqp.core.config import Settings, get_settings
from aqp.core.errors import DecisionError
from aqp.core.interfaces import DecisionProvider
from aqp.core.logging import get_logger
from aqp.core.schemas import (
    DecisionKind,
    DecisionRequest,
    DecisionResult,
    PolicyAction,
)
from aqp.decisions.adapters.base import make_result
from aqp.decisions.adapters.jev import JevProvider
from aqp.decisions.adapters.local import LocalLLMProvider
from aqp.decisions.adapters.openai_decisions import OpenAIDecisionsProvider
from aqp.decisions.adapters.rule import RuleProvider
from aqp.decisions.calibration import (
    CalibrationReport,
    IsotonicCalibrator,
    build_report,
    fit_from_labeled,
)
from aqp.decisions.policy import apply_policy
from aqp.decisions.registry import DecisionRegistry, DecisionTypeConfig
from aqp.decisions.store import DecisionStore

log = get_logger(__name__)


def _matches(provider_name: str, entry: str) -> bool:
    return provider_name == entry or provider_name.startswith(entry + ":")


def _supports(provider: DecisionProvider, decision_type: str) -> bool:
    fn = getattr(provider, "supports", None)
    return True if fn is None else bool(fn(decision_type))


class DecisionService:
    def __init__(
        self,
        registry: DecisionRegistry,
        providers: Sequence[DecisionProvider],
        store: DecisionStore | None = None,
        enabled: bool | None = None,
        cache_ttl: timedelta = timedelta(hours=1),
    ) -> None:
        self.registry = registry
        self.providers = list(providers)
        self.store = store
        self.enabled = get_settings().decisions_enabled if enabled is None else enabled
        self.cache_ttl = cache_ttl
        self._calibrators: dict[tuple[str, str], IsotonicCalibrator | None] = {}

    # ---------------------------------------------------------------- decide
    def decide(
        self, decision_type: str, context: Mapping[str, Any], *, question: str | None = None
    ) -> DecisionResult:
        cfg = self.registry.get(decision_type)
        request = cfg.build_request(context, question)
        if not self.enabled:
            return self._conservative(request, "disabled")

        if self.store is not None:
            hit = self.store.cached(request.inputs_hash, self.cache_ttl)
            if hit is not None:
                log.debug("decision_cache_hit", decision_type=decision_type, id=hit.id)
                return hit

        for entry in cfg.providers:
            for prov in self.providers:
                if not _matches(prov.name, entry) or not _supports(prov, decision_type):
                    continue
                result = self._try(prov, request)
                if result is None:
                    continue
                return self._finish(result, cfg)

        log.warning("decision_all_providers_failed", decision_type=decision_type)
        return self._finish(self._conservative(request, "fallback"), cfg, persist_raw=False)

    def _try(self, prov: DecisionProvider, request: DecisionRequest) -> DecisionResult | None:
        try:
            if not prov.available():
                log.info("decision_provider_unavailable", provider=prov.name)
                return None
        except Exception as exc:
            log.warning("decision_provider_health_error", provider=prov.name, error=str(exc))
            return None
        t0 = time.perf_counter()
        try:
            result = prov.decide(request)
        except Exception as exc:
            log.warning(
                "decision_provider_failed", provider=prov.name, error=f"{type(exc).__name__}: {exc}"
            )
            return None
        if not result.latency_ms:
            result = result.model_copy(update={"latency_ms": (time.perf_counter() - t0) * 1000})
        return result

    def _finish(
        self, raw: DecisionResult, cfg: DecisionTypeConfig, *, persist_raw: bool = True
    ) -> DecisionResult:
        result = raw
        cal = self._calibrator(raw.decision_type, raw.provider)
        if cal is not None and cal.kind == raw.kind:
            result = cal.apply(raw)
        result = result.model_copy(update={"action": apply_policy(result, cfg)})
        if self.store is not None:
            self.store.save(result, raw if persist_raw and result.calibrated else None)
        return result

    def _conservative(self, request: DecisionRequest, provider: str) -> DecisionResult:
        """Uninformative answer with action=ESCALATE (never ACT)."""
        if request.kind == DecisionKind.PREDICATE:
            res = make_result(request, provider, probability=0.5, confidence=0.0)
        elif request.kind == DecisionKind.CHOICE:
            opts = request.options or []
            res = make_result(
                request, provider, choice_probs={o: 1 / len(opts) for o in opts}, confidence=0.0
            )
        else:
            assert request.scale_min is not None and request.scale_max is not None
            mid = (request.scale_min + request.scale_max) / 2
            res = make_result(request, provider, score=mid, confidence=0.0)
        return res.model_copy(
            update={"action": PolicyAction.ESCALATE, "rationale": f"{provider}: no decision made"}
        )

    # ---------------------------------------------------------- calibration
    def _calibrator(self, decision_type: str, provider: str) -> IsotonicCalibrator | None:
        key = (decision_type, provider)
        if key not in self._calibrators:
            payload = (
                self.store.load_calibrator(decision_type, provider) if self.store else None
            )
            self._calibrators[key] = IsotonicCalibrator.from_json(payload) if payload else None
        return self._calibrators[key]

    def fit_calibrator(
        self, decision_type: str, provider: str, min_samples: int = 30
    ) -> IsotonicCalibrator:
        """Fit from stored raw decisions + outcomes, persist, and activate it."""
        store = self._require_store()
        cfg = self.registry.get(decision_type)
        labeled = store.labeled(decision_type, provider)
        cal = fit_from_labeled(cfg.kind, labeled, min_samples)
        store.save_calibrator(decision_type, provider, cal.to_json(), cal.n_samples)
        self._calibrators[(decision_type, provider)] = cal
        return cal

    def record_outcome(
        self, decision_id: str, label: bool | str | float, source: str = "system"
    ) -> None:
        self._require_store().record_outcome(decision_id, label, source)

    def calibration_report(
        self, decision_type: str, provider: str | None = None
    ) -> CalibrationReport:
        store = self._require_store()
        cfg = self.registry.get(decision_type)
        labeled = store.labeled(decision_type, provider)
        cal = self._calibrator(decision_type, provider) if provider else None
        return build_report(decision_type, provider, cfg.kind, labeled, cal)

    def _require_store(self) -> DecisionStore:
        if self.store is None:
            raise DecisionError("this DecisionService has no store")
        return self.store


def default_decision_service(
    settings: Settings | None = None, engine: Engine | None = None
) -> DecisionService:
    """rule + local always; jev / openai_decisions only when their API keys are configured."""
    from aqp.core.db import get_engine

    s = settings or get_settings()
    providers: list[DecisionProvider] = [RuleProvider(), LocalLLMProvider(settings=s)]
    if s.jev_api_key is not None:
        providers.append(JevProvider(settings=s))
    if s.openai_api_key is not None:
        providers.append(OpenAIDecisionsProvider(settings=s))
    return DecisionService(
        DecisionRegistry.from_settings(s),
        providers,
        DecisionStore(engine or get_engine(s.db_url)),
        enabled=s.decisions_enabled,
    )
