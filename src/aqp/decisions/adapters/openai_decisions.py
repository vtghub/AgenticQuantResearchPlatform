"""OpenAI Decisions API adapter (``/v1/decisions``, public beta since 2026-10-06).

ASSUMED WIRE FORMAT -- NOT VERIFIED against official docs. All wire mapping is isolated in
``_to_payload`` and ``_from_response`` below; adjust only those once the real schema is confirmed.

Assumed request  (POST {openai_base_url}/decisions, ``Authorization: Bearer <key>``):
    {"model": "gpt-6-luna", "type": "predicate"|"choice"|"score", "question": str,
     "options": [str] (choice), "scale": {"min": x, "max": y} (score), "input": "<context text>"}
Assumed response:
    predicate: {"probability": float}
    choice:    {"choices": [{"label": str, "confidence": float}, ...]}
    score:     {"score": float, "confidence": float (optional)}
Opt-in: only ``available()`` when an API key is configured.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx
from pydantic import SecretStr

from aqp.core.config import Settings, get_settings
from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionKind, DecisionRequest, DecisionResult
from aqp.decisions.adapters.base import as_float, clip01, make_result, normalise_choice_probs

ASSUMED_MODEL = "gpt-6-luna"


# VERIFY against official docs before enabling
def _to_payload(request: DecisionRequest, model: str = ASSUMED_MODEL) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "type": request.kind.value,
        "question": request.question,
        "input": json.dumps(request.context, sort_keys=True, default=str),
    }
    if request.kind == DecisionKind.CHOICE:
        payload["options"] = list(request.options or [])
    elif request.kind == DecisionKind.SCORE:
        payload["scale"] = {"min": request.scale_min, "max": request.scale_max}
    return payload


# VERIFY against official docs before enabling
def _from_response(data: dict[str, Any], request: DecisionRequest) -> dict[str, Any]:
    """Map the assumed response JSON to DecisionResult fields (raises DecisionError)."""
    try:
        if request.kind == DecisionKind.PREDICATE:
            return {"probability": clip01(as_float(data["probability"], "probability"))}
        if request.kind == DecisionKind.CHOICE:
            raw = {str(c["label"]): c["confidence"] for c in data["choices"]}
            return {"choice_probs": normalise_choice_probs(raw, request.options or [])}
        lo, hi = request.scale_min, request.scale_max
        assert lo is not None and hi is not None
        score = min(hi, max(lo, as_float(data["score"], "score")))
        conf = clip01(as_float(data.get("confidence", 0.5), "confidence"))
        return {"score": score, "confidence": conf}
    except (KeyError, TypeError, AttributeError) as exc:
        raise DecisionError(f"unexpected openai decisions response: {exc!r}") from exc


class OpenAIDecisionsProvider:
    name = "openai_decisions"

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        api_key: SecretStr | None = None,
        base_url: str | None = None,
        model: str = ASSUMED_MODEL,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        s = settings or get_settings()
        self._key = api_key if api_key is not None else s.openai_api_key
        self._base = (base_url or s.openai_base_url).rstrip("/")
        self._model = model
        self._client = client
        self._timeout = timeout

    def available(self) -> bool:
        return self._key is not None and bool(self._key.get_secret_value())

    def supports(self, decision_type: str) -> bool:
        return True

    def decide(self, request: DecisionRequest) -> DecisionResult:
        if self._key is None:
            raise DecisionError("openai decisions: no API key configured")
        headers = {"Authorization": f"Bearer {self._key.get_secret_value()}"}
        t0 = time.perf_counter()
        client = self._client or httpx.Client(timeout=self._timeout)
        try:
            resp = client.post(
                f"{self._base}/decisions", json=_to_payload(request, self._model), headers=headers
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise DecisionError(f"openai decisions request failed: {type(exc).__name__}") from exc
        finally:
            if self._client is None:
                client.close()
        if not isinstance(data, dict):
            raise DecisionError("openai decisions: response is not an object")
        fields = _from_response(data, request)
        return make_result(
            request, self.name, latency_ms=(time.perf_counter() - t0) * 1000, **fields
        )
