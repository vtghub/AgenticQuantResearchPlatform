"""TypeSafe AI "Jev" adapter (early access since 2026-09).

ASSUMED WIRE FORMAT -- NOT VERIFIED against official docs. All wire mapping is isolated in
``_to_payload`` and ``_from_response`` below; adjust only those once the real schema is confirmed.

Assumed request (POST {jev_base_url}/decide, ``Authorization: Bearer <key>``):
    {"question": str, "answer_type": "predicate"|"choice"|"score", "options": [str] | None,
     "scale": [min, max] | None, "context": {...}}
Assumed response:
    {"value": <bool | str | float>, "probabilities": {"true": p, "false": 1-p}  (predicate)
                                                      {option: p, ...}          (choice)
                                                      {"confidence": c}  (score, optional)}
Opt-in: only ``available()`` when an API key is configured.
"""

from __future__ import annotations

import time
from typing import Any

import httpx
from pydantic import SecretStr

from aqp.core.config import Settings, get_settings
from aqp.core.errors import DecisionError
from aqp.core.schemas import DecisionKind, DecisionRequest, DecisionResult
from aqp.decisions.adapters.base import as_float, clip01, make_result, normalise_choice_probs


# VERIFY against official docs before enabling
def _to_payload(request: DecisionRequest) -> dict[str, Any]:
    return {
        "question": request.question,
        "answer_type": request.kind.value,
        "options": list(request.options) if request.options else None,
        "scale": (
            [request.scale_min, request.scale_max] if request.kind == DecisionKind.SCORE else None
        ),
        "context": request.context,
    }


# VERIFY against official docs before enabling
def _from_response(data: dict[str, Any], request: DecisionRequest) -> dict[str, Any]:
    """Map the assumed response JSON to DecisionResult fields (raises DecisionError)."""
    probs = data.get("probabilities")
    try:
        if request.kind == DecisionKind.PREDICATE:
            if isinstance(probs, dict) and "true" in probs:
                return {"probability": clip01(as_float(probs["true"], "probabilities.true"))}
            raise DecisionError("jev: predicate response lacks probabilities.true")
        if request.kind == DecisionKind.CHOICE:
            if not isinstance(probs, dict):
                raise DecisionError("jev: choice response lacks probabilities")
            return {"choice_probs": normalise_choice_probs(probs, request.options or [])}
        lo, hi = request.scale_min, request.scale_max
        assert lo is not None and hi is not None
        score = min(hi, max(lo, as_float(data["value"], "value")))
        conf = 0.5
        if isinstance(probs, dict) and "confidence" in probs:
            conf = clip01(as_float(probs["confidence"], "confidence"))
        return {"score": score, "confidence": conf}
    except (KeyError, TypeError) as exc:
        raise DecisionError(f"unexpected jev response: {exc!r}") from exc


class JevProvider:
    name = "jev"

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        api_key: SecretStr | None = None,
        base_url: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        s = settings or get_settings()
        self._key = api_key if api_key is not None else s.jev_api_key
        self._base = (base_url or s.jev_base_url).rstrip("/")
        self._client = client
        self._timeout = timeout

    def available(self) -> bool:
        return self._key is not None and bool(self._key.get_secret_value())

    def supports(self, decision_type: str) -> bool:
        return True

    def decide(self, request: DecisionRequest) -> DecisionResult:
        if self._key is None:
            raise DecisionError("jev: no API key configured")
        headers = {"Authorization": f"Bearer {self._key.get_secret_value()}"}
        t0 = time.perf_counter()
        client = self._client or httpx.Client(timeout=self._timeout)
        try:
            resp = client.post(f"{self._base}/decide", json=_to_payload(request), headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise DecisionError(f"jev request failed: {type(exc).__name__}") from exc
        finally:
            if self._client is None:
                client.close()
        if not isinstance(data, dict):
            raise DecisionError("jev: response is not an object")
        fields = _from_response(data, request)
        return make_result(
            request, self.name, latency_ms=(time.perf_counter() - t0) * 1000, **fields
        )
