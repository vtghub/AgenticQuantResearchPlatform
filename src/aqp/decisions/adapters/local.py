"""Local free LLM provider via Ollama (``POST /api/chat`` with a JSON-schema ``format``).

Temperature 0 and a closed answer space keep output reproducible; the output is validated and
normalised (clip, renormalise, reject unknown options). One retry on invalid output. Probabilities
from small LLMs are *not* calibrated until a calibrator is fitted from recorded outcomes.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from aqp.core.config import Settings, get_settings
from aqp.core.errors import DecisionError
from aqp.core.logging import get_logger
from aqp.core.schemas import DecisionKind, DecisionRequest, DecisionResult
from aqp.decisions.adapters.base import as_float, clip01, make_result, normalise_choice_probs

log = get_logger(__name__)

DEFAULT_MODEL = "llama3.2"
AVAILABILITY_TTL_S = 60.0


def decision_model(settings: Settings) -> str:
    """First ``ollama/...`` model of the decision tier in config/llm.yaml (prefix stripped).

    The tier is ``decision_tier`` (default ``light``). Most typed decisions are answered by
    rules; the few that reach an LLM, such as "is there an economic rationale for this
    factor?", are judgements, so the shipped config points this at the reasoning tier.
    """
    cfg = settings.load_yaml("llm")
    tier = str(cfg.get("decision_tier") or "light")
    models = (cfg.get("tiers", {}).get(tier, {}) or {}).get("models", []) or []
    for m in models:
        if isinstance(m, str) and m.startswith("ollama/"):
            return m.removeprefix("ollama/")
    return DEFAULT_MODEL


def response_schema(request: DecisionRequest) -> dict[str, Any]:
    if request.kind == DecisionKind.PREDICATE:
        return {
            "type": "object",
            "properties": {
                "probability": {"type": "number", "minimum": 0, "maximum": 1},
                "rationale": {"type": "string"},
            },
            "required": ["probability", "rationale"],
        }
    if request.kind == DecisionKind.CHOICE:
        opts = request.options or []
        return {
            "type": "object",
            "properties": {
                "probs": {
                    "type": "object",
                    "properties": {o: {"type": "number", "minimum": 0, "maximum": 1} for o in opts},
                    "required": opts,
                },
                "rationale": {"type": "string"},
            },
            "required": ["probs", "rationale"],
        }
    return {
        "type": "object",
        "properties": {
            "score": {
                "type": "number",
                "minimum": request.scale_min,
                "maximum": request.scale_max,
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "rationale": {"type": "string"},
        },
        "required": ["score", "confidence", "rationale"],
    }


def build_prompt(request: DecisionRequest) -> str:
    if request.kind == DecisionKind.PREDICATE:
        space = "Answer space: a probability in [0, 1] that the statement/question is TRUE."
    elif request.kind == DecisionKind.CHOICE:
        space = f"Answer space: exactly one of {request.options}. Give a probability per option."
    else:
        space = (
            f"Answer space: a numeric score in [{request.scale_min}, {request.scale_max}] "
            "plus your confidence in [0, 1]."
        )
    return (
        f"Question: {request.question}\n{space}\n"
        "Give calibrated probabilities: do not be overconfident; use values near 0.5 when the "
        "evidence is weak or ambiguous. Respond with JSON only, matching the required schema. "
        "Keep the rationale to one short sentence.\n"
        f"Context (JSON):\n{json.dumps(request.context, sort_keys=True, default=str)}"
    )


class _InvalidOutput(Exception):
    """Model output failed validation; eligible for one retry."""


def parse_output(content: str, request: DecisionRequest) -> dict[str, Any]:
    """Validate + normalise raw model JSON into DecisionResult fields."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        raise _InvalidOutput(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise _InvalidOutput("output is not a JSON object")
    rationale = data.get("rationale", "")
    rationale = rationale if isinstance(rationale, str) else ""
    try:
        if request.kind == DecisionKind.PREDICATE:
            return {
                "probability": clip01(as_float(data.get("probability"), "probability")),
                "rationale": rationale,
            }
        if request.kind == DecisionKind.CHOICE:
            probs = data.get("probs")
            if not isinstance(probs, dict):
                raise _InvalidOutput("'probs' missing or not an object")
            return {
                "choice_probs": normalise_choice_probs(probs, request.options or []),
                "rationale": rationale,
            }
        lo, hi = request.scale_min, request.scale_max
        assert lo is not None and hi is not None
        score = min(hi, max(lo, as_float(data.get("score"), "score")))
        conf = clip01(as_float(data.get("confidence"), "confidence"))
        return {"score": score, "confidence": conf, "rationale": rationale}
    except DecisionError as exc:
        raise _InvalidOutput(str(exc)) from exc


class LocalLLMProvider:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        base_url: str | None = None,
        model: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = 300.0,  # a 14B model on CPU needs a while
    ) -> None:
        s = settings or get_settings()
        self._base = (base_url or s.ollama_base_url).rstrip("/")
        self.model = model or decision_model(s)
        self.name = f"local:{self.model}"
        self._client = client
        self._timeout = timeout
        self._avail: tuple[float, bool] | None = None

    def _http(self) -> httpx.Client:
        return self._client or httpx.Client(timeout=self._timeout)

    def _model_present(self, tags: dict[str, Any]) -> bool:
        want = self.model
        for m in tags.get("models", []) or []:
            name = str(m.get("name") or m.get("model") or "")
            if name == want or name.startswith(want + ":") or (
                ":" not in want and name.split(":", maxsplit=1)[0] == want
            ):
                return True
        return False

    def available(self) -> bool:
        now = time.monotonic()
        if self._avail is not None and now - self._avail[0] < AVAILABILITY_TTL_S:
            return self._avail[1]
        ok = False
        try:
            client = self._http()
            try:
                resp = client.get(f"{self._base}/api/tags", timeout=5.0)
            finally:
                if self._client is None:
                    client.close()
            ok = resp.status_code == 200 and self._model_present(resp.json())
        except (httpx.HTTPError, ValueError):
            ok = False
        self._avail = (now, ok)
        return ok

    def supports(self, decision_type: str) -> bool:
        return True

    def decide(self, request: DecisionRequest) -> DecisionResult:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a careful quantitative analyst giving calibrated answers.",
                },
                {"role": "user", "content": build_prompt(request)},
            ],
            "format": response_schema(request),
            "stream": False,
            "options": {"temperature": 0},
        }
        last_err = "no attempt"
        t0 = time.perf_counter()
        for attempt in range(2):
            try:
                client = self._http()
                try:
                    resp = client.post(f"{self._base}/api/chat", json=body)
                    resp.raise_for_status()
                finally:
                    if self._client is None:
                        client.close()
                content = resp.json()["message"]["content"]
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                raise DecisionError(f"ollama request failed: {exc}") from exc
            try:
                fields = parse_output(str(content), request)
            except _InvalidOutput as exc:
                last_err = str(exc)
                log.warning("local_decision_invalid_output", attempt=attempt, error=last_err)
                continue
            return make_result(
                request,
                self.name,
                latency_ms=(time.perf_counter() - t0) * 1000,
                **fields,
            )
        raise DecisionError(f"local LLM produced invalid output after retry: {last_err}")
