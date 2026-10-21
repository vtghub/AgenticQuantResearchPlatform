"""LLM router: tiered, free-first model chains with validation-driven retries.

Agent engineering choices (and why):

* **Structured output only.** Every call targets a Pydantic model. The JSON schema
  is sent both as ``response_format`` (constrained decoding where the backend
  supports it, e.g. Ollama/Gemini) and in the system prompt (for backends that
  don't). Output is always re-validated here; we never trust the provider.
* **Repair loop.** On validation failure the model gets the exact validation
  errors and its previous answer, and must return corrected JSON (bounded by
  ``max_retries``). Small local models fix most schema slips this way.
* **Fallback chain.** A tier lists models in preference order (local first, then
  free API tiers). Transport errors / rate limits / exhausted retries move to the
  next model; only when all fail do we raise ``LLMError``.
* **Budget guard.** Paid (non-free) models are refused unless a positive daily USD
  budget is configured, so a config mistake can't silently start spending.
* **Determinism.** Responses are content-addressed and cached, so re-running a
  research cycle with the same inputs reproduces the same agent outputs.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from aqp.core.errors import BudgetExceeded, LLMError
from aqp.core.logging import get_logger
from aqp.llm.cache import ResponseCache, cache_key
from aqp.llm.config import LLMConfig, has_credentials, is_free, provider_of
from aqp.llm.ratelimit import RateLimiter

log = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)

Message = dict[str, str]


@dataclass
class Completion:
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


CompletionFn = Callable[..., Completion]
"""(model=, messages=, response_format=, temperature=, max_tokens=, api_base=) -> Completion"""


@dataclass
class CallMeta:
    model: str = ""
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cached: bool = False
    errors: list[str] = field(default_factory=list)


class BudgetTracker:
    """Daily USD budget for paid models. Free providers never consume budget."""

    def __init__(self, daily_usd: float) -> None:
        self.daily_usd = daily_usd
        self._spent = 0.0
        self._day = date.today()
        self._lock = threading.Lock()

    def _roll(self) -> None:
        today = datetime.now(UTC).date()
        if today != self._day:
            self._day, self._spent = today, 0.0

    def allows(self, model: str) -> bool:
        if is_free(model):
            return True
        with self._lock:
            self._roll()
            return self.daily_usd > 0 and self._spent < self.daily_usd

    def charge(self, model: str, usd: float) -> None:
        if is_free(model):
            return
        with self._lock:
            self._roll()
            self._spent += usd

    @property
    def spent(self) -> float:
        return self._spent


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any:
    """Parse JSON from a model reply, tolerating code fences and leading prose."""
    text = text.strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    # Try every '{' / '[' in order: prose like "Note [1]: {...}" must not hide the object.
    first_list: Any = None
    for i, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
        if first_list is None:
            first_list = obj
    if first_list is not None:
        return first_list
    raise ValueError("no JSON object found in model output")


def schema_instructions(output_type: type[BaseModel]) -> str:
    schema = json.dumps(output_type.model_json_schema(), separators=(",", ":"))
    return (
        "Respond with ONLY a single JSON object that validates against this JSON Schema "
        "(no prose, no markdown fences):\n" + schema
    )


def litellm_completion(*, model: str, messages: list[Message], response_format: dict[str, Any],
                       temperature: float, max_tokens: int, api_base: str | None,
                       timeout_s: float = 600.0, num_ctx: int | None = None) -> Completion:
    """Default transport via LiteLLM (installed with ``aqp[agents]``)."""
    try:
        import litellm
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise LLMError("litellm is not installed; install aqp[agents]") from exc

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": response_format,
        "timeout": timeout_s,
    }
    if provider_of(model).startswith("ollama"):
        if api_base:
            kwargs["api_base"] = api_base
        if num_ctx:
            kwargs["num_ctx"] = num_ctx
    resp = litellm.completion(**kwargs)
    content = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    try:
        cost = float(litellm.completion_cost(completion_response=resp))
    except Exception:  # cost tables don't cover every model; free providers are 0 anyway
        cost = 0.0
    return Completion(
        content=content,
        input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        cost_usd=0.0 if is_free(model) else cost,
    )


class LLMRouter:
    """Implements ``aqp.core.interfaces.StructuredLLM``."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        completion_fn: CompletionFn = litellm_completion,
        cache: ResponseCache | None = None,
        limiter: RateLimiter | None = None,
        budget: BudgetTracker | None = None,
        check_credentials: bool = False,
    ) -> None:
        self.config = config
        self.check_credentials = check_credentials
        self._complete = completion_fn
        self.cache = cache if config.cache_responses else None
        self.limiter = limiter or RateLimiter(config.rate_limits)
        self.budget = budget or BudgetTracker(0.0)

    # ------------------------------------------------------------------ API
    def complete(self, *, tier: str, system: str, messages: list[Message],
                 output_type: type[T], agent: str) -> T:
        result, _ = self.complete_with_meta(
            tier=tier, system=system, messages=messages, output_type=output_type, agent=agent
        )
        return result

    def complete_with_meta(self, *, tier: str, system: str, messages: list[Message],
                           output_type: type[T], agent: str,
                           max_retries: int | None = None) -> tuple[T, CallMeta]:
        tier_cfg = self.config.tier(tier)
        retries = self.config.agent(agent).max_retries if max_retries is None else max_retries
        meta = CallMeta()
        t0 = time.perf_counter()
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": output_type.__name__,
                            "schema": output_type.model_json_schema()},
        }
        base_msgs: list[Message] = [
            {"role": "system", "content": f"{system}\n\n{schema_instructions(output_type)}"},
            *messages,
        ]
        refused_for_budget = 0
        for model in tier_cfg.models:
            if not self.budget.allows(model):
                refused_for_budget += 1
                meta.errors.append(f"{model}: refused (paid model, no budget)")
                continue
            if self.check_credentials and not has_credentials(model):
                meta.errors.append(f"{model}: skipped (no API key configured)")
                continue
            if not self.limiter.acquire(provider_of(model)):
                meta.errors.append(f"{model}: rate limit wait exceeded")
                continue
            msgs = list(base_msgs)
            for attempt in range(retries + 1):
                meta.attempts += 1
                key = cache_key(model, msgs, response_format, tier_cfg.temperature)
                content = self.cache.get(key) if self.cache else None
                cached = content is not None
                if content is None:
                    try:
                        comp = self._complete(
                            model=model, messages=msgs, response_format=response_format,
                            temperature=tier_cfg.temperature, max_tokens=tier_cfg.max_tokens,
                            api_base=self.config.ollama_base_url,
                            timeout_s=self.config.request_timeout_s,
                            num_ctx=self.config.ollama_num_ctx,
                        )
                    except LLMError:
                        raise
                    except Exception as exc:  # transport/provider failure -> next model
                        meta.errors.append(f"{model}: {type(exc).__name__}: {exc}"[:300])
                        log.warning("llm.provider_error", agent=agent, model=model,
                                    error=str(exc)[:200])
                        break
                    content = comp.content
                    meta.input_tokens += comp.input_tokens
                    meta.output_tokens += comp.output_tokens
                    meta.cost_usd += comp.cost_usd
                    self.budget.charge(model, comp.cost_usd)
                try:
                    parsed = output_type.model_validate(extract_json(content))
                except (ValidationError, ValueError) as exc:
                    err = str(exc)[:1500]
                    meta.errors.append(f"{model} attempt {attempt + 1}: invalid output")
                    log.info("llm.invalid_output", agent=agent, model=model, attempt=attempt + 1)
                    msgs = [
                        *msgs,
                        {"role": "assistant", "content": content[:4000]},
                        {"role": "user", "content": (
                            "Your previous answer failed validation:\n" + err +
                            "\nReturn ONLY the corrected JSON object.")},
                    ]
                    continue
                if self.cache and not cached:
                    self.cache.put(key, content)
                meta.model, meta.cached = model, cached
                meta.latency_ms = (time.perf_counter() - t0) * 1000
                log.info("llm.ok", agent=agent, model=model, attempts=meta.attempts,
                         cached=cached, in_tok=meta.input_tokens, out_tok=meta.output_tokens)
                return parsed, meta
        meta.latency_ms = (time.perf_counter() - t0) * 1000
        if refused_for_budget == len(tier_cfg.models):
            raise BudgetExceeded(f"all models for tier '{tier}' are paid and no budget is set")
        raise LLMError(f"agent '{agent}' tier '{tier}' failed on all models: {meta.errors}")


def default_router() -> LLMRouter:
    from aqp.core.config import get_settings
    from aqp.llm.config import load_llm_config

    settings = get_settings()
    # Provider keys (GEMINI_API_KEY, ...) are unprefixed and read by LiteLLM from the process
    # environment, which pydantic-settings does not populate from .env; load them here.
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:  # pragma: no cover - python-dotenv ships with litellm
        pass
    cfg = load_llm_config(settings)
    return LLMRouter(
        cfg,
        cache=ResponseCache(settings.data_dir / "cache" / "llm"),
        budget=BudgetTracker(settings.llm_daily_budget_usd),
        check_credentials=True,
    )
