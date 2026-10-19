"""Router behaviour with scripted models: validation, repair, fallback, budget, cache."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from aqp.core.errors import BudgetExceeded, LLMError
from aqp.llm.cache import ResponseCache
from aqp.llm.config import AgentConfig, LLMConfig, TierConfig
from aqp.llm.fake import ScriptedCompletion
from aqp.llm.ratelimit import RateLimiter
from aqp.llm.router import BudgetTracker, CallMeta, Completion, LLMRouter


class Answer(BaseModel):
    name: str
    count: int = Field(ge=0)


VALID: dict[str, Any] = {"name": "a", "count": 2}


def make_config(models: list[str], *, max_retries: int = 1, cache: bool = False) -> LLMConfig:
    return LLMConfig(
        tiers={"t": TierConfig(models=models)},
        agents={"demo": AgentConfig(tier="t", max_retries=max_retries)},
        rate_limits={},
        cache_responses=cache,
    )


def make_router(
    completion: Any,
    models: list[str],
    *,
    max_retries: int = 1,
    budget: BudgetTracker | None = None,
    cache: ResponseCache | None = None,
    limiter: Any = None,
) -> LLMRouter:
    cfg = make_config(models, max_retries=max_retries, cache=cache is not None)
    return LLMRouter(
        cfg,
        completion_fn=completion,
        cache=cache,
        limiter=limiter or RateLimiter({}),
        budget=budget or BudgetTracker(0.0),
    )


def ask(router: LLMRouter) -> tuple[Answer, CallMeta]:
    return router.complete_with_meta(
        tier="t",
        system="You answer.",
        messages=[{"role": "user", "content": "hi"}],
        output_type=Answer,
        agent="demo",
    )


@dataclass
class PricedCompletion:
    """Wraps a scripted model and attaches a fixed USD cost to every call."""

    inner: ScriptedCompletion
    cost: float

    def __call__(self, **kwargs: Any) -> Completion:
        comp = self.inner(**kwargs)
        return Completion(
            content=comp.content,
            input_tokens=comp.input_tokens,
            output_tokens=comp.output_tokens,
            cost_usd=self.cost,
        )


class DenyProvider:
    """Limiter stub that refuses every request to one provider."""

    def __init__(self, denied: str) -> None:
        self.denied = denied

    def acquire(self, provider: str, timeout: float = 120.0) -> bool:
        return provider != self.denied


# ------------------------------------------------------------- happy path / schema
def test_returns_validated_pydantic_object() -> None:
    router = make_router(ScriptedCompletion([VALID]), ["ollama/test-a"])
    result, meta = ask(router)
    assert isinstance(result, Answer)
    assert result == Answer(name="a", count=2)
    assert meta.model == "ollama/test-a"
    assert meta.attempts == 1
    assert meta.cached is False


def test_system_message_carries_schema_and_response_format_is_json_schema() -> None:
    scripted = ScriptedCompletion([VALID])
    ask(make_router(scripted, ["ollama/test-a"]))
    call = scripted.calls[0]
    system = call["messages"][0]
    assert system["role"] == "system"
    assert "You answer." in system["content"]
    assert "ONLY a single JSON object" in system["content"]
    schema = json.dumps(Answer.model_json_schema(), separators=(",", ":"))
    assert schema in system["content"]
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["name"] == "Answer"
    assert call["response_format"]["json_schema"]["schema"] == Answer.model_json_schema()
    assert call["messages"][1] == {"role": "user", "content": "hi"}


def test_complete_returns_only_the_object() -> None:
    router = make_router(ScriptedCompletion([VALID]), ["ollama/test-a"])
    result = router.complete(
        tier="t", system="s", messages=[{"role": "user", "content": "x"}],
        output_type=Answer, agent="demo",
    )
    assert result == Answer(name="a", count=2)


# ------------------------------------------------------------------ repair loop
@pytest.mark.parametrize(
    "bad_reply",
    [
        {"name": "a"},  # missing field
        {"name": "a", "count": "three"},  # wrong type
        "I think the answer is three.",  # no JSON at all
    ],
    ids=["missing-field", "wrong-type", "not-json"],
)
def test_repair_loop_recovers_after_invalid_reply(bad_reply: Any) -> None:
    scripted = ScriptedCompletion([bad_reply, VALID])
    result, meta = ask(make_router(scripted, ["ollama/test-a"], max_retries=1))
    assert result == Answer(name="a", count=2)
    assert meta.attempts == 2
    assert len(scripted.calls) == 2


def test_repair_request_contains_previous_answer_and_validation_error() -> None:
    bad: dict[str, Any] = {"name": "a"}
    scripted = ScriptedCompletion([bad, VALID])
    ask(make_router(scripted, ["ollama/test-a"], max_retries=1))
    second = scripted.calls[1]["messages"]
    previous, feedback = second[-2], second[-1]
    assert previous["role"] == "assistant"
    assert json.loads(previous["content"]) == bad
    assert feedback["role"] == "user"
    assert "failed validation" in feedback["content"]
    assert "count" in feedback["content"]
    assert "Field required" in feedback["content"]
    assert "Return ONLY the corrected JSON object" in feedback["content"]


# --------------------------------------------------------------- fallback chain
def test_retries_exhausted_on_model_a_moves_to_model_b() -> None:
    scripted = ScriptedCompletion([{"oops": True}, {"oops": True}, VALID])
    result, meta = ask(
        make_router(scripted, ["ollama/test-a", "groq/test-b"], max_retries=1)
    )
    assert result == Answer(name="a", count=2)
    assert meta.model == "groq/test-b"
    assert [c["model"] for c in scripted.calls] == [
        "ollama/test-a", "ollama/test-a", "groq/test-b",
    ]
    assert "ollama/test-a attempt 2: invalid output" in meta.errors


def test_provider_exception_moves_to_next_model_without_retrying_it() -> None:
    scripted = ScriptedCompletion([RuntimeError("connection refused"), VALID])
    result, meta = ask(
        make_router(scripted, ["ollama/test-a", "groq/test-b"], max_retries=3)
    )
    assert result == Answer(name="a", count=2)
    assert meta.model == "groq/test-b"
    assert [c["model"] for c in scripted.calls] == ["ollama/test-a", "groq/test-b"]
    assert "ollama/test-a: RuntimeError: connection refused" in meta.errors


def test_all_models_failing_raises_llm_error_listing_errors() -> None:
    scripted = ScriptedCompletion([RuntimeError("down A"), RuntimeError("down B")])
    router = make_router(scripted, ["ollama/test-a", "groq/test-b"])
    with pytest.raises(LLMError) as exc:
        ask(router)
    message = str(exc.value)
    assert "ollama/test-a" in message
    assert "groq/test-b" in message
    assert "down A" in message
    assert "down B" in message


def test_rate_limited_model_is_skipped() -> None:
    scripted = ScriptedCompletion([VALID])
    result, meta = ask(
        make_router(scripted, ["ollama/test-a", "groq/test-b"],
                    limiter=DenyProvider("ollama"))
    )
    assert result == Answer(name="a", count=2)
    assert meta.model == "groq/test-b"
    assert [c["model"] for c in scripted.calls] == ["groq/test-b"]
    assert any("ollama/test-a: rate limit" in e for e in meta.errors)


# ------------------------------------------------------------------------ budget
def test_paid_model_skipped_when_budget_is_zero() -> None:
    scripted = ScriptedCompletion([VALID])
    result, meta = ask(
        make_router(scripted, ["openai/gpt-x", "ollama/test-a"], budget=BudgetTracker(0.0))
    )
    assert result == Answer(name="a", count=2)
    assert meta.model == "ollama/test-a"
    assert [c["model"] for c in scripted.calls] == ["ollama/test-a"]
    assert "openai/gpt-x: refused (paid model, no budget)" in meta.errors


def test_all_paid_tier_with_zero_budget_raises_budget_exceeded() -> None:
    scripted = ScriptedCompletion([VALID])
    router = make_router(scripted, ["openai/gpt-x"], budget=BudgetTracker(0.0))
    with pytest.raises(BudgetExceeded):
        ask(router)
    assert scripted.calls == []


def test_paid_model_allowed_with_budget_and_cost_is_charged() -> None:
    budget = BudgetTracker(1.0)
    scripted = ScriptedCompletion([VALID])
    router = make_router(PricedCompletion(scripted, cost=0.25), ["openai/gpt-x"],
                         budget=budget)
    _, meta = ask(router)
    assert meta.model == "openai/gpt-x"
    assert meta.cost_usd == pytest.approx(0.25)
    assert budget.spent == pytest.approx(0.25)


def test_budget_exhaustion_blocks_later_paid_calls() -> None:
    budget = BudgetTracker(0.5)
    scripted = ScriptedCompletion([VALID])
    router = make_router(PricedCompletion(scripted, cost=0.5), ["openai/gpt-x"],
                         budget=budget)
    ask(router)
    assert budget.spent == pytest.approx(0.5)
    with pytest.raises(BudgetExceeded):
        ask(router)
    assert len(scripted.calls) == 1


def test_free_providers_never_consume_budget() -> None:
    budget = BudgetTracker(1.0)
    budget.charge("ollama/test-a", 5.0)
    budget.charge("groq/test-b", 5.0)
    assert budget.spent == 0.0
    assert budget.allows("ollama/test-a") is True
    assert budget.allows("openai/gpt-x") is True  # budget still unspent
    budget.charge("openai/gpt-x", 1.0)
    assert budget.spent == pytest.approx(1.0)
    assert budget.allows("ollama/test-a") is True  # free models ignore exhaustion
    assert budget.allows("openai/gpt-x") is False


def test_free_model_call_leaves_budget_untouched() -> None:
    budget = BudgetTracker(1.0)
    router = make_router(ScriptedCompletion([VALID]), ["ollama/test-a"], budget=budget)
    ask(router)
    assert budget.spent == 0.0


# ------------------------------------------------------------------------- cache
def test_second_identical_call_is_served_from_cache(tmp_path: Path) -> None:
    scripted = ScriptedCompletion([VALID])
    router = make_router(scripted, ["ollama/test-a"], cache=ResponseCache(tmp_path / "llm"))
    first, m1 = ask(router)
    second, m2 = ask(router)
    assert first == second
    assert len(scripted.calls) == 1
    assert m1.cached is False
    assert m2.cached is True


def test_invalid_outputs_are_never_cached(tmp_path: Path) -> None:
    scripted = ScriptedCompletion(["garbage", VALID, VALID])
    router = make_router(scripted, ["ollama/test-a"], max_retries=1,
                         cache=ResponseCache(tmp_path / "llm"))
    _, first_meta = ask(router)
    assert first_meta.attempts == 2
    # only the valid reply (keyed by the repaired conversation) was stored
    assert len(list((tmp_path / "llm").rglob("*.json"))) == 1
    # the original request was not cached, so asking again reaches the model
    _, second_meta = ask(router)
    assert second_meta.cached is False
    assert len(scripted.calls) == 3


def test_cache_disabled_by_config_ignores_cache_object(tmp_path: Path) -> None:
    cfg = make_config(["ollama/test-a"], cache=False)
    router = LLMRouter(cfg, completion_fn=ScriptedCompletion([VALID]),
                       cache=ResponseCache(tmp_path / "llm"))
    assert router.cache is None
