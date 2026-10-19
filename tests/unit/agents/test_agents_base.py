"""Agent base machinery: DISABLED mode, recorder, budget/LLM errors, Tool dispatch."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import with_defaults
from pydantic import BaseModel

from aqp.agents.agents import ResearchAgent, RiskAgent
from aqp.agents.base import Tool
from aqp.agents.schemas import ResearchInput, RiskInput
from aqp.core.schemas import AgentRunRecord, AgentStatus
from aqp.llm.config import AgentConfig, LLMConfig, TierConfig
from aqp.llm.fake import ScriptedCompletion
from aqp.llm.ratelimit import RateLimiter
from aqp.llm.router import BudgetTracker, LLMRouter


def make_router(
    scripted: ScriptedCompletion | None,
    *,
    models: tuple[str, ...] = ("ollama/test-a",),
    agents: dict[str, AgentConfig] | None = None,
    budget: BudgetTracker | None = None,
) -> LLMRouter:
    tier = TierConfig(models=list(models))
    cfg = LLMConfig(
        tiers={"reasoning": tier, "coding": tier, "light": tier},
        agents=with_defaults(agents),
        rate_limits={},
        cache_responses=False,
    )
    return LLMRouter(
        cfg,
        completion_fn=scripted or ScriptedCompletion([]),
        limiter=RateLimiter({}),
        budget=budget or BudgetTracker(0.0),
    )


def research_input(n: int = 1) -> ResearchInput:
    return ResearchInput(
        theme="momentum",
        n_proposals=n,
        available_fields=["close", "volume"],
        operator_catalog="ts_mean(x, n): rolling mean",
    )


def proposal(expression: str = "ts_mean(close, 20)") -> dict[str, Any]:
    return {
        "name": "mom_20",
        "expression": expression,
        "family": "momentum",
        "rationale": "Persistent price trends keep drifting as investors underreact to news.",
    }


def validate(expression: str) -> str | None:
    return "unparseable expression" if "bad" in expression else None


# ------------------------------------------------------------------ DISABLED mode
def test_agent_without_router_returns_disabled_without_calling_model() -> None:
    agent = ResearchAgent(None, validate)
    result = agent.run(research_input())
    assert result.output is None
    assert result.ok is False
    assert result.record.status == AgentStatus.DISABLED
    assert result.record.steps == 0


def test_agent_with_enabled_false_does_not_call_the_model() -> None:
    scripted = ScriptedCompletion([{"proposals": [proposal()]}])
    agent = ResearchAgent(make_router(scripted), validate, enabled=False)
    result = agent.run(research_input())
    assert result.record.status == AgentStatus.DISABLED
    assert result.output is None
    assert scripted.calls == []


def test_disabled_run_is_still_recorded() -> None:
    records: list[AgentRunRecord] = []
    agent = RiskAgent(None, recorder=records.append)
    result = agent.run(RiskInput(strategy="s", as_of="2026-01-02", portfolio_summary={}))
    assert records == [result.record]


# --------------------------------------------------------------- recorder / tokens
def test_recorder_receives_record_with_tokens_accumulated_over_repairs() -> None:
    records: list[AgentRunRecord] = []
    scripted = ScriptedCompletion([
        {"proposals": [proposal(expression="ts_mean(bad, 20)")]},
        {"proposals": [proposal()]},
    ])
    agent = ResearchAgent(make_router(scripted), validate, recorder=records.append)
    result = agent.run(research_input())

    assert result.ok
    assert records == [result.record]
    assert result.record.model == "ollama/test-a"
    assert result.record.input_tokens == 20  # 10 per call, two calls
    assert result.record.output_tokens == 20
    assert result.record.prompt_version == "research.v1"
    assert result.record.output is not None


def test_recorder_that_raises_does_not_break_the_run() -> None:
    def boom(_: AgentRunRecord) -> None:
        raise RuntimeError("audit sink down")

    scripted = ScriptedCompletion([{"proposals": [proposal()]}])
    agent = ResearchAgent(make_router(scripted), validate, recorder=boom)
    result = agent.run(research_input())
    assert result.ok
    assert result.output is not None


# ------------------------------------------------------------------ error statuses
def test_all_models_failing_yields_error_status() -> None:
    scripted = ScriptedCompletion([RuntimeError("provider down")])
    agent = ResearchAgent(make_router(scripted), validate)
    result = agent.run(research_input())
    assert result.output is None
    assert result.record.status == AgentStatus.ERROR
    assert "provider down" in (result.record.error or "")


def test_budget_exhaustion_yields_budget_exceeded_status() -> None:
    router = make_router(ScriptedCompletion([]), models=("openai/gpt-x",))
    agent = ResearchAgent(router, validate)
    result = agent.run(research_input())
    assert result.output is None
    assert result.record.status == AgentStatus.BUDGET_EXCEEDED
    assert "no budget" in (result.record.error or "")


# ------------------------------------------------------------------------- Tool
class StatsArgs(BaseModel):
    factor: str


class StatsResult(BaseModel):
    factor: str
    ic_mean: float


def test_tool_returns_json_for_dict_result() -> None:
    tool = Tool("stats", "d", StatsArgs, lambda a: {"factor": a.factor, "ic": 0.1})
    assert tool.run({"factor": "mom"}) == '{"factor": "mom", "ic": 0.1}'


def test_tool_serialises_pydantic_result() -> None:
    tool = Tool("stats", "d", StatsArgs, lambda a: StatsResult(factor=a.factor, ic_mean=0.2))
    assert tool.run({"factor": "mom"}) == StatsResult(factor="mom", ic_mean=0.2).model_dump_json()


def test_tool_passes_string_result_through() -> None:
    tool = Tool("stats", "d", StatsArgs, lambda a: f"ok {a.factor}")
    assert tool.run({"factor": "mom"}) == "ok mom"


def test_tool_invalid_args_become_error_observation() -> None:
    tool = Tool("stats", "d", StatsArgs, lambda a: a.factor)
    obs = tool.run({"wrong": 1})
    assert obs.startswith("ERROR: invalid arguments for stats")


def test_tool_exception_becomes_error_observation() -> None:
    def broken(_: StatsArgs) -> str:
        raise ValueError("no data")

    obs = Tool("stats", "d", StatsArgs, broken).run({"factor": "mom"})
    assert obs == "ERROR: stats failed: ValueError: no data"


def test_tool_signature_lists_name_description_and_schema() -> None:
    sig = Tool("stats", "IC stats", StatsArgs, lambda a: a).signature()
    assert sig.startswith("- stats: IC stats")
    assert '"factor"' in sig


def test_tool_is_frozen() -> None:
    tool = Tool("stats", "d", StatsArgs, lambda a: a)
    with pytest.raises(AttributeError):
        tool.name = "other"  # type: ignore[misc]
