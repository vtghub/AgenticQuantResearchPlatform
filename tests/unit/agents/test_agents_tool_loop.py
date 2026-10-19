"""SignalAgent (ToolAgent): tool calls, observations, error observations and final checks."""

from __future__ import annotations

from typing import Any

from conftest import with_defaults
from pydantic import BaseModel

from aqp.agents.agents import SignalAgent
from aqp.agents.base import Tool
from aqp.agents.schemas import FactorSummary, SignalInput
from aqp.core.schemas import AgentRunRecord, AgentStatus
from aqp.llm.config import AgentConfig, LLMConfig, TierConfig
from aqp.llm.fake import ScriptedCompletion
from aqp.llm.ratelimit import RateLimiter
from aqp.llm.router import BudgetTracker, LLMRouter


class StatsArgs(BaseModel):
    factor: str


def factor_stats(args: StatsArgs) -> dict[str, Any]:
    return {"factor": args.factor, "ic_mean": 0.05}


def broken(_: StatsArgs) -> str:
    raise RuntimeError("boom")


def stats_tool() -> Tool:
    return Tool("factor_stats", "IC statistics for one factor", StatsArgs, factor_stats)


def make_router(scripted: ScriptedCompletion,
                agents: dict[str, AgentConfig] | None = None) -> LLMRouter:
    tier = TierConfig(models=["ollama/test-a"])
    cfg = LLMConfig(
        tiers={"reasoning": tier, "coding": tier, "light": tier},
        agents=with_defaults(agents),
        rate_limits={},
        cache_responses=False,
    )
    return LLMRouter(cfg, completion_fn=scripted, limiter=RateLimiter({}),
                     budget=BudgetTracker(0.0))


def signal_input() -> SignalInput:
    return SignalInput(
        candidates=[
            FactorSummary(name="mom_20", expression="ts_mean(close, 20)",
                          family="momentum", status="candidate", ic_mean=0.03),
            FactorSummary(name="rev_5", expression="-ts_mean(close, 5)",
                          family="reversal", status="candidate", ic_mean=0.02),
        ],
        correlations={"mom_20": {"rev_5": -0.1}},
    )


def final(factors: list[str] | None = None) -> dict[str, Any]:
    return {
        "name": "blend_a",
        "factors": factors or ["mom_20", "rev_5"],
        "weighting": "equal",
        "neutralize": ["sector"],
        "rationale": "Momentum and reversal are weakly correlated so the blend diversifies.",
    }


def tool_call(tool: str | None, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"thought": "check stats", "action": "tool", "tool": tool, "args": args or {}}


def observations(messages: list[dict[str, str]]) -> list[str]:
    return [m["content"] for m in messages if m["content"].startswith("Observation:")]


# ------------------------------------------------------------------- happy path
def test_tool_call_then_final_answer_is_ok() -> None:
    scripted = ScriptedCompletion([
        tool_call("factor_stats", {"factor": "mom_20"}),
        {"action": "final", "final": final()},
    ])
    agent = SignalAgent(make_router(scripted), [stats_tool()])
    result = agent.run(signal_input())

    assert result.ok
    assert result.output is not None
    assert result.output.factors == ["mom_20", "rev_5"]
    assert result.record.status == AgentStatus.OK
    assert result.record.steps == 2
    assert result.record.tool_calls == ["factor_stats"]
    assert result.feedback == []


def test_tool_observation_is_appended_to_next_request() -> None:
    scripted = ScriptedCompletion([
        tool_call("factor_stats", {"factor": "mom_20"}),
        {"action": "final", "final": final()},
    ])
    SignalAgent(make_router(scripted), [stats_tool()]).run(signal_input())
    obs = observations(scripted.calls[1]["messages"])
    assert len(obs) == 1
    assert '"ic_mean": 0.05' in obs[0]
    assert '"factor": "mom_20"' in obs[0]


def test_system_prompt_lists_registered_tools() -> None:
    scripted = ScriptedCompletion([{"action": "final", "final": final()}])
    SignalAgent(make_router(scripted), [stats_tool()]).run(signal_input())
    system = scripted.calls[0]["messages"][0]["content"]
    assert "## Tools" in system
    assert "factor_stats" in system


def test_step_schema_only_admits_registered_tool_names() -> None:
    scripted = ScriptedCompletion([{"action": "final", "final": final()}])
    agent = SignalAgent(make_router(scripted), [stats_tool()])
    step_model = agent._step_model()
    assert step_model(action="tool", tool="factor_stats").tool == "factor_stats"


# ------------------------------------------------------------- invalid tool args
def test_invalid_tool_args_produce_error_observation_not_exception() -> None:
    scripted = ScriptedCompletion([
        tool_call("factor_stats", {"wrong_field": 1}),
        {"action": "final", "final": final()},
    ])
    result = SignalAgent(make_router(scripted), [stats_tool()]).run(signal_input())
    assert result.ok
    obs = observations(scripted.calls[1]["messages"])
    assert obs and obs[0].startswith("Observation:\nERROR: invalid arguments for factor_stats")


def test_tool_exception_produces_error_observation_and_loop_continues() -> None:
    scripted = ScriptedCompletion([
        tool_call("broken", {"factor": "mom_20"}),
        {"action": "final", "final": final()},
    ])
    tools = [Tool("broken", "always fails", StatsArgs, broken)]
    result = SignalAgent(make_router(scripted), tools).run(signal_input())
    assert result.ok
    obs = observations(scripted.calls[1]["messages"])
    assert "ERROR: broken failed: RuntimeError: boom" in obs[0]


# -------------------------------------------------------------- unknown tool
def test_null_tool_name_yields_error_observation_and_loop_continues() -> None:
    scripted = ScriptedCompletion([
        tool_call(None),
        {"action": "final", "final": final()},
    ])
    result = SignalAgent(make_router(scripted), [stats_tool()]).run(signal_input())
    assert result.ok
    assert result.record.tool_calls == []
    obs = observations(scripted.calls[1]["messages"])
    assert "ERROR: unknown tool None" in obs[0]
    assert "factor_stats" in obs[0]


def test_unregistered_tool_name_yields_error_observation() -> None:
    # A hallucinated tool name is returned as an ERROR observation listing real tools.
    scripted = ScriptedCompletion([
        tool_call("does_not_exist"),
        {"action": "final", "final": final()},
    ])
    result = SignalAgent(make_router(scripted), [stats_tool()]).run(signal_input())
    assert result.ok
    assert result.record.tool_calls == []
    obs = scripted.calls[1]["messages"][-1]["content"]
    assert "unknown tool" in obs and "factor_stats" in obs


# ----------------------------------------------------------- final-answer checks
def test_final_referencing_unknown_factor_triggers_feedback_and_repair() -> None:
    scripted = ScriptedCompletion([
        {"action": "final", "final": final(["mom_20", "ghost"])},
        {"action": "final", "final": final(["mom_20", "rev_5"])},
    ])
    result = SignalAgent(make_router(scripted), [stats_tool()]).run(signal_input())
    assert result.ok
    assert result.record.steps == 2
    assert result.feedback == ["unknown factor 'ghost'"]
    repair = scripted.calls[1]["messages"][-1]["content"]
    assert "Problems with your final answer" in repair
    assert "unknown factor 'ghost'" in repair


def test_final_without_final_payload_asks_for_it() -> None:
    scripted = ScriptedCompletion([
        {"action": "final", "final": None},
        {"action": "final", "final": final()},
    ])
    result = SignalAgent(make_router(scripted), [stats_tool()]).run(signal_input())
    assert result.ok
    assert "action='final' requires 'final'." in scripted.calls[1]["messages"][-1]["content"]


# ------------------------------------------------------------------ step limit
def test_step_limit_reached_without_final_is_not_ok() -> None:
    scripted = ScriptedCompletion([
        tool_call("factor_stats", {"factor": "mom_20"}),
        tool_call("factor_stats", {"factor": "rev_5"}),
    ])
    agents = {"signal": AgentConfig(tier="coding", max_steps=2, max_retries=0)}
    result = SignalAgent(make_router(scripted, agents), [stats_tool()]).run(signal_input())
    assert result.ok is False
    assert result.output is None
    assert result.record.status == AgentStatus.ERROR
    assert result.record.steps == 2
    assert result.record.error == "step limit reached without an accepted final answer"
    assert result.record.tool_calls == ["factor_stats", "factor_stats"]


# ---------------------------------------------------------- audit and disabled
def test_recorder_sees_tokens_accumulated_across_tool_steps() -> None:
    records: list[AgentRunRecord] = []
    scripted = ScriptedCompletion([
        tool_call("factor_stats", {"factor": "mom_20"}),
        {"action": "final", "final": final()},
    ])
    agent = SignalAgent(make_router(scripted), [stats_tool()], recorder=records.append)
    result = agent.run(signal_input())
    assert records == [result.record]
    assert result.record.input_tokens == 20
    assert result.record.output_tokens == 20
    assert result.record.model == "ollama/test-a"


def test_tool_agent_disabled_without_router_makes_no_calls() -> None:
    result = SignalAgent(None, [stats_tool()]).run(signal_input())
    assert result.record.status == AgentStatus.DISABLED
    assert result.output is None
