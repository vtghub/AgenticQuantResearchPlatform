"""Concrete agents: deterministic domain checks and the repair loop for each."""

from __future__ import annotations

from typing import Any

from conftest import with_defaults

from aqp.agents.agents import (
    CriticAgent,
    ReportingAgent,
    ResearchAgent,
    RiskAgent,
    SupervisorAgent,
)
from aqp.agents.schemas import (
    CriticInput,
    CriticVerdict,
    FactorProposal,
    FactorSummary,
    ResearchInput,
    ResearchOutput,
    ResearchPlan,
    RiskInput,
    RiskReport,
    SupervisorInput,
)
from aqp.core.schemas import AgentRunRecord, AgentStatus
from aqp.llm.config import AgentConfig, LLMConfig, TierConfig
from aqp.llm.fake import ScriptedCompletion
from aqp.llm.ratelimit import RateLimiter
from aqp.llm.router import BudgetTracker, LLMRouter

GOOD_RATIONALE = "Persistent price trends keep drifting as investors underreact to news."


def make_router(scripted: ScriptedCompletion, agents: dict[str, AgentConfig] | None = None,
                ) -> LLMRouter:
    tier = TierConfig(models=["ollama/test-a"])
    cfg = LLMConfig(
        tiers={"reasoning": tier, "coding": tier, "light": tier},
        agents=with_defaults(agents),
        rate_limits={},
        cache_responses=False,
    )
    return LLMRouter(cfg, completion_fn=scripted, limiter=RateLimiter({}),
                     budget=BudgetTracker(0.0))


def validate(expression: str) -> str | None:
    return "unparseable expression" if "bad" in expression else None


def prop(name: str = "mom_20", expression: str = "ts_mean(close, 20)",
         rationale: str = GOOD_RATIONALE) -> dict[str, Any]:
    return {"name": name, "expression": expression, "family": "momentum",
            "rationale": rationale}


def fprop(**kwargs: Any) -> FactorProposal:
    return FactorProposal.model_validate(prop(**kwargs))


def research_input(n: int = 1, existing: list[FactorSummary] | None = None) -> ResearchInput:
    return ResearchInput(
        theme="momentum",
        n_proposals=n,
        available_fields=["close", "volume"],
        operator_catalog="ts_mean(x, n): rolling mean",
        existing_factors=existing or [],
    )


def research_out(*proposals: dict[str, Any]) -> ResearchOutput:
    return ResearchOutput.model_validate({"proposals": list(proposals)})


# --------------------------------------------------------------- ResearchAgent.check
def test_research_check_accepts_clean_output() -> None:
    agent = ResearchAgent(None, validate)
    assert agent.check(research_out(prop()), research_input()) == []


def test_research_check_wrong_count() -> None:
    agent = ResearchAgent(None, validate)
    problems = agent.check(research_out(prop()), research_input(n=2))
    assert problems == ["expected 2 proposals, got 1"]


def test_research_check_rejects_bad_names() -> None:
    agent = ResearchAgent(None, validate)
    for bad in ("1abc", "X", "Bad-Name"):
        problems = agent.check(research_out(prop(name=bad)), research_input())
        assert any(f"'{bad}': name must match" in p for p in problems), bad


def test_research_check_duplicate_names_within_output() -> None:
    agent = ResearchAgent(None, validate)
    out = research_out(prop(name="mom_20", expression="ts_mean(close, 5)"),
                       prop(name="mom_20", expression="ts_mean(close, 10)"))
    problems = agent.check(out, research_input(n=2))
    assert problems == ["'mom_20': name already used"]


def test_research_check_name_clashes_with_existing_factor() -> None:
    existing = [FactorSummary(name="mom_20", expression="ts_mean(volume, 20)",
                              family="momentum", status="candidate")]
    agent = ResearchAgent(None, validate)
    problems = agent.check(research_out(prop()), research_input(existing=existing))
    assert problems == ["'mom_20': name already used"]


def test_research_check_duplicate_expression_ignores_whitespace() -> None:
    existing = [FactorSummary(name="old", expression="ts_mean(close,20)",
                              family="momentum", status="candidate")]
    agent = ResearchAgent(None, validate)
    problems = agent.check(
        research_out(prop(expression="ts_mean(close, 20)")), research_input(existing=existing)
    )
    assert problems == ["'mom_20': duplicates an existing factor expression"]


def test_research_check_invalid_expression_uses_validator_message() -> None:
    agent = ResearchAgent(None, validate)
    problems = agent.check(research_out(prop(expression="ts_mean(bad, 20)")), research_input())
    assert len(problems) == 1
    assert "invalid expression `ts_mean(bad, 20)`" in problems[0]
    assert "unparseable expression" in problems[0]


def test_research_check_short_rationale() -> None:
    agent = ResearchAgent(None, validate)
    problems = agent.check(research_out(prop(rationale="Momentum works.")), research_input())
    assert problems == ["'mom_20': rationale must explain the economic mechanism"]


# ----------------------------------------------------------- ResearchAgent repair loop
def test_research_repair_loop_fixes_invalid_expression() -> None:
    scripted = ScriptedCompletion([
        {"proposals": [prop(expression="ts_mean(bad, 20)")]},
        {"proposals": [prop(expression="ts_mean(close, 20)")]},
    ])
    records: list[AgentRunRecord] = []
    agent = ResearchAgent(make_router(scripted), validate, recorder=records.append)
    result = agent.run(research_input())

    assert result.ok
    assert result.output is not None
    assert result.output.proposals[0].expression == "ts_mean(close, 20)"
    assert result.record.status == AgentStatus.OK
    assert result.record.steps == 2
    assert len(result.feedback) == 1
    assert "invalid expression" in result.feedback[0]
    assert len(scripted.calls) == 2
    repair_msg = scripted.calls[1]["messages"][-1]
    assert repair_msg["role"] == "user"
    assert "Your answer has these problems" in repair_msg["content"]
    assert "invalid expression" in repair_msg["content"]
    assert records == [result.record]


def test_research_persistent_failure_ends_invalid_output_after_max_steps() -> None:
    bad = {"proposals": [prop(expression="ts_mean(bad, 20)")]}
    scripted = ScriptedCompletion([bad, bad, bad])
    agents = {"research": AgentConfig(tier="reasoning", max_steps=3, max_retries=0)}
    agent = ResearchAgent(make_router(scripted, agents), validate)
    result = agent.run(research_input())

    assert result.output is None
    assert result.ok is False
    assert result.record.status == AgentStatus.INVALID_OUTPUT
    assert result.record.steps == 3
    assert result.record.output is None
    assert len(scripted.calls) == 3
    assert len(result.feedback) == 3


def test_research_output_is_recorded_with_prompt_version() -> None:
    scripted = ScriptedCompletion([{"proposals": [prop()]}])
    agent = ResearchAgent(make_router(scripted), validate)
    result = agent.run(research_input())
    assert result.record.prompt_version == "research.v1"
    assert result.record.agent == "research"
    assert result.record.output == {"proposals": [prop()]}


# ----------------------------------------------------------------------- Critic
def critic_input() -> CriticInput:
    return CriticInput(factor=fprop(), evaluation={"ic_mean": 0.02})


def test_critic_revise_requires_suggested_revision() -> None:
    agent = CriticAgent(None)
    verdict = CriticVerdict(verdict="revise", confidence=0.5)
    assert agent.check(verdict, critic_input()) == ["verdict 'revise' requires suggested_revision"]


def test_critic_revise_with_revision_passes() -> None:
    agent = CriticAgent(None)
    verdict = CriticVerdict(verdict="revise", confidence=0.5,
                            suggested_revision="ts_mean(close, 10)")
    assert agent.check(verdict, critic_input()) == []


def test_critic_reject_requires_issues() -> None:
    agent = CriticAgent(None)
    verdict = CriticVerdict(verdict="reject", confidence=0.9)
    assert agent.check(verdict, critic_input()) == ["verdict 'reject' requires at least one issue"]


def test_critic_accept_needs_nothing() -> None:
    agent = CriticAgent(None)
    assert agent.check(CriticVerdict(verdict="accept", confidence=0.8), critic_input()) == []


def test_critic_checks_suggested_revision_when_validator_given() -> None:
    agent = CriticAgent(None, validate)
    verdict = CriticVerdict(verdict="revise", confidence=0.5, suggested_revision="bad(x)")
    problems = agent.check(verdict, critic_input())
    assert problems == ["suggested_revision is invalid: unparseable expression"]


def test_critic_run_repairs_reject_without_issues() -> None:
    scripted = ScriptedCompletion([
        {"verdict": "reject", "issues": [], "confidence": 0.9},
        {"verdict": "reject", "confidence": 0.9,
         "issues": [{"category": "lookahead", "severity": "high",
                     "detail": "uses future close"}]},
    ])
    result = CriticAgent(make_router(scripted)).run(critic_input())
    assert result.ok
    assert result.record.steps == 2
    assert result.output is not None
    assert result.output.verdict == "reject"


# ------------------------------------------------------------------------- Risk
def risk_input(breaches: list[dict[str, Any]]) -> RiskInput:
    return RiskInput(strategy="mom", as_of="2026-01-02", portfolio_summary={}, breaches=breaches)


def test_risk_hard_breach_requires_human_review() -> None:
    agent = RiskAgent(None)
    report = RiskReport(summary="gross over limit", recommend_human_review=False)
    problems = agent.check(report, risk_input([{"severity": "hard", "limit": "gross"}]))
    assert problems == ["there are HARD limit breaches; recommend_human_review must be true"]


def test_risk_hard_breach_with_review_passes() -> None:
    agent = RiskAgent(None)
    report = RiskReport(summary="gross over limit", recommend_human_review=True)
    assert agent.check(report, risk_input([{"severity": "hard"}])) == []


def test_risk_soft_breach_does_not_force_review() -> None:
    agent = RiskAgent(None)
    report = RiskReport(summary="beta drift", recommend_human_review=False)
    assert agent.check(report, risk_input([{"severity": "soft"}])) == []


def test_risk_run_repairs_missing_review_flag() -> None:
    scripted = ScriptedCompletion([
        {"summary": "gross over limit", "recommend_human_review": False},
        {"summary": "gross over limit", "recommend_human_review": True,
         "concerns": ["gross"]},
    ])
    result = RiskAgent(make_router(scripted)).run(risk_input([{"severity": "hard"}]))
    assert result.ok
    assert result.record.steps == 2
    assert result.output is not None
    assert result.output.recommend_human_review is True


# ------------------------------------------------------- simple agents (smoke + check)
def test_supervisor_rejects_too_many_themes() -> None:
    agent = SupervisorAgent(None)
    plan = ResearchPlan.model_validate({"themes": [
        {"theme": "a", "n_proposals": 1, "why": "x"},
        {"theme": "b", "n_proposals": 1, "why": "y"},
    ]})
    inp = SupervisorInput(registry_stats={}, max_themes=1)
    assert agent.check(plan, inp) == ["at most 1 themes allowed"]


def test_reporting_agent_runs_and_returns_memo() -> None:
    scripted = ScriptedCompletion([{"title": "Daily memo", "markdown": "# Memo\n\nAll good."}])
    from aqp.agents.schemas import ReportInput

    agent = ReportingAgent(make_router(scripted))
    result = agent.run(ReportInput(as_of="2026-01-02", sections={"risk": {"gross": 1.0}}))
    assert result.ok
    assert result.output is not None
    assert result.output.title == "Daily memo"
    assert "2026-01-02" in scripted.calls[0]["messages"][1]["content"]
