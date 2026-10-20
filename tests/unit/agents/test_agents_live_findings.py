"""Regression tests for issues found in the first live qwen2.5:7b run."""
from __future__ import annotations

from aqp.agents.agents import ResearchAgent, SupervisorAgent, feasible_families
from aqp.agents.schemas import (
    FactorProposal,
    ResearchInput,
    ResearchOutput,
    ResearchPlan,
    ResearchTheme,
    SupervisorInput,
)
from aqp.core.schemas import FactorFamily

PRICE_FIELDS = ["adj_close", "open", "close", "volume", "ret_1d"]
RATIONALE = "Investors under-react to slowly diffusing information about firm prospects."


def _research_input(fields: list[str], fund: list[str]) -> ResearchInput:
    return ResearchInput(theme="t", n_proposals=1, available_fields=fields,
                         fundamental_fields=fund, operator_catalog="")


def test_price_only_factor_cannot_be_labelled_growth() -> None:
    agent = ResearchAgent(None, lambda _e: None)
    out = ResearchOutput(proposals=[FactorProposal(
        name="growth_opportunity", expression="rank(ts_mean(adj_close / open, 21))",
        family=FactorFamily.GROWTH, rationale=RATIONALE)])
    problems = agent.check(out, _research_input(PRICE_FIELDS, []))
    assert any("requires a fundamental field" in p for p in problems)


def test_fundamental_factor_labelled_value_is_fine() -> None:
    agent = ResearchAgent(None, lambda _e: None)
    out = ResearchOutput(proposals=[FactorProposal(
        name="cheap", expression="rank(book_to_market)", family=FactorFamily.VALUE,
        rationale=RATIONALE)])
    fields = [*PRICE_FIELDS, "book_to_market"]
    assert agent.check(out, _research_input(fields, ["book_to_market"])) == []


def test_supervisor_rejects_infeasible_family_theme() -> None:
    fams = feasible_families(PRICE_FIELDS)
    assert "growth" not in fams and "momentum" in fams
    inp = SupervisorInput(registry_stats={}, available_fields=PRICE_FIELDS,
                          feasible_families=fams, max_themes=2)
    bad = ResearchPlan(themes=[ResearchTheme(theme="Explore the growth family", n_proposals=2,
                                             why="unexplored")])
    good = ResearchPlan(themes=[ResearchTheme(theme="Volatility-scaled momentum",
                                              n_proposals=2, why="diversifies reversal")])
    agent = SupervisorAgent(None)
    assert agent.check(bad, inp) and not agent.check(good, inp)
