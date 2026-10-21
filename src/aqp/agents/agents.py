"""Concrete agents. Each is narrow: one job, typed output, deterministic checks.

Engines are injected as callables so this module has no import-time dependency
on the quant packages (and tests can stub them).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from aqp.agents.base import Agent, RunRecorder, Tool, ToolAgent
from aqp.agents.schemas import (
    CriticInput,
    CriticVerdict,
    Memo,
    ReportInput,
    ResearchInput,
    ResearchOutput,
    ResearchPlan,
    RiskInput,
    RiskReport,
    SignalInput,
    SignalProposal,
    SupervisorInput,
    TriageInput,
    TriageOutput,
)
from aqp.llm.router import LLMRouter

ExpressionValidator = Callable[[str], str | None]  # returns error message or None
_NAME = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
_IDENT = re.compile(r"[a-z_][a-z0-9_]*")

#: Families whose economic story is about fundamentals; a factor labelled with one
#: of these must actually use a fundamental field (caught a live mislabel: price-only
#: expressions sold as "growth").
FUNDAMENTAL_FAMILIES = frozenset({"value", "quality", "growth"})
FUNDAMENTAL_FIELDS = frozenset({
    "book_to_market", "earnings_yield", "gross_profitability", "roe", "asset_growth",
    "accruals", "market_cap", "shares_outstanding",
})


def feasible_families(fields: list[str]) -> list[str]:
    """Families that can be expressed with these fields."""
    from aqp.core.schemas import FactorFamily

    has_fund = bool(FUNDAMENTAL_FIELDS & set(fields))
    return [f.value for f in FactorFamily
            if has_fund or f.value not in FUNDAMENTAL_FAMILIES | {"size", "macro"}]


def _dump(obj: object) -> str:
    return json.dumps(obj, indent=1, default=str)


class ResearchAgent(Agent[ResearchInput, ResearchOutput]):
    """Proposes new factor hypotheses as DSL expressions (reasoning tier)."""

    name = "research"
    prompt_name = "research"
    output_type = ResearchOutput

    def __init__(self, router: LLMRouter | None, validate_expression: ExpressionValidator, *,
                 enabled: bool = True, recorder: RunRecorder | None = None) -> None:
        super().__init__(router, enabled=enabled, recorder=recorder)
        self.validate_expression = validate_expression

    def render(self, inp: ResearchInput) -> str:
        # Compact on purpose: small local models slow down sharply with long prompts. Only
        # candidates carry their statistics; the rest need just name, formula and status so
        # the model can avoid duplicating them.
        existing = [
            f"{f.name}: {f.expression} [{f.status}"
            + (f", t={f.ic_tstat:.1f}" if f.status == "candidate" and f.ic_tstat is not None
               else "") + "]"
            for f in inp.existing_factors
        ]
        return (
            f"Research theme: {inp.theme}\n"
            f"Propose exactly {inp.n_proposals} NEW cross-sectional equity factors.\n\n"
            f"Available data fields: {', '.join(inp.available_fields)}\n"
            f"Fundamental fields among them: {', '.join(inp.fundamental_fields) or 'NONE'}\n"
            "Families value/quality/growth REQUIRE a fundamental field; price/volume-only "
            "ideas must be labelled momentum, reversal, low_vol, liquidity or other.\n\n"
            f"DSL operators:\n{inp.operator_catalog}\n\n"
            f"Existing factors (do not duplicate):\n" + ("\n".join(existing) or "(none)") +
            "\n\nPreviously rejected attempts (learn from the reasons):\n" +
            (_dump(inp.rejected_attempts) if inp.rejected_attempts else "(none)")
        )

    def check(self, out: ResearchOutput, inp: ResearchInput) -> list[str]:
        problems: list[str] = []
        existing_exprs = {f.expression.replace(" ", "") for f in inp.existing_factors}
        existing_names = {f.name for f in inp.existing_factors}
        seen: set[str] = set()
        if len(out.proposals) != inp.n_proposals:
            problems.append(f"expected {inp.n_proposals} proposals, got {len(out.proposals)}")
        for p in out.proposals:
            if not _NAME.match(p.name):
                problems.append(f"'{p.name}': name must match {_NAME.pattern}")
            if p.name in existing_names or p.name in seen:
                problems.append(f"'{p.name}': name already used")
            seen.add(p.name)
            if p.expression.replace(" ", "") in existing_exprs:
                problems.append(f"'{p.name}': duplicates an existing factor expression")
            err = self.validate_expression(p.expression)
            if err:
                problems.append(f"'{p.name}': invalid expression `{p.expression}`: {err}")
            used = set(_IDENT.findall(p.expression))
            if p.family.value in FUNDAMENTAL_FAMILIES and not used & FUNDAMENTAL_FIELDS:
                problems.append(
                    f"'{p.name}': family '{p.family.value}' requires a fundamental field "
                    f"({', '.join(inp.fundamental_fields) or 'none available'}); a price/volume-"
                    "only factor must be labelled momentum, reversal, low_vol, liquidity or other")
            if len(p.rationale.split()) < 5:
                problems.append(f"'{p.name}': rationale must explain the economic mechanism")
        return problems


class CriticAgent(Agent[CriticInput, CriticVerdict]):
    """Adversarial reviewer of a factor's evidence (reasoning tier)."""

    name = "critic"
    prompt_name = "critic"
    output_type = CriticVerdict

    def __init__(self, router: LLMRouter | None,
                 validate_expression: ExpressionValidator | None = None, *,
                 enabled: bool = True, recorder: RunRecorder | None = None) -> None:
        super().__init__(router, enabled=enabled, recorder=recorder)
        self.validate_expression = validate_expression

    def render(self, inp: CriticInput) -> str:
        return (
            "Review this factor before it can become a candidate.\n"
            f"Factor: {inp.factor.model_dump_json()}\n"
            f"In-sample evaluation: {_dump(inp.evaluation)}\n"
            f"Max correlation to existing factors: {inp.max_corr_to_existing}\n"
            f"Automated look-ahead flags: {inp.lookahead_flags or 'none'}\n"
            f"Trials already run in this family (multiple testing): {inp.n_trials_in_family}"
        )

    def check(self, out: CriticVerdict, inp: CriticInput) -> list[str]:
        problems = []
        if out.verdict == "revise" and not out.suggested_revision:
            problems.append("verdict 'revise' requires suggested_revision")
        if out.verdict == "reject" and not out.issues:
            problems.append("verdict 'reject' requires at least one issue")
        if out.suggested_revision and self.validate_expression:
            err = self.validate_expression(out.suggested_revision)
            if err:
                problems.append(f"suggested_revision is invalid: {err}")
        return problems


class SignalAgent(ToolAgent[SignalInput, SignalProposal]):
    """Chooses a factor blend among validated candidates; may call backtest tools (coding tier)."""

    name = "signal"
    prompt_name = "signal"
    output_type = SignalProposal

    def render(self, inp: SignalInput) -> str:
        return (f"Objective: {inp.objective}\nCandidate factors:\n"
                + "\n".join(c.model_dump_json() for c in inp.candidates)
                + f"\nPairwise correlations: {_dump(inp.correlations)}")

    def check(self, out: SignalProposal, inp: SignalInput) -> list[str]:
        names = {c.name for c in inp.candidates}
        problems = [f"unknown factor '{f}'" for f in out.factors if f not in names]
        if len(set(out.factors)) != len(out.factors):
            problems.append("duplicate factors")
        if not _NAME.match(out.name):
            problems.append(f"name must match {_NAME.pattern}")
        return problems


class RiskAgent(Agent[RiskInput, RiskReport]):
    """Narrative risk review. Advisory only: cannot alter weights or limits."""

    name = "risk"
    prompt_name = "risk"
    output_type = RiskReport

    def render(self, inp: RiskInput) -> str:
        return (f"Strategy {inp.strategy} as of {inp.as_of}.\n"
                f"Portfolio: {_dump(inp.portfolio_summary)}\n"
                f"Limit breaches: {_dump(inp.breaches)}\n"
                f"Regime probabilities: {_dump(inp.regime)}\n"
                f"Risk limits and targets (compare against these numbers): "
                f"{_dump(inp.limits)}\n"
                f"Risk decomposition: {_dump(inp.risk_decomposition)}")

    def check(self, out: RiskReport, inp: RiskInput) -> list[str]:
        hard = [b for b in inp.breaches if b.get("severity") == "hard"]
        if hard and not out.recommend_human_review:
            return ["there are HARD limit breaches; recommend_human_review must be true"]
        return []


class ReportingAgent(Agent[ReportInput, Memo]):
    name = "reporting"
    prompt_name = "reporting"
    output_type = Memo

    def render(self, inp: ReportInput) -> str:
        return (f"Write the daily research & risk memo for {inp.as_of}.\n"
                f"Facts:\n{_dump(inp.sections)}")


class DataTriageAgent(Agent[TriageInput, TriageOutput]):
    name = "data_triage"
    prompt_name = "data_triage"
    output_type = TriageOutput

    def render(self, inp: TriageInput) -> str:
        return f"Data quality issues:\n{_dump(inp.issues[:200])}"


class SupervisorAgent(Agent[SupervisorInput, ResearchPlan]):
    name = "supervisor"
    prompt_name = "supervisor"
    output_type = ResearchPlan

    def render(self, inp: SupervisorInput) -> str:
        return (f"Plan the next research cycle (at most {inp.max_themes} themes).\n"
                f"Available data fields: {', '.join(inp.available_fields) or 'unknown'}\n"
                f"Families feasible with these fields: "
                f"{', '.join(inp.feasible_families) or 'any'}\n"
                f"Registry: {_dump(inp.registry_stats)}\n"
                f"Recent outcomes: {_dump(inp.recent_outcomes)}\nBudget: {inp.budget_note}")

    def check(self, out: ResearchPlan, inp: SupervisorInput) -> list[str]:
        problems = []
        if len(out.themes) > inp.max_themes:
            problems.append(f"at most {inp.max_themes} themes allowed")
        if inp.feasible_families:
            infeasible = sorted(FUNDAMENTAL_FAMILIES - set(inp.feasible_families))
            for t in out.themes:
                hit = [f for f in infeasible if f in t.theme.lower()]
                if hit:
                    problems.append(f"theme '{t.theme}' needs {hit} data that is not available; "
                                    f"choose from {inp.feasible_families}")
        return problems


__all__ = [
    "CriticAgent",
    "DataTriageAgent",
    "ExpressionValidator",
    "ReportingAgent",
    "ResearchAgent",
    "RiskAgent",
    "SignalAgent",
    "SupervisorAgent",
    "Tool",
]
