"""Agent input/output models. Outputs are what the LLM must produce (kept small and
flat so 3B-14B local models can fill them reliably)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from aqp.core.schemas import FactorFamily


# ------------------------------------------------------------------ research
class FactorSummary(BaseModel):
    name: str
    expression: str
    family: str
    status: str
    ic_mean: float | None = None
    ic_tstat: float | None = None
    passed: bool | None = None


class ResearchInput(BaseModel):
    theme: str = Field(description="Research direction from the supervisor or a human")
    n_proposals: int = Field(default=3, ge=1, le=10)
    available_fields: list[str]
    fundamental_fields: list[str] = Field(default_factory=list)  # subset of available_fields
    operator_catalog: str
    existing_factors: list[FactorSummary] = Field(default_factory=list)
    rejected_attempts: list[dict[str, str]] = Field(default_factory=list)  # {expression, reason}


class FactorProposal(BaseModel):
    name: str = Field(description="snake_case, starts with a letter, <= 40 chars")
    expression: str = Field(
        description="Factor DSL expression; higher value = higher expected return")
    family: FactorFamily
    rationale: str = Field(description="Economic mechanism in 1-3 sentences")


class ResearchOutput(BaseModel):
    proposals: list[FactorProposal] = Field(min_length=1, max_length=10)


# -------------------------------------------------------------------- critic
class CriticInput(BaseModel):
    factor: FactorProposal
    evaluation: dict[str, Any]  # FactorEvaluation as JSON (in-sample only)
    max_corr_to_existing: float | None = None
    lookahead_flags: list[str] = Field(default_factory=list)  # from deterministic checks
    n_trials_in_family: int = 1


class CriticIssue(BaseModel):
    category: Literal["lookahead", "data_snooping", "economic_plausibility", "redundancy",
                      "implementation", "costs_capacity", "other"]
    severity: Literal["low", "medium", "high"]
    detail: str


class CriticVerdict(BaseModel):
    verdict: Literal["accept", "reject", "revise"]
    issues: list[CriticIssue] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    suggested_revision: str | None = Field(default=None, description="Revised DSL expression")


# -------------------------------------------------------------------- signal
class SignalInput(BaseModel):
    candidates: list[FactorSummary]
    correlations: dict[str, dict[str, float]] = Field(default_factory=dict)
    objective: str = "maximise out-of-sample risk-adjusted return net of costs"


class SignalProposal(BaseModel):
    name: str
    factors: list[str] = Field(min_length=1, max_length=8)
    weighting: Literal["equal", "ic_weighted", "ridge"]
    neutralize: list[Literal["sector", "beta"]] = Field(default=["sector"])
    rationale: str


# ---------------------------------------------------------------------- risk
class RiskInput(BaseModel):
    strategy: str
    as_of: str
    portfolio_summary: dict[str, Any]  # gross, net, vol, beta, top positions, sector nets
    breaches: list[dict[str, Any]] = Field(default_factory=list)
    regime: dict[str, float] = Field(default_factory=dict)  # decision-layer choice probs
    limits: dict[str, Any] = Field(default_factory=dict)  # RiskLimits incl. vol target
    risk_decomposition: dict[str, float] = Field(default_factory=dict)


class RiskReport(BaseModel):
    summary: str = Field(max_length=1500)
    concerns: list[str] = Field(default_factory=list, max_length=10)
    recommend_human_review: bool
    # Advisory only: the risk agent can never change limits or weights.


# ----------------------------------------------------------------- reporting
class ReportInput(BaseModel):
    as_of: str
    sections: dict[str, Any]


class Memo(BaseModel):
    title: str
    markdown: str = Field(max_length=8000)


# ------------------------------------------------------------------- triage
class TriageInput(BaseModel):
    issues: list[dict[str, Any]]


class TriageAction(BaseModel):
    symbol: str | None = None
    check: str
    action: Literal["ignore", "exclude_symbol", "refetch", "manual_review"]
    reason: str


class TriageOutput(BaseModel):
    summary: str
    actions: list[TriageAction] = Field(default_factory=list)


# ---------------------------------------------------------------- supervisor
class SupervisorInput(BaseModel):
    registry_stats: dict[str, Any]
    available_fields: list[str] = Field(default_factory=list)
    feasible_families: list[str] = Field(default_factory=list)
    recent_outcomes: list[dict[str, Any]] = Field(default_factory=list)
    budget_note: str = "free models only"
    max_themes: int = Field(default=3, ge=1, le=10)


class ResearchTheme(BaseModel):
    theme: str
    n_proposals: int = Field(ge=1, le=10)
    why: str


class ResearchPlan(BaseModel):
    themes: list[ResearchTheme] = Field(min_length=1, max_length=10)
