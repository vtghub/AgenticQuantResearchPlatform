"""Agentic factor research cycle.

    supervisor plan ─► research agent proposals ─► DSL validation (repair loop)
        ─► deterministic in-sample evaluation ─► redundancy check
        ─► decision: economic plausibility (typed, calibrated)
        ─► critic agent (adversarial review, may suggest one revision)
        ─► deterministic gate ─► registry (CANDIDATE | REJECTED + reason)
    candidates ─► signal agent (or deterministic fallback) ─► walk-forward backtest
        ─► decision: overfit risk ─► DRAFT strategy (human must activate)

Every LLM step has a deterministic fallback, so the cycle completes with agents
disabled; LLMs widen the search, they never bypass the statistical gates.
The final holdout window is never touched here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from aqp.agents.agents import FUNDAMENTAL_FIELDS, feasible_families
from aqp.agents.base import Tool
from aqp.agents.schemas import (
    CriticInput,
    FactorProposal,
    FactorSummary,
    ResearchInput,
    SignalInput,
    SupervisorInput,
)
from aqp.backtest import run_backtest
from aqp.core.errors import AQPError, DSLError
from aqp.core.logging import get_logger
from aqp.core.panel import PanelData
from aqp.core.schemas import (
    BacktestConfig,
    BacktestResult,
    FactorEvaluation,
    FactorFamily,
    FactorSpec,
    FactorStatus,
    PolicyAction,
    SignalSpec,
)
from aqp.factors import available_factors, evaluate_factor
from aqp.factors.registry import RegistryError
from aqp.features import describe_operators, evaluate
from aqp.orchestration.platform import Platform, bind_panel_fields
from aqp.signals import build_signal

log = get_logger(__name__)

FAMILY = "factor_research"
DEFAULT_THEMES = [
    "Short-horizon price reversal and liquidity provision effects",
    "Risk-adjusted momentum and trend quality",
    "Value and profitability interactions using point-in-time fundamentals",
    "Low-risk anomalies: volatility, beta and lottery-like payoffs",
]


class ResearchGates(BaseModel):
    """Deterministic acceptance gates (agents cannot loosen these)."""

    max_corr: float = Field(default=0.7, gt=0, le=1)
    min_tstat_without_critic: float = 3.0  # stricter bar when no LLM critic is available
    max_signal_factors: int = 5
    max_overfit_risk: float = 0.6


@dataclass
class FactorOutcome:
    name: str
    expression: str
    author: str
    status: FactorStatus
    reasons: list[str] = field(default_factory=list)
    ic_tstat: float | None = None
    max_corr: float | None = None
    critic: str | None = None


@dataclass
class ResearchReport:
    in_sample_end: date
    themes: list[str]
    factors: list[FactorOutcome]
    candidates: list[str]
    signal: SignalSpec | None = None
    backtest: BacktestResult | None = None
    overfit_risk: float | None = None
    strategy_saved: bool = False
    agent_runs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_sample_end": self.in_sample_end.isoformat(),
            "themes": self.themes,
            "factors": [f.__dict__ | {"status": f.status.value} for f in self.factors],
            "candidates": self.candidates,
            "signal": self.signal.model_dump(mode="json") if self.signal else None,
            "backtest": self.backtest.model_dump(mode="json") if self.backtest else None,
            "overfit_risk": self.overfit_risk,
            "strategy_saved": self.strategy_saved,
            "agent_runs": self.agent_runs,
            "notes": self.notes,
        }


def split_holdout(panel: PanelData, holdout_frac: float) -> tuple[PanelData, pd.Timestamp]:
    """In-sample panel + first holdout date. The holdout tail is never used in research."""
    n = len(panel.dates)
    cut = max(1, int(n * (1 - holdout_frac)))
    holdout_start = panel.dates[min(cut, n - 1)]
    return panel.slice(end=panel.dates[cut - 1]), holdout_start


class ResearchCycle:
    def __init__(self, platform: Platform, gates: ResearchGates | None = None,
                 holdout_frac: float = 0.2) -> None:
        self.p = platform
        self.gates = gates or ResearchGates()
        self.holdout_frac = holdout_frac

    # ------------------------------------------------------------ public
    def run(self, panel: PanelData, *, n_proposals: int = 3, max_themes: int = 2,
            strategy_name: str = "research_blend") -> ResearchReport:
        ins, holdout_start = split_holdout(panel, self.holdout_frac)
        bind_panel_fields(self.p, ins)
        report = ResearchReport(in_sample_end=ins.dates[-1].date(), themes=[], factors=[],
                                candidates=[])
        self._seed_library(ins, report)
        report.themes = self._plan(max_themes, ins, report)
        for theme in report.themes:
            for proposal in self._propose(theme, n_proposals, ins, report):
                report.factors.append(self._vet(proposal, ins, report))
        report.candidates = [f.name for f in self.p.factor_registry.list(FactorStatus.CANDIDATE)]
        if report.candidates:
            self._build_strategy(ins, holdout_start, strategy_name, report)
        else:
            report.notes.append("no candidate factors; no strategy proposed")
        return report

    # ----------------------------------------------------------- library
    def _seed_library(self, ins: PanelData, report: ResearchReport) -> None:
        reg = self.p.factor_registry
        frozen = {f.name for f in reg.list()
                  if f.status in (FactorStatus.PROMOTED, FactorStatus.RETIRED)}
        for spec in available_factors(ins):
            if spec.name in frozen:  # promoted/retired factors are not re-screened here
                continue
            reg.register(spec)  # idempotent; library factors are re-screened on new data
            ev = self._evaluate(spec, ins)
            status = FactorStatus.CANDIDATE if ev.passed else FactorStatus.REJECTED
            self._set_status(spec.name, status, "; ".join(ev.notes) or "library screen")
            report.factors.append(FactorOutcome(spec.name, spec.expression, "library", status,
                                                list(ev.notes), ev.ic_tstat_nw))

    # -------------------------------------------------------------- plan
    def _plan(self, max_themes: int, ins: PanelData, report: ResearchReport) -> list[str]:
        reg = self.p.factor_registry
        all_f = reg.list()
        stats = {
            "by_status": pd.Series([f.status.value for f in all_f]).value_counts().to_dict(),
            "families_with_candidates": sorted({f.family.value for f in all_f
                                                if f.status == FactorStatus.CANDIDATE}),
            "all_families": [f.value for f in FactorFamily],
        }
        rejected = [{"name": f.name, "family": f.family.value}
                    for f in all_f if f.status == FactorStatus.REJECTED][-20:]
        res = self.p.supervisor_agent.run(SupervisorInput(
            registry_stats=stats, recent_outcomes=rejected, max_themes=max_themes,
            available_fields=ins.available_fields,
            feasible_families=feasible_families(ins.available_fields)))
        report.agent_runs.append(res.record.id)
        if res.ok and res.output is not None:
            return [t.theme for t in res.output.themes][:max_themes]
        report.notes.append(f"supervisor unavailable ({res.record.status}); default themes")
        offset = len(all_f) % len(DEFAULT_THEMES)  # rotate deterministically
        rotated = DEFAULT_THEMES[offset:] + DEFAULT_THEMES[:offset]
        return rotated[:max_themes]

    # ----------------------------------------------------------- propose
    def _propose(self, theme: str, n: int, ins: PanelData,
                 report: ResearchReport) -> list[FactorProposal]:
        reg = self.p.factor_registry
        summaries = []
        for f in reg.list():
            ev = reg.latest_evaluation(f.name)
            summaries.append(FactorSummary(
                name=f.name, expression=f.expression, family=f.family.value,
                status=f.status.value, ic_mean=ev.ic_mean if ev else None,
                ic_tstat=ev.ic_tstat_nw if ev else None, passed=ev.passed if ev else None))
        rejected = []
        for f in reg.list(FactorStatus.REJECTED):
            if f.author.startswith("agent"):
                ev = reg.latest_evaluation(f.name)
                reason = "; ".join(ev.notes) if ev and ev.notes else "failed gates"
                rejected.append({"expression": f.expression, "reason": reason[:120]})
        res = self.p.research_agent.run(ResearchInput(
            theme=theme, n_proposals=n, available_fields=ins.available_fields,
            fundamental_fields=sorted(FUNDAMENTAL_FIELDS & set(ins.available_fields)),
            operator_catalog=describe_operators(), existing_factors=summaries,
            rejected_attempts=rejected[-8:]))
        report.agent_runs.append(res.record.id)
        if not res.ok or res.output is None:
            report.notes.append(f"research agent produced nothing for '{theme}' "
                                f"({res.record.status}: {res.record.error or res.feedback[-1:]})")
            return []
        return res.output.proposals

    # -------------------------------------------------------------- vet
    def _vet(self, prop: FactorProposal, ins: PanelData,
             report: ResearchReport) -> FactorOutcome:
        reg = self.p.factor_registry
        spec = FactorSpec(name=prop.name, expression=prop.expression, family=prop.family,
                          rationale=prop.rationale, author="agent:research")
        out = FactorOutcome(spec.name, spec.expression, spec.author, FactorStatus.REJECTED)
        try:
            spec = reg.register(spec)
        except (DSLError, RegistryError) as exc:
            out.reasons.append(f"registration failed: {exc}")
            return out
        ev = self._evaluate(spec, ins)
        out.ic_tstat = ev.ic_tstat_nw
        out.max_corr = reg.max_corr(spec, ins)
        reasons = list(ev.notes) if not ev.passed else []
        if out.max_corr is not None and out.max_corr > self.gates.max_corr:
            reasons.append(f"redundant: max corr {out.max_corr:.2f} > {self.gates.max_corr}")

        plaus = self.p.decisions.decide("factor.economically_plausible", {
            "expression": spec.expression, "rationale": spec.rationale,
            "family": spec.family.value})
        if plaus.action == PolicyAction.REJECT:
            reasons.append(f"implausible (p={plaus.probability})")

        if not reasons:  # only spend critic tokens on factors that survived the numbers
            reasons += self._critic(spec, ev, out, ins, report)
        status = FactorStatus.REJECTED if reasons else FactorStatus.CANDIDATE
        self._set_status(spec.name, status, "; ".join(reasons) or "passed all gates")
        out.status, out.reasons = status, reasons
        return out

    def _critic(self, spec: FactorSpec, ev: FactorEvaluation, out: FactorOutcome,
                ins: PanelData, report: ResearchReport) -> list[str]:
        n_trials = self.p.trials.n_trials(FAMILY)
        res = self.p.critic_agent.run(CriticInput(
            factor=FactorProposal(name=spec.name, expression=spec.expression,
                                  family=spec.family, rationale=spec.rationale),
            evaluation=ev.model_dump(mode="json"), max_corr_to_existing=out.max_corr,
            n_trials_in_family=n_trials))
        report.agent_runs.append(res.record.id)
        if not res.ok or res.output is None:
            out.critic = "unavailable"
            if ev.ic_tstat_nw < self.gates.min_tstat_without_critic:
                return [f"no critic available and t={ev.ic_tstat_nw:.2f} < "
                        f"{self.gates.min_tstat_without_critic}"]
            return []
        verdict = res.output
        out.critic = verdict.verdict
        if verdict.verdict == "accept":
            return []
        issues = [f"critic {verdict.verdict}: {i.category}/{i.severity}: {i.detail}"
                  for i in verdict.issues] or [f"critic {verdict.verdict}"]
        return issues

    # ------------------------------------------------------- strategy
    def _build_strategy(self, ins: PanelData, holdout_start: pd.Timestamp,
                        name: str, report: ResearchReport) -> None:
        reg = self.p.factor_registry
        cands = reg.list(FactorStatus.CANDIDATE)
        values = {f.name: evaluate(f.expression, ins) for f in cands}
        evals = {f.name: reg.latest_evaluation(f.name) for f in cands}
        corr = _corr_matrix(values)
        spec = self._signal_spec(name, cands, evals, corr, report, ins=ins, values=values)
        report.signal = spec
        alpha = build_signal(spec, {k: values[k] for k in spec.factors}, ins).alpha
        cfg = BacktestConfig(start=ins.dates[0].date(), end=ins.dates[-1].date(),
                             holdout_start=holdout_start.date(), rebalance="W")
        bt = self.p.backtests.run(alpha, ins, cfg, strategy=spec.name, family=FAMILY)
        report.backtest = bt.result
        res = bt.result
        overfit = self.p.decisions.decide("backtest.overfit_risk", {
            "deflated_sharpe": res.deflated_sharpe or 0.0, "n_trials": res.n_trials,
            "fold_sharpe_std": res.fold_sharpe_std or 0.0, "sharpe": res.metrics.sharpe})
        report.overfit_risk = overfit.score
        if (overfit.score or 1.0) > self.gates.max_overfit_risk or res.metrics.sharpe <= 0:
            report.notes.append(f"strategy not saved: overfit risk {overfit.score}, "
                                f"sharpe {res.metrics.sharpe:.2f}")
            return
        try:
            self.p.strategies.save_draft(spec, res.model_dump(mode="json"))
            report.strategy_saved = True
        except AQPError as exc:
            report.notes.append(str(exc))

    def _signal_spec(self, name: str, cands: list[FactorSpec],
                     evals: dict[str, FactorEvaluation | None],
                     corr: dict[str, dict[str, float]], report: ResearchReport, *,
                     ins: PanelData, values: dict[str, pd.DataFrame]) -> SignalSpec:
        summaries = [FactorSummary(name=f.name, expression=f.expression, family=f.family.value,
                                   status=f.status.value,
                                   ic_mean=(e.ic_mean if (e := evals[f.name]) else None),
                                   ic_tstat=(e.ic_tstat_nw if e else None)) for f in cands]
        agent = self.p.signal_agent
        agent.set_tools(self._signal_tools(ins, values, evals, corr))
        res = agent.run(SignalInput(candidates=summaries, correlations=corr))
        report.agent_runs.append(res.record.id)
        if res.ok and res.output is not None:
            o = res.output
            return SignalSpec(name=name, factors=o.factors[: self.gates.max_signal_factors],
                              weighting=o.weighting, neutralize=o.neutralize)
        # deterministic fallback: greedy by t-stat, skipping highly correlated factors
        ranked = sorted(cands, key=lambda f: -((e.ic_tstat_nw) if (e := evals[f.name]) else 0))
        chosen: list[str] = []
        for f in ranked:
            if all(abs(corr.get(f.name, {}).get(c, 0.0)) < 0.6 for c in chosen):
                chosen.append(f.name)
            if len(chosen) >= self.gates.max_signal_factors:
                break
        tstats = [e.ic_tstat_nw for c in chosen if (e := evals[c])]
        stability = float(np.clip(1 - np.std(tstats) / (np.mean(tstats) + 1e-9), 0, 1)) \
            if tstats else 0.5
        blend = self.p.decisions.decide("signal.blend_method", {
            "n_factors": len(chosen), "ic_stability": stability})
        weighting = blend.top_choice if blend.action == PolicyAction.ACT else "equal"
        report.notes.append(f"signal agent unavailable; deterministic blend ({weighting})")
        return SignalSpec(name=name, factors=chosen, weighting=weighting or "equal")  # type: ignore[arg-type]

    def _signal_tools(self, ins: PanelData, values: dict[str, pd.DataFrame],
                      evals: dict[str, FactorEvaluation | None],
                      corr: dict[str, dict[str, float]]) -> list[Tool]:
        """Deterministic, in-sample-only tools for the signal agent. Every quick backtest
        is recorded as a trial, so tool use is paid for in the Deflated Sharpe."""

        def stats(a: _FactorArg) -> dict[str, Any]:
            ev = evals.get(a.name)
            if ev is None:
                return {"error": f"unknown factor {a.name}; candidates: {sorted(evals)}"}
            return {"ic_mean": ev.ic_mean, "ic_tstat": ev.ic_tstat_nw, "icir": ev.icir,
                    "ic_decay": ev.ic_decay, "long_short_sharpe": ev.long_short_sharpe,
                    "turnover": ev.turnover, "coverage": ev.avg_coverage}

        def correlation(a: _PairArg) -> dict[str, Any]:
            return {"corr": corr.get(a.a, {}).get(a.b)}

        def backtest(a: _BlendArg) -> dict[str, Any]:
            unknown = [f for f in a.factors if f not in values]
            if unknown:
                return {"error": f"unknown factors {unknown}; candidates: {sorted(values)}"}
            spec = SignalSpec(name="tool_probe", factors=a.factors, weighting=a.weighting)
            alpha = build_signal(spec, {k: values[k] for k in a.factors}, ins).alpha
            cfg = BacktestConfig(start=ins.dates[0].date(), end=ins.dates[-1].date(),
                                 rebalance="W", n_folds=1)
            res = run_backtest(alpha, ins, cfg, strategy="tool_probe").result
            probe = f"probe:{'+'.join(sorted(a.factors))}:{a.weighting}"
            self.p.trials.record_screen(FAMILY, probe, res.metrics.sharpe, res.metrics.n_days,
                                        key=probe)
            m = res.metrics
            return {"sharpe_net": round(m.sharpe, 3), "ann_vol": round(m.ann_vol, 4),
                    "max_drawdown": round(m.max_drawdown, 4),
                    "avg_turnover": round(m.avg_turnover, 3),
                    "note": "in-sample, net of costs; each call counts as a trial"}

        return [
            Tool("factor_stats", "In-sample IC statistics for one candidate factor",
                 _FactorArg, stats),
            Tool("factor_correlation", "Mean cross-sectional rank correlation of two factors",
                 _PairArg, correlation),
            Tool("backtest_blend", "Quick in-sample backtest (net of costs) of a blend; "
                 "use sparingly, every call is a multiple-testing trial", _BlendArg, backtest),
        ]

    # ----------------------------------------------------------- helpers
    def _evaluate(self, spec: FactorSpec, ins: PanelData) -> FactorEvaluation:
        ev = evaluate_factor(spec, ins).evaluation
        self.p.factor_registry.add_evaluation(ev)
        self.p.trials.record_screen(FAMILY, spec.name, ev.long_short_sharpe, ev.n_dates,
                                    {"expression": spec.expression, "passed": ev.passed},
                                    key=f"{spec.name}:{spec.expression_hash}")
        self._set_status(spec.name, FactorStatus.EVALUATED, "evaluated in-sample")
        return ev

    def _set_status(self, name: str, status: FactorStatus, reason: str) -> None:
        try:
            self.p.factor_registry.update_status(name, status, reason)
        except RegistryError as exc:
            log.warning("research.status_skip", factor=name, status=status, error=str(exc))


class _FactorArg(BaseModel):
    name: str


class _PairArg(BaseModel):
    a: str
    b: str


class _BlendArg(BaseModel):
    factors: list[str] = Field(min_length=1, max_length=8)
    weighting: Literal["equal", "ic_weighted", "ridge"] = "equal"


def _corr_matrix(values: dict[str, pd.DataFrame],
                 sample_every: int = 5) -> dict[str, dict[str, float]]:
    """Mean cross-sectional rank correlation between factor frames (sampled for speed)."""
    names = list(values)
    ranks = {k: v.iloc[::sample_every].rank(axis=1, pct=True) for k, v in values.items()}
    out: dict[str, dict[str, float]] = {k: {} for k in names}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            c = float(ranks[a].corrwith(ranks[b], axis=1).mean())
            c = 0.0 if not np.isfinite(c) else round(c, 3)
            out[a][b] = out[b][a] = c
    return out
