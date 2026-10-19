"""Research cycle with agents disabled: deterministic fallbacks and holdout discipline."""

from __future__ import annotations

from orch_support import STRATEGY

from aqp.core.schemas import AgentStatus, FactorStatus
from aqp.orchestration.research import ResearchCycle
from aqp.orchestration.strategies import StrategyStatus


def test_disabled_agents_pick_planted_factors_and_save_draft(make_platform, panel):
    p = make_platform("disabled")
    rr = ResearchCycle(p).run(panel, n_proposals=2, max_themes=1, strategy_name=STRATEGY)

    assert set(rr.candidates) == {"st_reversal_5d", "value_btm"}
    assert {f.name for f in p.factor_registry.list(FactorStatus.CANDIDATE)} == set(rr.candidates)

    # Library factors with no planted signal are screened out by the statistical gate.
    rejected = {f.name for f in rr.factors if f.status == FactorStatus.REJECTED}
    assert {"mom_12_1", "size", "amihud_illiquidity"} <= rejected

    # No proposals exist without an LLM, so no noise-based factor can reach the registry.
    assert not any("noise" in f.expression for f in rr.factors)

    assert rr.strategy_saved
    spec, status, backtest = p.strategies.get(STRATEGY)
    assert status == StrategyStatus.DRAFT
    assert set(spec.factors) == {"st_reversal_5d", "value_btm"}
    assert backtest is not None

    # Every skipped LLM step is reported as a deterministic fallback.
    notes = " | ".join(rr.notes)
    assert "supervisor unavailable (disabled); default themes" in notes
    assert "research agent produced nothing" in notes
    assert "deterministic blend" in notes

    # Disabled agents still leave an audit trail, marked DISABLED.
    records = p.agent_runs.recent()
    assert records and all(r.status == AgentStatus.DISABLED for r in records)


def test_holdout_window_is_never_used_for_research(make_platform, panel):
    p = make_platform("holdout")
    rr = ResearchCycle(p).run(panel, n_proposals=2, max_themes=1, strategy_name=STRATEGY)

    last_20pct_start = panel.dates[int(len(panel.dates) * 0.8)].date()
    assert rr.in_sample_end < last_20pct_start

    assert rr.backtest is not None
    cfg = rr.backtest.config
    assert cfg.end <= rr.in_sample_end
    assert cfg.holdout_start == last_20pct_start
    assert cfg.allow_holdout is False
    assert rr.backtest.used_holdout is False
