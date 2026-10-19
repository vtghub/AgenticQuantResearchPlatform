"""Research cycle with a scripted LLM: repair loop, gates, critic veto and agent audit."""

from __future__ import annotations

from pathlib import Path

from orch_support import (
    GOOD_FACTOR,
    INVALID_FACTOR,
    NOISE_FACTOR,
    REDUNDANT_FACTOR,
    STRATEGY,
    THEME_MOMENTUM,
    THEME_REVERSAL,
    FakeDesk,
    make_router,
)

from aqp.core.schemas import AgentStatus, FactorStatus
from aqp.orchestration.research import ResearchCycle


def _two_theme_desk() -> FakeDesk:
    return FakeDesk(
        themes=[THEME_REVERSAL, THEME_MOMENTUM],
        first={
            # invalid field on the first attempt; the repair turn replaces the whole answer
            THEME_REVERSAL: [("rev_15d", GOOD_FACTOR), ("bad_field_idea", INVALID_FACTOR)],
            THEME_MOMENTUM: [("noise_momentum", NOISE_FACTOR), ("rev_6d", REDUNDANT_FACTOR)],
        },
        repair={
            THEME_REVERSAL: [
                ("rev_15d", GOOD_FACTOR),
                ("rev_30d", "-rank(pct_change(adj_close, 30))"),
            ],
        },
    )


def test_repair_loop_gates_and_redundancy(tmp_path: Path, make_platform, panel):
    desk = _two_theme_desk()
    p = make_platform("llm", router=make_router(tmp_path / "llm", desk), agents_enabled=True)
    rr = ResearchCycle(p).run(panel, n_proposals=2, max_themes=2, strategy_name=STRATEGY)

    assert rr.themes == [THEME_REVERSAL, THEME_MOMENTUM]

    # Repair loop: theme 1 needed a second attempt, theme 2 did not; both ended OK.
    research = p.agent_runs.recent("research")
    assert sorted(r.steps for r in research) == [1, 2]
    assert all(r.status == AgentStatus.OK for r in research)

    # The invalid expression was caught and never reached the registry.
    assert INVALID_FACTOR not in {f.expression for f in p.factor_registry.list()}

    # The valid proposal from the repair turn was registered and evaluated.
    assert p.factor_registry.latest_evaluation("rev_15d") is not None
    assert p.factor_registry.latest_evaluation("rev_30d") is not None
    outcomes = {f.name: f for f in rr.factors}
    assert "bad_field_idea" not in outcomes
    assert outcomes["rev_15d"].status == FactorStatus.CANDIDATE
    assert outcomes["rev_15d"].critic == "accept"
    assert "rev_15d" in rr.candidates

    # Noise-based proposal fails the in-sample gate and never reaches the critic.
    noise = outcomes["noise_momentum"]
    assert noise.status == FactorStatus.REJECTED
    assert any("rank IC" in r or "t-stat" in r for r in noise.reasons)
    assert NOISE_FACTOR not in desk.critic_expressions
    assert "noise_momentum" not in rr.candidates

    # Near-copy of st_reversal_5d is rejected by the deterministic redundancy gate.
    redundant = outcomes["rev_6d"]
    assert redundant.status == FactorStatus.REJECTED
    assert redundant.max_corr is not None and redundant.max_corr > 0.7
    assert any(r.startswith("redundant:") for r in redundant.reasons)


def test_critic_reject_blocks_factor_that_passes_the_numbers(tmp_path: Path, make_platform, panel):
    desk = FakeDesk(
        themes=[THEME_REVERSAL],
        first={THEME_REVERSAL: [("rev_15d", GOOD_FACTOR)]},
        n_per_theme=1,
        critic_reject={GOOD_FACTOR},
    )
    p = make_platform("critic", router=make_router(tmp_path / "critic", desk), agents_enabled=True)
    rr = ResearchCycle(p).run(panel, n_proposals=1, max_themes=1, strategy_name=STRATEGY)

    out = {f.name: f for f in rr.factors}["rev_15d"]
    assert GOOD_FACTOR in desk.critic_expressions  # it did reach the critic
    assert out.critic == "reject"
    assert out.status == FactorStatus.REJECTED
    assert any(r.startswith("critic reject") for r in out.reasons)
    assert "rev_15d" not in rr.candidates
    assert p.factor_registry.latest_evaluation("rev_15d").passed  # type: ignore[union-attr]


def test_agent_audit_trail_has_prompt_versions(tmp_path: Path, make_platform, panel):
    desk = _two_theme_desk()
    p = make_platform("audit", router=make_router(tmp_path / "audit", desk), agents_enabled=True)
    rr = ResearchCycle(p).run(panel, n_proposals=2, max_themes=2, strategy_name=STRATEGY)

    records = p.agent_runs.recent(limit=500)
    versions: dict[str, set[str]] = {}
    for r in records:
        versions.setdefault(r.agent, set()).add(r.prompt_version)

    assert versions["supervisor"] == {"supervisor.v1"}
    assert versions["research"] == {"research.v1"}
    assert versions["critic"] == {"critic.v1"}
    assert versions["signal"] == {"signal.v1"}

    # Every run the cycle reports is persisted, and every LLM call went to the fake model.
    ids = {r.id for r in records}
    assert set(rr.agent_runs) <= ids
    llm_records = [r for r in records if r.agent in versions and r.status == AgentStatus.OK]
    assert llm_records and all(r.model == "ollama/fake" for r in llm_records)
