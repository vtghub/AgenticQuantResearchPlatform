"""Strategy lifecycle: DRAFT -> human activation -> rebalance batch that never self-submits."""

from __future__ import annotations

import pytest
from orch_support import STRATEGY

from aqp.core.errors import ApprovalRequired, AQPError, ExecutionError
from aqp.core.schemas import BatchStatus
from aqp.orchestration.rebalance import RebalancePipeline
from aqp.orchestration.research import ResearchCycle
from aqp.orchestration.strategies import StrategyStatus


def test_draft_strategy_cannot_rebalance_and_agents_cannot_activate(make_platform, panel):
    p = make_platform("lifecycle")
    rr = ResearchCycle(p).run(panel, n_proposals=2, max_themes=1, strategy_name=STRATEGY)
    assert rr.strategy_saved
    as_of = panel.dates[-2].date()
    rebalance = RebalancePipeline(p)

    with pytest.raises(AQPError, match="is draft"):
        rebalance.run(STRATEGY, as_of=as_of, panel=panel)

    with pytest.raises(ApprovalRequired):
        p.strategies.activate(STRATEGY, "agent:research")
    assert p.strategies.get(STRATEGY)[1] == StrategyStatus.DRAFT

    p.strategies.activate(STRATEGY, "human:tester")
    assert p.strategies.get(STRATEGY)[1] == StrategyStatus.ACTIVE

    report = rebalance.run(STRATEGY, as_of=as_of, panel=panel)
    batch = report.batch
    assert batch is not None
    assert batch.status in (BatchStatus.PENDING_APPROVAL, BatchStatus.REJECTED)
    assert batch.status != BatchStatus.SUBMITTED
    assert p.oms.store.get_batch(batch.id).status == batch.status  # type: ignore[union-attr]
    assert p.broker.account().positions == {}  # nothing reached the broker

    if batch.status == BatchStatus.PENDING_APPROVAL:
        # Approval is enforced: submit before approve is refused, and the batch stays put.
        with pytest.raises(ApprovalRequired):
            p.oms.submit(batch.id)
        with pytest.raises(ApprovalRequired):
            p.oms.approve(batch.id, "agent:risk")
        assert p.oms.store.get_batch(batch.id).status == BatchStatus.PENDING_APPROVAL  # type: ignore[union-attr]
    else:
        # Hard breaches: rejected at creation and can never be submitted.
        assert any(b.severity.value == "hard" for b in batch.pretrade.breaches)
        with pytest.raises(ExecutionError):
            p.oms.submit(batch.id)
