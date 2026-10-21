"""Print machine-readable state for run_daily.ps1 (log noise on stdout is ignored via prefixes).

  ACTIVE <strategy>                 strategies a human has activated
  PENDING <strategy> <batch_id>     batches awaiting human approval, or submitted and not yet
                                    filled (a new rebalance would double-order against them)
"""

from __future__ import annotations

from aqp.core.schemas import BatchStatus
from aqp.orchestration.platform import build_platform
from aqp.orchestration.strategies import StrategyStatus

platform = build_platform(router=False)
for row in platform.strategies.list(StrategyStatus.ACTIVE):
    print(f"ACTIVE {row['name']}")
for status in (BatchStatus.PENDING_APPROVAL, BatchStatus.APPROVED, BatchStatus.SUBMITTED):
    for batch in platform.oms.store.list_batches(status):
        print(f"PENDING {batch.strategy} {batch.id}")
