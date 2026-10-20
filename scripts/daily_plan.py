"""Print machine-readable state for run_daily.ps1 (log noise on stdout is ignored via prefixes).

  ACTIVE <strategy>                 strategies a human has activated
  PENDING <strategy> <batch_id>     order batches still awaiting human approval
"""

from __future__ import annotations

from aqp.core.schemas import BatchStatus
from aqp.orchestration.platform import build_platform
from aqp.orchestration.strategies import StrategyStatus

platform = build_platform(router=False)
for row in platform.strategies.list(StrategyStatus.ACTIVE):
    print(f"ACTIVE {row['name']}")
for batch in platform.oms.store.list_batches(BatchStatus.PENDING_APPROVAL):
    print(f"PENDING {batch.strategy} {batch.id}")
