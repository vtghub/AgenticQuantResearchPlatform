"""Import every module that declares SQLAlchemy tables so ``init_db`` creates them all.

Add new table modules here (import errors are tolerated so partially-built
packages don't break the rest of the platform).
"""

from __future__ import annotations

import importlib

TABLE_MODULES = (
    "aqp.data.catalog",
    "aqp.factors.registry",
    "aqp.backtest.trial_registry",
    "aqp.execution.store",
    "aqp.execution.brokers.local_paper",
    "aqp.execution.snapshots",
    "aqp.decisions.store",
    "aqp.agents.store",
    "aqp.orchestration.strategies",
)

for _mod in TABLE_MODULES:
    try:
        importlib.import_module(_mod)
    except ModuleNotFoundError as exc:  # pragma: no cover - only during incremental builds
        if exc.name != _mod:
            raise
