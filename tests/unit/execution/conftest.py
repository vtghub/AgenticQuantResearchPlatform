from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine

from aqp.core.db import make_engine
from aqp.execution import ExecutionStore, OrderManager, PretradeConfig, SimBroker


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    return make_engine(f"sqlite:///{(tmp_path / 'exec.sqlite').as_posix()}")


@pytest.fixture
def store(engine: Engine) -> ExecutionStore:
    return ExecutionStore(engine)


@pytest.fixture
def broker() -> SimBroker:
    return SimBroker(initial_cash=1_000_000.0)


@pytest.fixture
def oms(broker: SimBroker, store: ExecutionStore) -> OrderManager:
    return OrderManager(broker, store, PretradeConfig(), require_approval=True)
