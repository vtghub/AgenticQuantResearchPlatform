from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import Engine

from aqp.core.db import make_engine
from aqp.decisions import DecisionRegistry, DecisionStore


@pytest.fixture(scope="session")
def registry() -> DecisionRegistry:
    return DecisionRegistry.from_settings()


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    return make_engine(f"sqlite:///{(tmp_path / 'd.sqlite').as_posix()}")


@pytest.fixture
def store(engine: Engine) -> DecisionStore:
    return DecisionStore(engine)
