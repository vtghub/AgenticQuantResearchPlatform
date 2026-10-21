from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from aqp.core.config import Settings
from aqp.core.db import make_engine
from aqp.execution.snapshots import record_snapshot
from aqp.orchestration.demo import run_demo


@pytest.fixture(scope="session")
def demo_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A populated platform (research -> strategy -> batch -> approval -> fills) from the
    offline demo, plus a research report file and an equity snapshot like the CLI/daily job
    would write."""
    work = tmp_path_factory.mktemp("ui_demo")
    res = run_demo(work, router=None, n_symbols=40, n_days=500)
    assert res.fills > 0
    reports = work / "data" / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    stamp = datetime(2026, 10, 20, 19, 36, 33).strftime("%Y%m%dT%H%M%S")
    (reports / f"research_{stamp}.json").write_text(json.dumps(res.research), encoding="utf-8")

    from aqp.execution.brokers.sim_broker import SimBroker

    engine = make_engine(f"sqlite:///{(work / 'aqp.sqlite').as_posix()}")
    record_snapshot(engine, SimBroker(100_000.0).account())
    return work


@pytest.fixture
def demo_settings(demo_dir: Path) -> Settings:
    return Settings(data_dir=demo_dir / "data",
                    db_url=f"sqlite:///{(demo_dir / 'aqp.sqlite').as_posix()}")
