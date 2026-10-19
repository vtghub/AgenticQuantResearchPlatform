"""Offline end-to-end demo (research -> activation -> rebalance -> approval -> fills)."""

from __future__ import annotations

import pytest

from aqp.core.db import make_engine
from aqp.decisions.adapters.local import LocalLLMProvider
from aqp.orchestration.demo import run_demo
from aqp.orchestration.strategies import StrategyStatus, StrategyStore


@pytest.fixture(autouse=True)
def _no_local_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    # run_demo uses the default decision chain, which would probe a local Ollama daemon if one
    # happened to be running; pin it off so the demo result does not depend on the machine.
    monkeypatch.setattr(LocalLLMProvider, "available", lambda self: False)


def test_full_demo_fills_and_holds_positions(tmp_path):
    res = run_demo(tmp_path / "demo", router=None, n_symbols=40, n_days=500)

    assert res.research["candidates"]
    assert res.rebalance is not None
    assert res.fills > 0
    assert res.positions > 0
    assert any(step.startswith("strategy activated by human:") for step in res.steps)
    assert any("approved, submitted" in step for step in res.steps)


def test_demo_without_approver_stops_before_activation(tmp_path):
    workdir = tmp_path / "demo"
    res = run_demo(workdir, approver=None, router=None, n_symbols=40, n_days=500)

    assert res.rebalance is None
    assert res.fills == 0
    assert res.positions == 0
    engine = make_engine(f"sqlite:///{(workdir / 'aqp.sqlite').as_posix()}")
    _, status, _ = StrategyStore(engine).get("demo_blend")
    assert status == StrategyStatus.DRAFT
