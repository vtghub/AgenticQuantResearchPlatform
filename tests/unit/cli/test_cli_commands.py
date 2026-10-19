from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from aqp.cli import app
from aqp.core.config import get_settings

runner = CliRunner()


@pytest.fixture(autouse=True)
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("AQP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AQP_DB_URL", f"sqlite:///{(tmp_path / 'cli.sqlite').as_posix()}")
    monkeypatch.setenv("AQP_AGENTS_ENABLED", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_db_init_idempotent() -> None:
    for _ in range(2):
        res = runner.invoke(app, ["db", "init"])
        assert res.exit_code == 0, res.output
        assert "database ready" in res.output


def test_strategy_list_empty() -> None:
    res = runner.invoke(app, ["strategy", "list"])
    assert res.exit_code == 0, res.output
    assert "no strategies" in res.output


def test_strategy_activate_requires_human() -> None:
    res = runner.invoke(app, ["strategy", "activate", "x", "--approver", "agent:r"])
    assert res.exit_code != 0


def test_orders_approve_rejects_non_human() -> None:
    for bad in ("agent:risk", "human:", "bob"):
        res = runner.invoke(app, ["orders", "approve", "batch_1", "--approver", bad])
        assert res.exit_code != 0
        assert "human:<id>" in res.output


def test_orders_unknown_batch_fails() -> None:
    res = runner.invoke(app, ["orders", "approve", "nope", "--approver", "human:a"])
    assert res.exit_code == 1


def test_demo_no_llm(tmp_path: Path) -> None:
    res = runner.invoke(app, ["demo", "--no-llm", "--workdir", str(tmp_path / "demo")])
    assert res.exit_code == 0, res.output
    assert "fills" in res.output


def test_worker_without_prefect() -> None:
    try:
        import prefect  # noqa: F401
    except ImportError:
        res = runner.invoke(app, ["worker"])
        assert res.exit_code == 1
