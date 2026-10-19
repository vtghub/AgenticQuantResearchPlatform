"""Fixtures for orchestration integration tests (helpers live in ``orch_support``)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from orch_support import N_DAYS, N_SYMBOLS, build

from aqp.core.panel import PanelData
from aqp.llm.router import LLMRouter
from aqp.orchestration.platform import Platform
from aqp.testing.synthetic import SyntheticSpec, make_panel


@pytest.fixture(scope="module")
def panel() -> PanelData:
    return make_panel(SyntheticSpec(n_symbols=N_SYMBOLS, n_days=N_DAYS))


@pytest.fixture
def make_platform(tmp_path: Path, panel: PanelData) -> Callable[..., Platform]:
    """Factory: ``make_platform("name", router=..., agents_enabled=...)`` -> Platform."""

    def _make(
        name: str = "p", *, router: LLMRouter | None = None, agents_enabled: bool = False
    ) -> Platform:
        return build(tmp_path / name, panel, router=router, agents_enabled=agents_enabled)

    return _make
