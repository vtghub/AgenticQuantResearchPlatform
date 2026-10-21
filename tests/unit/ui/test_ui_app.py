"""Smoke-test every dashboard page with Streamlit's headless AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
import streamlit as st
from streamlit.testing.v1 import AppTest

from aqp.core.config import get_settings

APP = str(Path(__file__).resolve().parents[3] / "src" / "aqp" / "ui" / "app.py")


def _run_all_pages(monkeypatch: pytest.MonkeyPatch, data_dir: Path, db_file: Path) -> AppTest:
    monkeypatch.setenv("AQP_DATA_DIR", str(data_dir))
    monkeypatch.setenv("AQP_DB_URL", f"sqlite:///{db_file.as_posix()}")
    get_settings.cache_clear()
    st.cache_data.clear()  # query cache is keyed by query name only (one DB per process)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
    return at


def test_every_page_renders_with_data(monkeypatch: pytest.MonkeyPatch, demo_dir: Path) -> None:
    at = _run_all_pages(monkeypatch, demo_dir / "data", demo_dir / "aqp.sqlite")
    at.sidebar.radio[0].set_value("Strategies & orders").run()
    assert not at.exception
    assert any("demo_blend" in str(df.value) for df in at.dataframe)
    get_settings.cache_clear()


def test_every_page_renders_on_a_fresh_install(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    db = tmp_path / "fresh.sqlite"
    db.touch()
    at = _run_all_pages(monkeypatch, tmp_path / "data", db)
    at.sidebar.radio[0].set_value("Overview").run()
    assert any("No active strategy" in i.value for i in at.info)
    get_settings.cache_clear()


def test_dashboard_has_no_write_actions() -> None:
    """The dashboard must stay read-only: no broker/OMS/strategy-activation imports or calls."""
    import re

    src = (Path(APP).parent / "app.py").read_text(encoding="utf-8")
    src += (Path(APP).parent / "queries.py").read_text(encoding="utf-8")
    forbidden = r"(build_platform|\.approve\(|\.submit\(|\.activate\(|\.reject\(|init_db|"\
                r"create_all|\.commit\(|session_scope|INSERT |UPDATE |DELETE )"
    assert re.search(forbidden, src) is None
