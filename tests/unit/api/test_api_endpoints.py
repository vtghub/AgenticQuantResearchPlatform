from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aqp.api.app import create_app
from aqp.api.deps import get_platform
from aqp.core.config import Settings
from aqp.core.schemas import RiskCheckResult, SignalSpec, TargetPortfolio
from aqp.execution import SimBroker
from aqp.orchestration.platform import Platform, build_platform
from aqp.testing.synthetic import SyntheticSpec, make_panel

PANEL = make_panel(SyntheticSpec(n_symbols=40, n_days=400))


def _settings(tmp_path: Path, env: str = "test") -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        db_url=f"sqlite:///{(tmp_path / 'api.sqlite').as_posix()}",
        agents_enabled=False,
        env=env,  # type: ignore[arg-type]
    )


def _build(tmp_path: Path, env: str = "test") -> Platform:
    return build_platform(
        _settings(tmp_path, env), router=None, broker=SimBroker(1e6),
        load_panel=lambda s, e: PANEL, panel_fields=PANEL.available_fields,
    )


@pytest.fixture
def platform(tmp_path: Path) -> Platform:
    return _build(tmp_path)


@pytest.fixture
def client(platform: Platform) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_platform] = lambda: platform
    with TestClient(app) as c:
        yield c


def _batch(platform: Platform) -> str:
    syms = PANEL.symbols[:4]
    px = PANEL.field("close").iloc[-1]
    target = TargetPortfolio(
        strategy="s1", as_of=date(2024, 1, 2), nav=1e6,
        weights={s: 0.02 for s in syms}, risk_check=RiskCheckResult(passed=True),
    )
    batch = platform.oms.create_batch(
        target, platform.broker.account(), {s: float(px[s]) for s in syms},
        {s: 1e9 for s in syms},
    )
    return batch.id


def test_health_ready_metrics(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").status_code == 200
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "aqp_http_requests_total" in r.text
    assert "aqp_pending_batches" in r.text


def test_readyz_503_when_platform_fails() -> None:
    app = create_app()

    def boom() -> Platform:
        raise RuntimeError("db down")

    app.dependency_overrides[get_platform] = boom
    with TestClient(app) as c:
        assert c.get("/readyz").status_code == 503
        assert c.get("/healthz").status_code == 200


def test_approval_flow(client: TestClient, platform: Platform) -> None:
    bid = _batch(platform)
    pending = client.get("/batches", params={"status": "pending_approval"}).json()
    assert pending[0]["id"] == bid
    assert client.get(f"/batches/{bid}").json()["status"] == "pending_approval"
    assert client.post(f"/batches/{bid}/submit").status_code == 403  # no approval yet
    r = client.post(f"/batches/{bid}/approve", json={"approver": "human:alice", "comment": "ok"})
    assert r.status_code == 200
    assert r.json()["status"] == "approved"
    again = client.post(f"/batches/{bid}/approve", json={"approver": "human:alice"})
    assert again.status_code == 409
    assert client.post(f"/batches/{bid}/submit").json()["status"] == "submitted"


def test_agent_approver_forbidden(client: TestClient, platform: Platform) -> None:
    bid = _batch(platform)
    r = client.post(f"/batches/{bid}/approve", json={"approver": "agent:risk"})
    assert r.status_code == 403
    assert client.get(f"/batches/{bid}").json()["status"] == "pending_approval"


def test_identity_header_binding(client: TestClient, platform: Platform) -> None:
    bid = _batch(platform)
    r = client.post(f"/batches/{bid}/reject", json={"approver": "human:bob"},
                    headers={"X-AQP-User": "alice"})
    assert r.status_code == 403
    r = client.post(f"/batches/{bid}/reject", json={"approver": "human:alice"},
                    headers={"X-AQP-User": "alice"})
    assert r.status_code == 200
    assert r.json()["status"] == "rejected"


def test_not_found_and_validation(client: TestClient) -> None:
    human = {"approver": "human:a"}
    assert client.get("/batches/nope").status_code == 404
    assert client.post("/batches/nope/approve", json=human).status_code == 404
    assert client.get("/factors/nope").status_code == 404
    assert client.get("/strategies/nope").status_code == 404
    assert client.post("/strategies/nope/activate", json=human).status_code == 404
    assert client.get("/decisions/nope/calibration").status_code == 404
    assert client.get("/batches", params={"status": "bogus"}).status_code == 422
    assert client.post("/batches/x/approve", json={}).status_code == 422
    assert client.post("/rebalance/nope").status_code == 404


def test_strategies_and_factors(client: TestClient, platform: Platform) -> None:
    platform.strategies.save_draft(SignalSpec(name="strat", factors=["f1"]))
    assert [s["name"] for s in client.get("/strategies").json()] == ["strat"]
    bad = client.post("/strategies/strat/activate", json={"approver": "agent:x"})
    assert bad.status_code == 403
    r = client.post("/strategies/strat/activate", json={"approver": "human:a"})
    assert r.json()["status"] == "active"
    assert client.get("/factors").json() == []
    assert client.get("/agents/runs").json() == []
    assert client.get("/decisions/risk.regime/calibration").status_code == 200


def test_jobs_blocked_in_prod(tmp_path: Path) -> None:
    plat = _build(tmp_path, env="prod")
    app = create_app()
    app.dependency_overrides[get_platform] = lambda: plat
    with TestClient(app) as c:
        assert c.post("/research/run", json={}).status_code == 409


def test_research_run_in_test_env(client: TestClient) -> None:
    r = client.post("/research/run", json={"n_proposals": 1, "max_themes": 1})
    assert r.status_code == 200
    assert "candidates" in r.json()
