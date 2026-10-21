"""OMS + LocalPaperBroker across simulated processes: approve -> submit -> (later) reconcile."""

from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from test_local_paper_broker import FakePrices

from aqp.core.db import make_engine
from aqp.core.schemas import BatchStatus, OrderStatus, RiskCheckResult, TargetPortfolio
from aqp.execution import ExecutionStore, OrderManager
from aqp.execution.brokers.local_paper import LocalPaperBroker

D0, D1 = date(2026, 10, 19), date(2026, 10, 20)


def _oms(engine, prices, today) -> OrderManager:
    broker = LocalPaperBroker(engine, prices, 100_000.0, commission_bps=0, slippage_bps=0,
                              clock=lambda: datetime.combine(today, time(18, 0),
                                                             tzinfo=ZoneInfo("America/New_York")))
    return OrderManager(broker, ExecutionStore(engine), require_approval=True)


def test_batch_completes_only_after_the_next_session_is_ingested(tmp_path) -> None:
    engine = make_engine(f"sqlite:///{(tmp_path / 'o.sqlite').as_posix()}")
    px = FakePrices()
    px.add(D0, AAA=100.0, BBB=50.0)

    # process 1 (evening of D0): rebalance creates the batch; human approves and submits
    oms1 = _oms(engine, px, D0)
    target = TargetPortfolio(strategy="s", as_of=D0, nav=100_000.0,
                             weights={"AAA": 0.04, "BBB": -0.03},  # under the 5% fat-finger limit
                             risk_check=RiskCheckResult(passed=True))
    batch = oms1.create_batch(target, oms1.broker.account(), {"AAA": 100.0, "BBB": 50.0},
                              {"AAA": 1e9, "BBB": 1e9})
    assert batch.status == BatchStatus.PENDING_APPROVAL
    oms1.approve(batch.id, "human:t")
    oms1.submit(batch.id)

    # process 2 (still D0, bar for D1 not ingested yet): nothing fills, batch stays SUBMITTED
    oms2 = _oms(engine, px, D0)
    assert oms2.reconcile() == []
    assert oms2.store.get_batch(batch.id).status == BatchStatus.SUBMITTED

    # process 3 (next day's ingest brought the D1 bar): fills land, batch completes, account updated
    px.add(D1, AAA=101.0, BBB=49.0)
    oms3 = _oms(engine, px, D1)
    fills = oms3.reconcile()
    assert len(fills) == 2
    done = oms3.store.get_batch(batch.id)
    assert done.status == BatchStatus.COMPLETED
    assert all(o.status == OrderStatus.FILLED for o in done.orders)
    acct = oms3.broker.account()
    assert acct.positions["AAA"].quantity > 0 > acct.positions["BBB"].quantity
    # re-running reconcile in yet another process does not double-apply
    assert _oms(engine, px, D1).reconcile() == []
    assert _oms(engine, px, D1).broker.account().cash == acct.cash


def test_empty_batch_needs_no_approval(tmp_path) -> None:
    engine = make_engine(f"sqlite:///{(tmp_path / 'e.sqlite').as_posix()}")
    px = FakePrices()
    px.add(D0, AAA=100.0)
    oms = _oms(engine, px, D0)
    target = TargetPortfolio(strategy="s", as_of=D0, nav=100_000.0, weights={},
                             risk_check=RiskCheckResult(passed=True))
    batch = oms.create_batch(target, oms.broker.account(), {"AAA": 100.0}, {"AAA": 1e9})
    assert batch.orders == [] and batch.status == BatchStatus.COMPLETED
