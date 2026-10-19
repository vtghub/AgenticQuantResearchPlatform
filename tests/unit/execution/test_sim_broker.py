from __future__ import annotations

from datetime import date

import pytest
from exec_helpers import ADV, make_target

from aqp.core.errors import BrokerError
from aqp.core.schemas import AccountSnapshot, BatchStatus, Order, OrderStatus, Side
from aqp.execution import ExecutionStore, OrderManager, PretradeConfig, SimBroker

D = date(2024, 1, 3)


def order(sym: str, side: Side, qty: int, px: float = 100.0) -> Order:
    return Order(symbol=sym, side=side, quantity=qty, reference_price=px)


def test_buy_sell_accounting() -> None:
    b = SimBroker(100_000.0, commission_bps=10, slippage_bps=50)
    b.submit(order("AAA", Side.BUY, 100))
    b.set_market(D, {"AAA": 100.0})
    (f,) = b.poll_fills()
    assert f.price == pytest.approx(100.5)  # buy slips up
    assert f.fees == pytest.approx(100 * 100.5 * 10 / 1e4)
    acct = b.account()
    assert acct.cash == pytest.approx(100_000 - 10_050 - f.fees)
    assert acct.positions["AAA"].quantity == 100
    assert acct.positions["AAA"].avg_cost == pytest.approx(100.5)
    assert acct.equity == pytest.approx(acct.cash + 100 * 100.0)  # marked at last price
    b.submit(order("AAA", Side.SELL, 100))
    b.set_market(date(2024, 1, 4), {"AAA": 100.0})
    (f2,) = b.poll_fills()
    assert f2.price == pytest.approx(99.5)  # sell slips down
    assert "AAA" not in b.account().positions


def test_avg_cost_and_short() -> None:
    b = SimBroker(100_000.0, commission_bps=0, slippage_bps=0)
    b.set_market(D, {"AAA": 10.0})
    b.submit(order("AAA", Side.BUY, 10))
    b.poll_fills()
    b.set_market(date(2024, 1, 4), {"AAA": 20.0})
    b.submit(order("AAA", Side.BUY, 10))
    b.poll_fills()
    p = b.account().positions["AAA"]
    assert (p.quantity, p.avg_cost) == (20, 15.0)
    b.submit(order("BBB", Side.SELL, 5))
    b.set_market(date(2024, 1, 5), {"AAA": 20.0, "BBB": 40.0})
    b.poll_fills()
    assert b.account().positions["BBB"].quantity == -5
    assert b.account().cash == pytest.approx(100_000 - 100 - 200 + 200)


def test_idempotent_submit_and_cancel() -> None:
    b = SimBroker(100_000.0)
    o = order("AAA", Side.BUY, 10)
    id1 = b.submit(o)
    assert b.submit(o) == id1
    b.set_market(D, {"AAA": 100.0})
    assert len(b.poll_fills()) == 1
    assert b.submit(o) == id1 and b.poll_fills() == []  # no duplicate fill
    bid = b.submit(order("ZZZ", Side.BUY, 1))  # no price -> stays open, cancellable
    assert b.poll_fills() == []
    b.cancel(bid)
    b.set_market(date(2024, 1, 4), {"ZZZ": 5.0})
    assert b.poll_fills() == []
    with pytest.raises(BrokerError):
        b.cancel("nope")


def test_deterministic() -> None:
    def run() -> AccountSnapshot:
        b = SimBroker(100_000.0)
        for i, s in enumerate(["A", "B", "C"]):
            b.submit(Order(id=f"o{i}", symbol=s, side=Side.BUY, quantity=10, reference_price=10))
        b.set_market(D, {"A": 10.0, "B": 11.0, "C": 12.0})
        b.poll_fills()
        return b.account()

    assert run().model_dump() == run().model_dump()


def test_reconcile_completes_batch(broker: SimBroker, store: ExecutionStore) -> None:
    oms = OrderManager(broker, store, PretradeConfig(), require_approval=True)
    prices = {"AAA": 100.0, "BBB": 50.0}
    batch = oms.create_batch(
        make_target({"AAA": 0.02, "BBB": -0.01}), broker.account(), prices, ADV
    )
    oms.approve(batch.id, "human:a")
    oms.submit(batch.id)
    assert oms.reconcile() == []  # no market yet
    b0 = store.get_batch(batch.id)
    assert b0 is not None and b0.status == BatchStatus.SUBMITTED
    broker.set_market(D, prices)
    assert len(oms.reconcile()) == 2
    done = store.get_batch(batch.id)
    assert done is not None and done.status == BatchStatus.COMPLETED
    assert all(o.status == OrderStatus.FILLED and o.avg_fill_price for o in done.orders)
    assert len(store.fills_for_order(done.orders[0].id)) == 1
    assert oms.reconcile() == []


def test_partial_open_keeps_batch_submitted(broker: SimBroker, store: ExecutionStore) -> None:
    oms = OrderManager(broker, store, PretradeConfig())
    prices = {"AAA": 100.0, "BBB": 50.0}
    b = oms.create_batch(make_target({"AAA": 0.02, "BBB": 0.01}), broker.account(), prices, ADV)
    oms.approve(b.id, "human:a")
    oms.submit(b.id)
    broker.set_market(D, {"AAA": 100.0})
    assert len(oms.reconcile()) == 1
    mid = store.get_batch(b.id)
    assert mid is not None and mid.status == BatchStatus.SUBMITTED
    broker.set_market(date(2024, 1, 4), {"BBB": 50.0})
    oms.reconcile()
    end = store.get_batch(b.id)
    assert end is not None and end.status == BatchStatus.COMPLETED


def test_end_to_end_positions_match_targets(broker: SimBroker, store: ExecutionStore) -> None:
    oms = OrderManager(broker, store, PretradeConfig(), require_approval=True)
    prices = {"AAA": 100.0, "BBB": 50.0, "CCC": 20.0, "DDD": 10.0}
    weights = {"AAA": 0.03, "BBB": -0.02, "CCC": 0.04}
    broker.set_market(D, {"DDD": 10.0})  # seed a position that the target closes
    broker.submit(order("DDD", Side.BUY, 1000, 10.0))
    broker.poll_fills()
    acct = broker.account()
    adv = {**ADV, "DDD": 1e9}
    batch = oms.create_batch(make_target(weights, nav=acct.equity), acct, prices, adv, lot_size=10)
    assert batch.status == BatchStatus.PENDING_APPROVAL
    oms.approve(batch.id, "human:carol")
    oms.submit(batch.id)
    broker.set_market(date(2024, 1, 4), prices)
    oms.reconcile()
    end = store.get_batch(batch.id)
    assert end is not None and end.status == BatchStatus.COMPLETED
    final = broker.account()
    assert "DDD" not in final.positions
    for sym, w in weights.items():
        target_sh = w * acct.equity / prices[sym]
        assert abs(final.positions[sym].quantity - target_sh) <= 10
