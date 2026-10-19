from __future__ import annotations

from datetime import date

import pytest
from exec_helpers import ADV, NAV, PRICES, acct, make_target

from aqp.core.errors import ApprovalRequired, BrokerError, ExecutionError
from aqp.core.schemas import (
    BatchStatus,
    LimitBreach,
    Order,
    OrderBatch,
    OrderStatus,
    RiskCheckResult,
    Severity,
    Side,
    TargetPortfolio,
)
from aqp.execution import ExecutionStore, OrderManager, PretradeConfig, SimBroker, check_orders


def _status(store: ExecutionStore, batch_id: str) -> BatchStatus:
    b = store.get_batch(batch_id)
    assert b is not None
    return b.status


# ------------------------------------------------------------ generate_orders
def test_generate_orders_math(oms: OrderManager) -> None:
    t = make_target({"AAA": 0.02, "BBB": -0.01})
    orders = {o.symbol: o for o in oms.generate_orders(t, acct(), PRICES)}
    assert orders["AAA"].side == Side.BUY and orders["AAA"].quantity == 200
    assert orders["BBB"].side == Side.SELL and orders["BBB"].quantity == 200
    assert orders["AAA"].reference_price == 100.0
    assert orders["AAA"].order_type.value == "moo"


def test_generate_orders_closes_and_lot_rounding(oms: OrderManager) -> None:
    t = make_target({"AAA": 0.0234})  # 234 sh -> 200 with lot 100
    orders = {o.symbol: o for o in oms.generate_orders(t, acct({"CCC": 500}), PRICES, lot_size=100)}
    assert orders["AAA"].quantity == 200
    assert orders["CCC"].side == Side.SELL and orders["CCC"].quantity == 500


def test_generate_orders_delta_and_min_notional(oms: OrderManager) -> None:
    t = make_target({"AAA": 0.02, "BBB": 0.0})
    assert oms.generate_orders(t, acct({"AAA": 200}), PRICES) == []  # already at target
    t2 = make_target({"CCC": 0.0001})  # 5 shares * 20 = $100 -> exactly min, kept
    assert len(oms.generate_orders(t2, acct(), PRICES)) == 1
    t3 = make_target({"CCC": 0.00009})  # 4 shares * 20 = $80 -> skipped
    assert oms.generate_orders(t3, acct(), PRICES) == []


def test_generate_orders_missing_price(oms: OrderManager) -> None:
    with pytest.raises(ExecutionError):
        oms.generate_orders(make_target({"ZZZ": 0.01}), acct(), PRICES)


# --------------------------------------------------------------------- pretrade
def _orders(
    oms: OrderManager, w: dict[str, float], positions: dict[str, int] | None = None
) -> list[Order]:
    return oms.generate_orders(make_target(w), acct(positions), PRICES)


def _limits(res: RiskCheckResult) -> set[str]:
    return {b.limit for b in res.hard_breaches}


def test_pretrade_breaches(oms: OrderManager) -> None:
    cfg = PretradeConfig()
    big = _orders(oms, {"AAA": 0.10})
    assert "order_notional_frac_nav" in _limits(check_orders(big, acct(), PRICES, ADV, cfg))
    small = _orders(oms, {"AAA": 0.02})
    assert "adv_participation" in _limits(check_orders(small, acct(), PRICES, {"AAA": 1e5}, cfg))
    cheap = _orders(oms, {"CCC": 0.01})
    assert "min_price" in _limits(check_orders(cheap, acct(), {"CCC": 4.0}, ADV, cfg))
    assert "duplicate_symbol" in _limits(check_orders(small + small, acct(), PRICES, ADV, cfg))
    short = _orders(oms, {"AAA": -0.01})
    res = check_orders(short, acct(), PRICES, ADV, cfg.model_copy(update={"allow_short": False}))
    assert "short_sell_disallowed" in _limits(res)
    assert check_orders(short, acct(), PRICES, ADV, cfg).passed
    gross = _orders(oms, {"AAA": 0.02, "BBB": 0.02})
    res = check_orders(
        gross, acct(), PRICES, ADV, cfg.model_copy(update={"max_batch_gross_frac_nav": 0.03})
    )
    assert "batch_gross_frac_nav" in _limits(res)
    ok = check_orders(small, acct(), PRICES, ADV, cfg)
    assert ok.passed and not ok.breaches


def test_pretrade_sell_of_long_allowed_when_no_short(oms: OrderManager) -> None:
    sell = _orders(oms, {"AAA": 0.0}, {"AAA": 100})
    cfg = PretradeConfig(allow_short=False)
    assert check_orders(sell, acct({"AAA": 100}), PRICES, ADV, cfg).passed


def test_hard_breach_batch_rejected_and_unsubmittable(oms: OrderManager) -> None:
    batch = oms.create_batch(make_target({"AAA": 0.10}), acct(), PRICES, ADV)
    assert batch.status == BatchStatus.REJECTED and batch.escalation_reasons
    with pytest.raises(ExecutionError):
        oms.submit(batch.id)
    with pytest.raises(ExecutionError):
        oms.approve(batch.id, "human:alice")
    assert _status(oms.store, batch.id) == BatchStatus.REJECTED


def test_target_hard_breach_rejects(oms: OrderManager) -> None:
    rc = RiskCheckResult(
        passed=False,
        breaches=[LimitBreach(limit="max_gross", value=3, threshold=2, severity=Severity.HARD)],
    )
    t = TargetPortfolio(
        strategy="t", as_of=date(2024, 1, 2), nav=NAV, weights={"AAA": 0.01}, risk_check=rc
    )
    batch = oms.create_batch(t, acct(), PRICES, ADV)
    assert batch.status == BatchStatus.REJECTED
    assert any(b.limit == "max_gross" for b in batch.pretrade.breaches)


# ---------------------------------------------------------------- approval gate
def _pending(oms: OrderManager) -> OrderBatch:
    b = oms.create_batch(make_target({"AAA": 0.02, "BBB": 0.01}), acct(), PRICES, ADV)
    assert b.status == BatchStatus.PENDING_APPROVAL
    return b


def test_submit_before_approval_raises(oms: OrderManager, broker: SimBroker) -> None:
    b = _pending(oms)
    with pytest.raises(ApprovalRequired):
        oms.submit(b.id)
    assert not broker._orders


@pytest.mark.parametrize("who", ["agent:research", "alice", "human:", "decision:x"])
def test_non_human_approver_refused(oms: OrderManager, who: str) -> None:
    b = _pending(oms)
    with pytest.raises(ExecutionError):
        oms.approve(b.id, who)
    with pytest.raises(ExecutionError):
        oms.reject(b.id, who)
    assert _status(oms.store, b.id) == BatchStatus.PENDING_APPROVAL


def test_human_approval_then_submit(oms: OrderManager, broker: SimBroker) -> None:
    b = _pending(oms)
    b = oms.approve(b.id, "human:alice", "ok")
    assert b.status == BatchStatus.APPROVED and b.approvals[0].approver == "human:alice"
    b = oms.submit(b.id)
    assert b.status == BatchStatus.SUBMITTED
    assert all(o.broker_order_id and o.status == OrderStatus.SUBMITTED for o in b.orders)
    assert len(broker._orders) == 2


def test_illegal_transitions(oms: OrderManager) -> None:
    b = _pending(oms)
    oms.approve(b.id, "human:a")
    with pytest.raises(ExecutionError):
        oms.approve(b.id, "human:a")  # approved -> approved
    oms.submit(b.id)
    with pytest.raises(ExecutionError):
        oms.submit(b.id)
    with pytest.raises(ExecutionError):
        oms.reject(b.id, "human:a")  # submitted -> rejected
    r = _pending(oms)
    oms.reject(r.id, "human:a", "no")
    with pytest.raises(ExecutionError):
        oms.approve(r.id, "human:a")
    with pytest.raises(ExecutionError):
        oms.submit(r.id)
    with pytest.raises(ExecutionError):
        oms.approve("nope", "human:a")


def test_no_approval_mode_with_escalation_still_blocks(
    broker: SimBroker, store: ExecutionStore
) -> None:
    m = OrderManager(broker, store, PretradeConfig(), require_approval=False)
    b = m.create_batch(make_target({"AAA": 0.02}), acct(), PRICES, ADV)
    m.add_escalation(b.id, "decision layer: low confidence")
    with pytest.raises(ApprovalRequired):
        m.submit(b.id)
    assert _status(store, b.id) == BatchStatus.PENDING_APPROVAL
    m.approve(b.id, "human:bob")  # a human resolves the escalation
    assert m.submit(b.id).status == BatchStatus.SUBMITTED


def test_no_approval_mode_without_escalation_submits(
    broker: SimBroker, store: ExecutionStore
) -> None:
    m = OrderManager(broker, store, PretradeConfig(), require_approval=False)
    b = m.create_batch(make_target({"AAA": 0.02}), acct(), PRICES, ADV)
    assert m.submit(b.id).status == BatchStatus.SUBMITTED


def test_escalation_only_while_pending(oms: OrderManager) -> None:
    b = _pending(oms)
    oms.approve(b.id, "human:a")
    with pytest.raises(ExecutionError):
        oms.add_escalation(b.id, "late")


def test_broker_failure_marks_failed(oms: OrderManager, broker: SimBroker) -> None:
    real = broker.submit
    calls = {"n": 0}

    def flaky(order: Order) -> str:
        calls["n"] += 1
        if calls["n"] == 2:
            raise BrokerError("boom")
        return real(order)

    broker.submit = flaky  # type: ignore[method-assign]
    b = _pending(oms)
    oms.approve(b.id, "human:a")
    out = oms.submit(b.id)
    assert out.status == BatchStatus.FAILED
    assert "1/2" in out.escalation_reasons[-1]
    assert [o.status for o in out.orders] == [OrderStatus.SUBMITTED, OrderStatus.REJECTED]
