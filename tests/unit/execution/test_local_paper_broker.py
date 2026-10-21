"""LocalPaperBroker: the account survives between processes and fills come from stored bars."""

from __future__ import annotations

from collections.abc import Collection
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import Engine

from aqp.core.db import make_engine
from aqp.core.errors import BrokerError
from aqp.core.schemas import Order, Side
from aqp.execution.brokers.local_paper import LocalPaperBroker, snapshot_orders

D0, D1, D2 = date(2026, 10, 19), date(2026, 10, 20), date(2026, 10, 21)


class FakePrices:
    """bars[symbol] = {date: (open, close)}"""

    def __init__(self) -> None:
        self.bars: dict[str, dict[date, tuple[float, float]]] = {}

    def add(self, day: date, **opens: float) -> None:
        for sym, px in opens.items():
            self.bars.setdefault(sym, {})[day] = (px, px * 1.01)

    def first_open_after(
        self, symbols: Collection[str], after: date
    ) -> dict[str, tuple[date, float]]:
        out: dict[str, tuple[date, float]] = {}
        for s in symbols:
            later = sorted(d for d in self.bars.get(s, {}) if d > after)
            if later:
                out[s] = (later[0], self.bars[s][later[0]][0])
        return out

    def last_close(self, symbols: Collection[str]) -> tuple[date | None, dict[str, float]]:
        days = [d for b in self.bars.values() for d in b]
        closes = {s: self.bars[s][max(self.bars[s])][1] for s in symbols if s in self.bars}
        return (max(days) if days else None), closes


@pytest.fixture
def engine(tmp_path) -> Engine:
    return make_engine(f"sqlite:///{(tmp_path / 'p.sqlite').as_posix()}")


NY = ZoneInfo("America/New_York")


def broker(
    engine: Engine, prices: FakePrices, today: date, at: time = time(18, 0)
) -> LocalPaperBroker:
    """A *new* instance each time = a new CLI process over the same database.

    ``today``/``at`` set the New York wall clock (default: evening, after the close).
    """
    return LocalPaperBroker(engine, prices, 100_000.0, commission_bps=0, slippage_bps=0,
                            clock=lambda: datetime.combine(today, at, tzinfo=NY))


def order(oid: str, sym: str, side: Side, qty: int) -> Order:
    return Order(id=oid, symbol=sym, side=side, quantity=qty, reference_price=100.0)


def test_account_persists_and_marks_to_latest_close(engine: Engine) -> None:
    px = FakePrices()
    px.add(D0, AAA=100.0)
    b1 = broker(engine, px, D0)
    assert b1.account().cash == 100_000.0
    b1.submit(order("o1", "AAA", Side.BUY, 100))
    px.add(D1, AAA=102.0)
    fills = broker(engine, px, D1).poll_fills()  # a different "process" fills it
    assert [(f.symbol, f.quantity, f.price) for f in fills] == [("AAA", 100, 102.0)]
    acct = broker(engine, px, D1).account()
    assert acct.cash == pytest.approx(100_000 - 10_200)
    assert acct.positions["AAA"].quantity == 100
    assert acct.equity == pytest.approx(100_000 - 10_200 + 100 * 102.0 * 1.01)  # marked at close


def test_no_fill_until_a_later_session_exists(engine: Engine) -> None:
    px = FakePrices()
    px.add(D0, AAA=100.0)
    b = broker(engine, px, D0)
    b.submit(order("o1", "AAA", Side.BUY, 10))
    assert b.poll_fills() == []  # same-day bar is never used (no hindsight fills)
    assert snapshot_orders(engine) == {"o1": "open"}
    px.add(D2, AAA=105.0)  # the first bar after submission may be later than D+1
    assert broker(engine, px, D2).poll_fills()[0].price == 105.0


def test_submit_is_idempotent_and_fills_apply_once(engine: Engine) -> None:
    px = FakePrices()
    px.add(D0, AAA=100.0)
    b = broker(engine, px, D0)
    first = b.submit(order("o1", "AAA", Side.BUY, 10))
    assert b.submit(order("o1", "AAA", Side.BUY, 10)) == first
    px.add(D1, AAA=100.0)
    broker(engine, px, D1).poll_fills()
    again = broker(engine, px, D1).poll_fills()  # re-delivered for the OMS, not re-filled
    assert len(again) == 1
    assert broker(engine, px, D1).account().positions["AAA"].quantity == 10


def test_sell_short_and_close_round_trip(engine: Engine) -> None:
    px = FakePrices()
    px.add(D0, AAA=100.0)
    broker(engine, px, D0).submit(order("s1", "AAA", Side.SELL, 50))
    px.add(D1, AAA=100.0)
    broker(engine, px, D1).poll_fills()
    assert broker(engine, px, D1).account().positions["AAA"].quantity == -50
    broker(engine, px, D1).submit(order("b1", "AAA", Side.BUY, 50))
    px.add(D2, AAA=90.0)
    broker(engine, px, D2).poll_fills()
    acct = broker(engine, px, D2).account()
    assert "AAA" not in acct.positions
    assert acct.cash == pytest.approx(100_000 + 50 * 100.0 - 50 * 90.0)  # short profit


def test_symbol_without_a_bar_stays_open_and_cancel_works(engine: Engine) -> None:
    px = FakePrices()
    px.add(D0, AAA=100.0, ZZZ=10.0)
    b = broker(engine, px, D0)
    bid = b.submit(order("o1", "ZZZ", Side.BUY, 10))
    px.add(D1, AAA=100.0)  # ZZZ has no new bar
    assert broker(engine, px, D1).poll_fills() == []
    broker(engine, px, D1).cancel(bid)
    assert snapshot_orders(engine)["o1"] == "cancelled"
    with pytest.raises(BrokerError):
        broker(engine, px, D1).cancel(bid)  # no longer open
    with pytest.raises(BrokerError):
        broker(engine, px, D1).cancel("nope")


def test_commission_and_slippage_are_applied(engine: Engine) -> None:
    px = FakePrices()
    px.add(D0, AAA=100.0)
    b = LocalPaperBroker(engine, px, 100_000.0, commission_bps=10, slippage_bps=10,
                         clock=lambda: datetime.combine(D0, time(18, 0), tzinfo=NY))
    b.submit(order("o1", "AAA", Side.BUY, 100))
    px.add(D1, AAA=100.0)
    fill = b.poll_fills()[0]
    assert fill.price == pytest.approx(100.1)  # +10 bp slippage on a buy
    assert fill.fees == pytest.approx(100 * 100.1 * 10 / 1e4)


def test_submission_time_decides_which_open_is_eligible(engine: Engine) -> None:
    px = FakePrices()
    px.add(D0, AAA=100.0)
    px.add(D1, AAA=101.0)
    px.add(D2, AAA=102.0)
    # before 09:30 ET on D1 -> D1's open is still in the future -> fills at D1's open
    broker(engine, px, D1, time(8, 0)).submit(order("early", "AAA", Side.BUY, 1))
    # 10:00 ET on D1 -> D1's open has passed -> fills at D2's open
    broker(engine, px, D1, time(10, 0)).submit(order("late", "AAA", Side.BUY, 1))
    fills = {f.order_id: f.price for f in broker(engine, px, D2).poll_fills()}
    assert fills == {"early": 101.0, "late": 102.0}
