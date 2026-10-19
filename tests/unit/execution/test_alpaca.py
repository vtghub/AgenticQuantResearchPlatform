from __future__ import annotations

import json

import httpx
import pytest
import respx

from aqp.core.config import Settings
from aqp.core.errors import BrokerError, ConfigError
from aqp.core.schemas import Order, OrderType, Side
from aqp.execution import AlpacaPaperBroker, SimBroker, make_broker

BASE = "https://paper-api.alpaca.markets"


def make() -> AlpacaPaperBroker:
    return AlpacaPaperBroker("KEY", "SECRET", retry_wait=0)


def order() -> Order:
    return Order(id="ord_1", symbol="AAPL", side=Side.BUY, quantity=10, reference_price=100.0)


@pytest.mark.parametrize(
    "url",
    [
        "https://api.alpaca.markets",
        "https://paper-api.alpaca.markets.evil.com",
        "https://evil.com/paper-api.alpaca.markets",
        "https://paper-api.alpaca.markets@evil.com",
        "https://user:pw@paper-api.alpaca.markets",
        "http://paper-api.alpaca.markets",
        "https://paper-api.alpaca.markets:8443",
        "https://xpaper-api.alpaca.markets",
        "",
    ],
)
def test_refuses_non_paper_urls(url: str) -> None:
    with pytest.raises(BrokerError):
        AlpacaPaperBroker("k", "s", base_url=url)


@respx.mock
def test_submit_payload_and_headers() -> None:
    route = respx.post(f"{BASE}/v2/orders").mock(
        return_value=httpx.Response(200, json={"id": "brk-1"})
    )
    assert make().submit(order()) == "brk-1"
    req = route.calls.last.request
    assert req.headers["APCA-API-KEY-ID"] == "KEY"
    assert req.headers["APCA-API-SECRET-KEY"] == "SECRET"
    assert json.loads(req.content) == {
        "symbol": "AAPL",
        "qty": "10",
        "side": "buy",
        "type": "market",
        "time_in_force": "opg",
        "client_order_id": "ord_1",
    }


@respx.mock
def test_market_and_limit_payloads() -> None:
    route = respx.post(f"{BASE}/v2/orders").mock(return_value=httpx.Response(200, json={"id": "x"}))
    b = make()
    b.submit(order().model_copy(update={"order_type": OrderType.MARKET}))
    assert json.loads(route.calls.last.request.content)["time_in_force"] == "day"
    b.submit(order().model_copy(update={"order_type": OrderType.LIMIT, "limit_price": 99.5}))
    body = json.loads(route.calls.last.request.content)
    assert body["type"] == "limit" and body["limit_price"] == "99.5"
    with pytest.raises(BrokerError):
        b.submit(order().model_copy(update={"order_type": OrderType.LIMIT}))


@respx.mock
def test_duplicate_client_order_id_is_idempotent() -> None:
    respx.post(f"{BASE}/v2/orders").mock(
        return_value=httpx.Response(422, json={"message": "client_order_id must be unique"})
    )
    get = respx.get(f"{BASE}/v2/orders:by_client_order_id").mock(
        return_value=httpx.Response(200, json={"id": "brk-9"})
    )
    assert make().submit(order()) == "brk-9"
    assert get.calls.last.request.url.params["client_order_id"] == "ord_1"


@respx.mock
def test_errors_and_retries() -> None:
    respx.post(f"{BASE}/v2/orders").mock(
        return_value=httpx.Response(422, json={"message": "insufficient qty"})
    )
    with pytest.raises(BrokerError):
        make().submit(order())
    respx.reset()
    route = respx.post(f"{BASE}/v2/orders").mock(return_value=httpx.Response(403))
    with pytest.raises(BrokerError):
        make().submit(order())
    assert route.call_count == 1  # 4xx not retried
    respx.reset()
    route = respx.post(f"{BASE}/v2/orders").mock(
        side_effect=[
            httpx.Response(503),
            httpx.ConnectError("x"),
            httpx.Response(200, json={"id": "ok"}),
        ]
    )
    assert make().submit(order()) == "ok" and route.call_count == 3
    respx.reset()
    route = respx.post(f"{BASE}/v2/orders").mock(return_value=httpx.Response(500))
    with pytest.raises(BrokerError):
        make().submit(order())
    assert route.call_count == 3


@respx.mock
def test_cancel() -> None:
    route = respx.delete(f"{BASE}/v2/orders/brk-1").mock(return_value=httpx.Response(204))
    make().cancel("brk-1")
    assert route.called


@respx.mock
def test_account_mapping() -> None:
    respx.get(f"{BASE}/v2/account").mock(
        return_value=httpx.Response(200, json={"cash": "50000.5", "equity": "100000"})
    )
    respx.get(f"{BASE}/v2/positions").mock(
        return_value=httpx.Response(
            200,
            json=[
                {"symbol": "AAPL", "qty": "10", "avg_entry_price": "150", "current_price": "155"},
                {"symbol": "TSLA", "qty": "-5", "avg_entry_price": "200", "current_price": "190"},
            ],
        )
    )
    a = make().account()
    assert a.cash == 50000.5 and a.equity == 100000 and a.broker == "alpaca_paper"
    assert a.positions["TSLA"].quantity == -5 and a.positions["AAPL"].market_price == 155


@respx.mock
def test_fills_mapping_and_cursor() -> None:
    act = [
        {
            "id": "a1",
            "order_id": "brk-1",
            "symbol": "AAPL",
            "side": "buy",
            "qty": "10",
            "price": "101.25",
            "transaction_time": "2024-01-03T14:30:00.5Z",
            "type": "fill",
        },
        {
            "id": "a2",
            "order_id": "brk-2",
            "symbol": "MSFT",
            "side": "sell",
            "qty": "4",
            "price": "300",
            "transaction_time": "2024-01-03T14:30:01Z",
            "type": "partial_fill",
        },
    ]
    route = respx.get(f"{BASE}/v2/account/activities/FILL").mock(
        side_effect=[httpx.Response(200, json=act), httpx.Response(200, json=[])]
    )
    respx.get(f"{BASE}/v2/orders/brk-2").mock(
        return_value=httpx.Response(200, json={"client_order_id": "ord_2"})
    )
    b = make()
    b._order_ids["brk-1"] = "ord_1"
    fills = b.poll_fills()
    assert [(f.order_id, f.symbol, f.side, f.quantity, f.price) for f in fills] == [
        ("ord_1", "AAPL", Side.BUY, 10, 101.25),
        ("ord_2", "MSFT", Side.SELL, 4, 300.0),
    ]
    assert fills[0].id == "fill_a1" and fills[0].at.tzinfo is not None
    assert b.poll_fills() == []
    assert route.calls.last.request.url.params["page_token"] == "a2"


def test_make_broker() -> None:
    assert isinstance(make_broker(Settings(broker="sim")), SimBroker)
    with pytest.raises(ConfigError):
        make_broker(Settings(broker="alpaca_paper"))
    s = Settings(broker="alpaca_paper", alpaca_api_key="k", alpaca_secret_key="s")  # type: ignore[arg-type]
    assert isinstance(make_broker(s), AlpacaPaperBroker)
