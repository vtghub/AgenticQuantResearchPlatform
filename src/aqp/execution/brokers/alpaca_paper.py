"""Alpaca PAPER-trading adapter over raw httpx.

Safety: the constructor refuses any base URL whose scheme/host is not exactly
``https://paper-api.alpaca.markets``; there is deliberately no override, so live
trading cannot be configured. Requests are always built from the validated URL
(an injected client's own base_url is never used).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_fixed,
)

from aqp.core.errors import BrokerError
from aqp.core.logging import get_logger
from aqp.core.schemas import AccountSnapshot, Fill, Order, OrderType, Position, Side

log = get_logger(__name__)

PAPER_HOST = "paper-api.alpaca.markets"
_TIMEOUT = httpx.Timeout(10.0, connect=5.0)


class _Retryable(Exception):
    """Internal: transient failure (5xx / connect / timeout) worth retrying."""


def _validate_base_url(base_url: str) -> str:
    parts = urlsplit(base_url)
    try:
        port = parts.port
    except ValueError as exc:
        raise BrokerError(f"invalid broker URL {base_url!r}") from exc
    if (
        parts.scheme != "https"
        or parts.hostname != PAPER_HOST
        or parts.username is not None
        or parts.password is not None
        or port not in (None, 443)
    ):
        raise BrokerError(f"refusing non-paper Alpaca endpoint {base_url!r}")
    return f"https://{PAPER_HOST}"


class AlpacaPaperBroker:
    name = "alpaca_paper"

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        base_url: str = f"https://{PAPER_HOST}",
        client: httpx.Client | None = None,
        *,
        max_attempts: int = 3,
        retry_wait: float = 0.5,
    ) -> None:
        self._base = _validate_base_url(base_url)
        if not api_key or not secret_key:
            raise BrokerError("Alpaca api_key and secret_key are required")
        self._headers = {"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret_key}
        self._client = client or httpx.Client(timeout=_TIMEOUT)
        self._max_attempts = max_attempts
        self._retry_wait = retry_wait
        self._last_activity_id: str | None = None
        self._order_ids: dict[str, str] = {}  # broker order id -> our order id

    # ------------------------------------------------------------------ http
    def _request(
        self, method: str, path: str, *, ok_status: tuple[int, ...] = (), **kw: Any
    ) -> httpx.Response:
        """Send with retries on connect errors/timeouts/5xx only; 4xx raise BrokerError
        unless listed in ``ok_status`` (returned to the caller)."""

        @retry(
            retry=retry_if_exception_type(_Retryable),
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_fixed(self._retry_wait),
            reraise=True,
        )
        def _go() -> httpx.Response:
            try:
                resp = self._client.request(
                    method, self._base + path, headers=self._headers, timeout=_TIMEOUT, **kw
                )
            except (httpx.ConnectError, httpx.TimeoutException) as exc:
                raise _Retryable(str(exc)) from exc
            if resp.status_code >= 500:
                raise _Retryable(f"{resp.status_code} from {path}")
            return resp

        try:
            resp = _go()
        except _Retryable as exc:
            raise BrokerError(f"Alpaca request failed after retries: {exc}") from exc
        except httpx.HTTPError as exc:
            raise BrokerError(f"Alpaca request error: {exc}") from exc
        if resp.status_code >= 400 and resp.status_code not in ok_status:
            raise BrokerError(f"Alpaca {method} {path} -> {resp.status_code}: {resp.text[:200]}")
        return resp

    # ---------------------------------------------------------------- orders
    @staticmethod
    def _payload(order: Order) -> dict[str, str]:
        body = {
            "symbol": order.symbol,
            "qty": str(order.quantity),
            "side": order.side.value,
            "client_order_id": order.id,
        }
        if order.order_type == OrderType.MOO:
            body.update(type="market", time_in_force="opg")
        elif order.order_type == OrderType.MARKET:
            body.update(type="market", time_in_force="day")
        else:
            if order.limit_price is None:
                raise BrokerError("limit order requires limit_price")
            body.update(type="limit", time_in_force="day", limit_price=str(order.limit_price))
        return body

    def submit(self, order: Order) -> str:
        resp = self._request("POST", "/v2/orders", ok_status=(422,), json=self._payload(order))
        if resp.status_code == 422:
            if "client_order_id" not in resp.text:
                raise BrokerError(f"Alpaca rejected order {order.id}: {resp.text[:200]}")
            existing = self._request(
                "GET",
                "/v2/orders:by_client_order_id",
                params={"client_order_id": order.id},
            )
            broker_id = str(existing.json()["id"])
        else:
            broker_id = str(resp.json()["id"])
        self._order_ids[broker_id] = order.id
        return broker_id

    def cancel(self, broker_order_id: str) -> None:
        self._request("DELETE", f"/v2/orders/{broker_order_id}")

    # ----------------------------------------------------------------- fills
    def _our_order_id(self, broker_order_id: str) -> str:
        known = self._order_ids.get(broker_order_id)
        if known is not None:
            return known
        data = self._request("GET", f"/v2/orders/{broker_order_id}").json()
        ours = str(data["client_order_id"])
        self._order_ids[broker_order_id] = ours
        return ours

    def poll_fills(self) -> list[Fill]:
        fills: list[Fill] = []
        page_size = 100
        while True:
            params: dict[str, Any] = {"direction": "asc", "page_size": page_size}
            if self._last_activity_id is not None:
                params["page_token"] = self._last_activity_id
            rows = self._request("GET", "/v2/account/activities/FILL", params=params).json()
            for r in rows:
                qty = int(float(r["qty"]))
                if qty > 0:
                    fills.append(
                        Fill(
                            id=f"fill_{r['id']}",
                            order_id=self._our_order_id(str(r["order_id"])),
                            symbol=r["symbol"],
                            side=Side(str(r["side"]).lower()),
                            quantity=qty,
                            price=float(r["price"]),
                            at=datetime.fromisoformat(
                                str(r["transaction_time"]).replace("Z", "+00:00")
                            ).astimezone(UTC),
                        )
                    )
                self._last_activity_id = str(r["id"])
            if len(rows) < page_size:
                return fills

    # --------------------------------------------------------------- account
    def account(self) -> AccountSnapshot:
        acct = self._request("GET", "/v2/account").json()
        positions: dict[str, Position] = {}
        for p in self._request("GET", "/v2/positions").json():
            positions[p["symbol"]] = Position(
                symbol=p["symbol"],
                quantity=int(float(p["qty"])),
                avg_cost=float(p["avg_entry_price"]),
                market_price=float(p["current_price"]) if p.get("current_price") else None,
            )
        return AccountSnapshot(
            cash=float(acct["cash"]),
            equity=float(acct["equity"]),
            positions=positions,
            broker=self.name,
        )
