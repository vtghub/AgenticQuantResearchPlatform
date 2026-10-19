"""Pre-trade checks: last line of defence before orders reach a broker.

Breaches here are HARD (they block the batch) except missing-ADV, which is a WARN.
The checks are independent of the optimizer's constraints so an upstream bug cannot slip through.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, Field

from aqp.core.schemas import (
    AccountSnapshot,
    LimitBreach,
    Order,
    RiskCheckResult,
    Severity,
    Side,
)


class PretradeConfig(BaseModel):
    max_order_notional_frac_nav: float = Field(default=0.05, gt=0)  # fat-finger guard
    max_adv_participation: float = Field(default=0.05, gt=0, le=1)
    min_price: float = Field(default=5.0, ge=0)
    min_trade_notional: float = Field(default=100.0, ge=0)
    allow_short: bool = True
    max_batch_gross_frac_nav: float = Field(default=2.5, gt=0)


def check_orders(
    orders: Sequence[Order],
    account: AccountSnapshot,
    prices: Mapping[str, float],
    adv_dollar: Mapping[str, float],
    cfg: PretradeConfig,
) -> RiskCheckResult:
    """Validate a batch of orders against ``cfg``; reports breaches, never raises."""
    breaches: list[LimitBreach] = []
    nav = account.equity

    def add(limit: str, value: float, threshold: float, detail: str) -> None:
        breaches.append(
            LimitBreach(
                limit=limit, value=value, threshold=threshold, severity=Severity.HARD, detail=detail
            )
        )

    if nav <= 0:
        add("nav_positive", nav, 0.0, "account equity must be positive")

    for sym, n in Counter(o.symbol for o in orders).items():
        if n > 1:
            add("duplicate_symbol", float(n), 1.0, f"{n} orders for {sym}")

    gross = 0.0
    for o in orders:
        px = prices.get(o.symbol, o.reference_price)
        notional = o.quantity * px
        gross += notional
        if nav > 0 and notional > cfg.max_order_notional_frac_nav * nav:
            add(
                "order_notional_frac_nav",
                notional / nav,
                cfg.max_order_notional_frac_nav,
                f"{o.symbol} {o.side.value} {o.quantity} @ {px:.2f}",
            )
        if px < cfg.min_price:
            add("min_price", px, cfg.min_price, f"{o.symbol} price below minimum")
        adv = adv_dollar.get(o.symbol)
        if adv is None or adv <= 0:
            breaches.append(
                LimitBreach(
                    limit="adv_unknown",
                    value=0.0,
                    threshold=0.0,
                    severity=Severity.WARN,
                    detail=f"no ADV for {o.symbol}",
                )
            )
        elif notional > cfg.max_adv_participation * adv:
            add(
                "adv_participation",
                notional / adv,
                cfg.max_adv_participation,
                f"{o.symbol} notional {notional:,.0f} vs ADV$ {adv:,.0f}",
            )
        if not cfg.allow_short and o.side == Side.SELL:
            pos = account.positions.get(o.symbol)
            held = max(pos.quantity, 0) if pos is not None else 0
            if o.quantity > held:
                add(
                    "short_sell_disallowed",
                    float(o.quantity - held),
                    0.0,
                    f"{o.symbol} sell {o.quantity} exceeds long position {held}",
                )

    gross_frac = gross / nav if nav > 0 else None
    if gross_frac is not None and gross_frac > cfg.max_batch_gross_frac_nav:
        add("batch_gross_frac_nav", gross_frac, cfg.max_batch_gross_frac_nav, "batch too large")

    hard = [b for b in breaches if b.severity == Severity.HARD]
    return RiskCheckResult(passed=not hard, breaches=breaches, gross=gross_frac)
