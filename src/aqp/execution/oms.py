"""Order management: target -> orders -> pre-trade -> human approval -> broker -> reconcile.

Safety invariants enforced here:
* Only approvers prefixed ``human:`` can approve or reject; agents never can.
* A batch with HARD breaches is REJECTED at creation and can never be submitted.
* ``submit`` only proceeds from APPROVED, or (when approval is switched off) from
  PENDING_APPROVAL with no escalation reasons.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from aqp.core.errors import ApprovalRequired, BrokerError, ExecutionError
from aqp.core.interfaces import Broker
from aqp.core.logging import get_logger
from aqp.core.schemas import (
    AccountSnapshot,
    Approval,
    BatchStatus,
    Fill,
    Order,
    OrderBatch,
    OrderStatus,
    OrderType,
    RiskCheckResult,
    Side,
    TargetPortfolio,
)
from aqp.execution.pretrade import PretradeConfig, check_orders
from aqp.execution.store import ExecutionStore

log = get_logger(__name__)

ALLOWED_TRANSITIONS: dict[BatchStatus, frozenset[BatchStatus]] = {
    BatchStatus.PENDING_APPROVAL: frozenset(
        {BatchStatus.APPROVED, BatchStatus.REJECTED, BatchStatus.SUBMITTED}
    ),
    BatchStatus.APPROVED: frozenset({BatchStatus.REJECTED, BatchStatus.SUBMITTED}),
    BatchStatus.SUBMITTED: frozenset({BatchStatus.COMPLETED, BatchStatus.FAILED}),
    BatchStatus.REJECTED: frozenset(),
    BatchStatus.COMPLETED: frozenset(),
    BatchStatus.FAILED: frozenset(),
}

_TERMINAL_ORDER = {
    OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.REJECTED,
}


def _round_down_to_lot(shares: float, lot_size: int) -> int:
    """Round |shares| down to a lot multiple, keeping the sign (never over-sizes)."""
    lots = math.floor(abs(shares) / lot_size + 1e-9)
    return int(math.copysign(lots * lot_size, shares)) if lots else 0


class OrderManager:
    def __init__(
        self,
        broker: Broker,
        store: ExecutionStore,
        pretrade_cfg: PretradeConfig | None = None,
        require_approval: bool = True,
    ) -> None:
        self.broker = broker
        self.store = store
        self.pretrade_cfg = pretrade_cfg or PretradeConfig()
        self.require_approval = require_approval

    # ------------------------------------------------------------ generation
    def generate_orders(
        self,
        target: TargetPortfolio,
        account: AccountSnapshot,
        prices: Mapping[str, float],
        *,
        lot_size: int = 1,
    ) -> list[Order]:
        """Diff target shares vs current positions; closes names absent from the target."""
        if lot_size < 1:
            raise ExecutionError("lot_size must be >= 1")
        nav = account.equity
        orders: list[Order] = []
        for sym in sorted(set(target.weights) | set(account.positions)):
            pos = account.positions.get(sym)
            current = pos.quantity if pos is not None else 0
            weight = target.weights.get(sym, 0.0)
            px = prices.get(sym)
            if px is None and pos is not None and pos.market_price is not None:
                px = pos.market_price
            if px is None or not math.isfinite(px) or px <= 0:
                if weight == 0.0 and current == 0:
                    continue
                raise ExecutionError(f"no valid price for {sym}; cannot size order")
            tgt = _round_down_to_lot(weight * nav / px, lot_size)
            delta = tgt - current
            if delta == 0 or abs(delta) * px < self.pretrade_cfg.min_trade_notional:
                continue
            orders.append(
                Order(
                    symbol=sym,
                    side=Side.BUY if delta > 0 else Side.SELL,
                    quantity=abs(delta),
                    order_type=OrderType.MOO,
                    reference_price=float(px),
                )
            )
        return orders

    def create_batch(
        self,
        target: TargetPortfolio,
        account: AccountSnapshot,
        prices: Mapping[str, float],
        adv_dollar: Mapping[str, float],
        *,
        lot_size: int = 1,
    ) -> OrderBatch:
        orders = self.generate_orders(target, account, prices, lot_size=lot_size)
        pre = check_orders(orders, account, prices, adv_dollar, self.pretrade_cfg)
        breaches = [*pre.breaches, *target.risk_check.breaches]
        hard = [b for b in breaches if b.severity.value == "hard"]
        combined = RiskCheckResult(
            passed=not hard and target.risk_check.passed,
            breaches=breaches,
            ex_ante_vol=target.risk_check.ex_ante_vol,
            beta=target.risk_check.beta,
            gross=pre.gross,
            net=target.risk_check.net,
        )
        batch = OrderBatch(
            strategy=target.strategy,
            as_of=target.as_of,
            target_portfolio_id=target.id,
            orders=orders,
            pretrade=combined,
        )
        for o in batch.orders:
            o.batch_id = batch.id
        if hard or not target.risk_check.passed:
            batch.status = BatchStatus.REJECTED
            batch.escalation_reasons = [
                f"hard breach {b.limit}: {b.detail}".strip() for b in hard
            ] or ["target risk check failed"]
            log.warning("batch_rejected", batch_id=batch.id, n_hard=len(hard))
        elif not orders:
            # Nothing to trade (book already at target): there is nothing for a human to approve,
            # and an open empty batch would only block the next day's rebalance.
            batch.status = BatchStatus.COMPLETED
        else:
            batch.status = BatchStatus.PENDING_APPROVAL
        self.store.save_batch(batch)
        log.info("batch_created", batch_id=batch.id, status=batch.status.value, n=len(orders))
        return batch

    # ------------------------------------------------------------- lifecycle
    def _load(self, batch_id: str) -> OrderBatch:
        batch = self.store.get_batch(batch_id)
        if batch is None:
            raise ExecutionError(f"unknown batch {batch_id}")
        return batch

    @staticmethod
    def _transition(batch: OrderBatch, new: BatchStatus) -> None:
        if new not in ALLOWED_TRANSITIONS[batch.status]:
            raise ExecutionError(f"illegal batch transition {batch.status.value} -> {new.value}")
        batch.status = new

    @staticmethod
    def _check_human(approver: str) -> None:
        if not approver.startswith("human:") or not approver.removeprefix("human:").strip():
            raise ApprovalRequired(f"approver must be 'human:<id>', got {approver!r}")

    def add_escalation(self, batch_id: str, reason: str) -> OrderBatch:
        """Record an escalation; a batch with reasons can never auto-submit."""
        batch = self._load(batch_id)
        if batch.status != BatchStatus.PENDING_APPROVAL:
            raise ExecutionError(f"cannot escalate batch in status {batch.status.value}")
        batch.escalation_reasons.append(reason)
        self.store.save_batch(batch)
        return batch

    def approve(self, batch_id: str, approver: str, comment: str = "") -> OrderBatch:
        self._check_human(approver)
        batch = self._load(batch_id)
        if batch.pretrade.hard_breaches:
            raise ExecutionError("batch has hard breaches and cannot be approved")
        self._transition(batch, BatchStatus.APPROVED)
        batch.approvals.append(Approval(approver=approver, approved=True, comment=comment))
        self.store.save_batch(batch)
        log.info("batch_approved", batch_id=batch_id, approver=approver)
        return batch

    def reject(self, batch_id: str, approver: str, comment: str = "") -> OrderBatch:
        self._check_human(approver)
        batch = self._load(batch_id)
        self._transition(batch, BatchStatus.REJECTED)
        batch.approvals.append(Approval(approver=approver, approved=False, comment=comment))
        self.store.save_batch(batch)
        log.info("batch_rejected_by_human", batch_id=batch_id, approver=approver)
        return batch

    def submit(self, batch_id: str) -> OrderBatch:
        batch = self._load(batch_id)
        if batch.pretrade.hard_breaches:
            raise ExecutionError("batch has hard breaches and cannot be submitted")
        if batch.status == BatchStatus.APPROVED:
            if not any(a.approved for a in batch.approvals):
                raise ApprovalRequired("batch has no recorded human approval")
        elif batch.status == BatchStatus.PENDING_APPROVAL:
            if self.require_approval:
                raise ApprovalRequired(f"batch {batch_id} requires human approval")
            if batch.escalation_reasons:
                raise ApprovalRequired(f"batch {batch_id} has escalations; human approval required")
        else:
            raise ExecutionError(f"illegal batch transition {batch.status.value} -> submitted")

        self._transition(batch, BatchStatus.SUBMITTED)
        self.store.save_batch(batch)  # persist intent before touching the broker
        try:
            for order in batch.orders:
                if order.broker_order_id is not None:
                    continue
                order.broker_order_id = self.broker.submit(order)
                order.status = OrderStatus.SUBMITTED
                self.store.save_order(order)
        except BrokerError as exc:
            for order in batch.orders:
                if order.broker_order_id is None and order.status == OrderStatus.NEW:
                    order.status = OrderStatus.REJECTED
                    self.store.save_order(order)
            n_sent = sum(1 for o in batch.orders if o.broker_order_id is not None)
            batch.escalation_reasons.append(
                f"submit failed after {n_sent}/{len(batch.orders)} orders sent: {exc}"
            )
            self._transition(batch, BatchStatus.FAILED)
            self.store.save_batch(batch)
            log.error("batch_submit_failed", batch_id=batch_id, error=str(exc))
            return batch
        if not batch.orders:
            self._transition(batch, BatchStatus.COMPLETED)
        self.store.save_batch(batch)
        log.info("batch_submitted", batch_id=batch_id, n=len(batch.orders))
        return batch

    # ------------------------------------------------------------- reconcile
    def reconcile(self) -> list[Fill]:
        """Apply new broker fills to orders and complete batches whose orders are all terminal."""
        applied: list[Fill] = []
        for fill in self.broker.poll_fills():
            order = self.store.get_order(fill.order_id)
            if order is None:
                log.warning("fill_for_unknown_order", order_id=fill.order_id)
                continue
            if not self.store.save_fill(fill):
                continue  # already applied
            prev_value = (order.avg_fill_price or 0.0) * order.filled_quantity
            order.filled_quantity += fill.quantity
            order.avg_fill_price = (prev_value + fill.price * fill.quantity) / order.filled_quantity
            order.status = (
                OrderStatus.FILLED
                if order.filled_quantity >= order.quantity
                else OrderStatus.PARTIALLY_FILLED
            )
            self.store.save_order(order)
            applied.append(fill)
        for batch in self.store.list_batches(BatchStatus.SUBMITTED):
            if all(o.status in _TERMINAL_ORDER for o in batch.orders):
                self._transition(batch, BatchStatus.COMPLETED)
                self.store.save_batch(batch)
        return applied
