"""Daily rebalance: ACTIVE strategy -> alpha -> regime-aware target -> order batch.

    load PIT panel ─► factor values ─► signal (alpha at as_of)
      ─► decision: market regime (typed) ─► decision: risk-aversion bucket (bounded)
      ─► risk model + optimizer under hard limits ─► TargetPortfolio
      ─► OMS: orders + pre-trade checks ─► OrderBatch (PENDING_APPROVAL | REJECTED)
      ─► decision: escalate? ─► risk agent review (advisory) ─► report

Never submits. Submission happens only through ``OrderManager.submit`` after a
human approval (or with approval disabled *and* no escalations).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from aqp.agents.schemas import RiskInput, RiskReport
from aqp.core.errors import AQPError
from aqp.core.logging import get_logger
from aqp.core.panel import PanelData
from aqp.core.schemas import OrderBatch, PolicyAction, Severity, TargetPortfolio
from aqp.features import evaluate
from aqp.orchestration.platform import Platform
from aqp.orchestration.strategies import StrategyStatus
from aqp.portfolio import build_target_portfolio
from aqp.portfolio.construction import market_inputs
from aqp.risk import load_limits
from aqp.signals import build_signal

log = get_logger(__name__)


@dataclass
class RebalanceReport:
    strategy: str
    as_of: date
    regime: dict[str, float] = field(default_factory=dict)
    risk_aversion_bucket: str | None = None
    target: TargetPortfolio | None = None
    batch: OrderBatch | None = None
    risk_review: RiskReport | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy, "as_of": self.as_of.isoformat(), "regime": self.regime,
            "risk_aversion_bucket": self.risk_aversion_bucket,
            "target": self.target.model_dump(mode="json") if self.target else None,
            "batch": self.batch.model_dump(mode="json") if self.batch else None,
            "risk_review": self.risk_review.model_dump() if self.risk_review else None,
            "notes": self.notes,
        }


def regime_features(panel: PanelData, macro: pd.DataFrame | None) -> dict[str, float]:
    """Inputs for the ``risk.regime`` decision, from macro data when available, else a
    realised-vol proxy for VIX computed from the equal-weighted universe return."""
    ew = pd.Series(panel.masked(panel.field("ret_1d")).mean(axis=1), dtype=float).dropna()
    realised = float(ew.tail(21).std() * np.sqrt(252) * 100) if len(ew) > 21 else 20.0
    prev = float(ew.iloc[-42:-21].std() * np.sqrt(252) * 100) if len(ew) > 42 else realised
    trend = float(np.prod(1.0 + ew.tail(63).to_numpy()) - 1.0) if len(ew) > 63 else 0.0
    feats = {"vix": realised, "vix_change_20d": realised - prev, "credit_spread": 4.0,
             "trend_63d": trend}
    if macro is not None and not macro.empty:
        m = macro.ffill()
        if "VIXCLS" in m and m["VIXCLS"].notna().any():
            v = m["VIXCLS"].dropna()
            feats["vix"] = float(v.iloc[-1])
            vals = v.to_numpy(dtype=float)
            feats["vix_change_20d"] = float(vals[-1] - vals[-21]) if len(vals) > 21 else 0.0
        if "BAMLH0A0HYM2" in m and m["BAMLH0A0HYM2"].notna().any():
            feats["credit_spread"] = float(m["BAMLH0A0HYM2"].dropna().iloc[-1])
    return feats


class RebalancePipeline:
    def __init__(self, platform: Platform, *, lookback_days: int = 900) -> None:
        self.p = platform
        self.lookback_days = lookback_days

    def run(self, strategy: str, *, as_of: date | None = None, panel: PanelData | None = None,
            macro: pd.DataFrame | None = None) -> RebalanceReport:
        spec, status, _ = self.p.strategies.get(strategy)
        if status != StrategyStatus.ACTIVE:
            raise AQPError(f"strategy '{strategy}' is {status.value}; a human must activate it "
                           "before it can trade")
        if panel is None:
            end = as_of or date.today()
            panel = self.p.load_panel(end - timedelta(days=self.lookback_days), end)
        ts = pd.Timestamp(as_of) if as_of else panel.dates[-1]
        panel = panel.slice(end=ts)
        ts = panel.dates[-1]
        report = RebalanceReport(strategy=strategy, as_of=ts.date())

        # 1. alpha
        reg = self.p.factor_registry
        values = {name: evaluate(reg.get(name).expression, panel) for name in spec.factors}
        alpha = build_signal(spec, values, panel).alpha
        alpha_today = pd.Series(alpha.loc[ts], dtype=float).dropna()
        if alpha_today.empty:
            raise AQPError(f"no alpha available for {strategy} on {ts.date()}")

        # 2. regime + bounded risk-aversion bucket (typed decisions)
        regime = self.p.decisions.decide("risk.regime", regime_features(panel, macro))
        report.regime = regime.choice_probs or {}
        bucket_dec = self.p.decisions.decide("portfolio.risk_aversion_bucket",
                                             {"regime_probs": report.regime})
        bucket = bucket_dec.top_choice if bucket_dec.action == PolicyAction.ACT else "medium"
        report.risk_aversion_bucket = bucket

        # 3. target portfolio under hard limits
        account = self.p.broker.account()
        prev = _current_weights(account.positions, account.equity, panel, ts)
        limits = load_limits(strategy, self.p.settings)
        target = build_target_portfolio(strategy, alpha_today, panel, ts, account.equity,
                                        prev_weights=prev, limits=limits,
                                        risk_aversion_bucket=bucket)
        report.target = target

        # 4. orders + pre-trade checks (batch is never submitted here)
        adv, prices = market_inputs(panel, ts)
        batch = self.p.oms.create_batch(target, account, _as_map(prices), _as_map(adv))
        # 5. escalation decision (adds reasons only; cannot approve)
        hard = [b for b in batch.pretrade.breaches if b.severity == Severity.HARD]
        warn = [b for b in batch.pretrade.breaches if b.severity == Severity.WARN]
        nav = max(account.equity, 1.0)
        esc = self.p.decisions.decide("execution.escalate_batch", {
            "n_hard_breaches": len(hard), "n_warn_breaches": len(warn),
            "gross_notional_frac_nav": batch.gross_notional / nav, "n_orders": len(batch.orders),
            "max_order_frac_nav": max((o.notional for o in batch.orders), default=0.0) / nav})
        if esc.action in (PolicyAction.ACT, PolicyAction.ESCALATE) and batch.orders \
                and batch.status.value == "pending_approval":
            batch = self.p.oms.add_escalation(
                batch.id, f"decision execution.escalate_batch p={esc.probability} "
                          f"({esc.provider})")
        report.batch = batch

        # 6. advisory risk review
        review = self.p.risk_agent.run(RiskInput(
            strategy=strategy, as_of=ts.date().isoformat(),
            portfolio_summary=_summary(target, panel),
            breaches=[b.model_dump(mode="json") for b in target.risk_check.breaches],
            regime=report.regime))
        report.risk_review = review.output
        if review.output and review.output.recommend_human_review \
                and batch.status.value == "pending_approval":
            report.batch = self.p.oms.add_escalation(batch.id, "risk agent recommends review")
        return report


def _as_map(s: pd.Series) -> dict[str, float]:
    return {str(k): float(v) for k, v in s.dropna().items()}


def _current_weights(positions: dict[str, Any], nav: float, panel: PanelData,
                     ts: pd.Timestamp) -> pd.Series:
    if not positions or nav <= 0:
        return pd.Series(dtype=float)
    px = panel.field("close").loc[ts]
    w = {s: p.quantity * float(px.get(s, p.avg_cost)) / nav for s, p in positions.items()}
    return pd.Series(w, dtype=float)


def _summary(t: TargetPortfolio, panel: PanelData) -> dict[str, Any]:
    w = pd.Series(t.weights, dtype=float)
    sectors = panel.sector_of(w.index)
    top = w.reindex(w.abs().sort_values(ascending=False).index).head(10)
    return {
        "gross": round(t.gross, 4), "net": round(t.net, 4), "n_names": int((w != 0).sum()),
        "ex_ante_vol": t.ex_ante_vol, "beta": t.risk_check.beta,
        "top_positions": {k: round(v, 4) for k, v in top.items()},
        "sector_net": {k: round(v, 4) for k, v in w.groupby(sectors).sum().items()},
    }
