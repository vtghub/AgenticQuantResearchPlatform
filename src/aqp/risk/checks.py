"""Pre-trade / post-optimisation evaluation of every ``RiskLimits`` field.

Conventions: weights are fractions of NAV; tolerance 1e-6 absolute. Turnover is only
tested when a non-empty previous book is given (the initial build of a book is not
turnover-limited). ADV participation needs ``adv_dollar`` and ``nav``; a traded name
with unknown/zero ADV is a breach (liquidity cannot be verified). Ex-ante vol above
``target_ann_vol`` is a WARN; above ``max_ann_vol`` it is HARD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from aqp.core.schemas import LimitBreach, RiskCheckResult, RiskLimits, Severity
from aqp.risk.model import RiskModelSnapshot

TOL = 1e-6


def _breach(
    limit: str, value: float, threshold: float, detail: str = "", sev: Severity = Severity.HARD
) -> LimitBreach:
    return LimitBreach(
        limit=limit, value=float(value), threshold=float(threshold), severity=sev, detail=detail
    )


def check_portfolio(
    weights: pd.Series,
    limits: RiskLimits,
    *,
    risk: RiskModelSnapshot | None,
    sectors: pd.Series,
    prev_weights: pd.Series | None = None,
    adv_dollar: pd.Series | None = None,
    nav: float | None = None,
    prices: pd.Series | None = None,
) -> RiskCheckResult:
    w = weights.astype(float).fillna(0.0)
    breaches: list[LimitBreach] = []
    gross = float(w.abs().sum())
    net = float(w.sum())

    if gross > limits.max_gross + TOL:
        breaches.append(_breach("max_gross", gross, limits.max_gross))
    if abs(net) > limits.max_net_abs + TOL:
        breaches.append(_breach("max_net_abs", abs(net), limits.max_net_abs))
    if len(w):
        biggest = float(w.abs().max())
        if biggest > limits.max_position + TOL:
            breaches.append(
                _breach("max_position", biggest, limits.max_position, str(w.abs().idxmax()))
            )
    if limits.long_only and len(w) and float(w.min()) < -TOL:
        breaches.append(_breach("long_only", float(w.min()), 0.0, str(w.idxmin())))

    sec_net = w.groupby(sectors.reindex(w.index).fillna("Unknown")).sum()
    if len(sec_net) and float(sec_net.abs().max()) > limits.max_sector_net_abs + TOL:
        breaches.append(
            _breach("max_sector_net_abs", float(sec_net.abs().max()), limits.max_sector_net_abs,
                    str(sec_net.abs().idxmax()))
        )

    n_names = int((w.abs() > TOL).sum())
    if n_names > limits.max_names:
        breaches.append(_breach("max_names", n_names, limits.max_names))

    if prices is not None:
        px = prices.reindex(w.index)
        held = w.abs() > TOL
        bad = held & ~(px >= limits.min_price)  # NaN price on a held name also fails
        if bool(bad.any()):
            names = ",".join(map(str, w.index[bad.to_numpy()][:5]))
            low = float(px[bad].min()) if px[bad].notna().any() else float("nan")
            breaches.append(_breach("min_price", low, limits.min_price, names))

    w0: pd.Series | None = None
    if prev_weights is not None and len(prev_weights):
        w0 = prev_weights.astype(float).fillna(0.0)
    if w0 is not None and float(w0.abs().sum()) > 0:
        idx = w.index.union(w0.index)
        turnover = float((w.reindex(idx, fill_value=0.0) - w0.reindex(idx, fill_value=0.0))
                         .abs().sum())
        if turnover > limits.max_turnover + TOL:
            breaches.append(_breach("max_turnover", turnover, limits.max_turnover))

    if adv_dollar is not None and nav is not None:
        idx = w.index if w0 is None else w.index.union(w0.index)
        base = w0.reindex(idx, fill_value=0.0) if w0 is not None else pd.Series(0.0, index=idx)
        trade = (w.reindex(idx, fill_value=0.0) - base).abs() * nav
        adv = adv_dollar.reindex(idx)
        traded = trade > 1e-6 * max(nav, 1.0)
        cap = limits.max_adv_participation * adv
        viol = traded & ~(trade <= cap + TOL * nav)  # unknown ADV (NaN) -> violation
        if bool(viol.any()):
            ratio = (trade / adv.replace(0.0, np.nan))[viol]
            worst = float(ratio.max()) if ratio.notna().any() else float("inf")
            names = ",".join(map(str, idx[viol.to_numpy()][:5]))
            breaches.append(_breach("max_adv_participation", worst, limits.max_adv_participation,
                                    names))

    ex_ante_vol: float | None = None
    beta: float | None = None
    if risk is not None:
        beta = risk.portfolio_beta(w)
        ex_ante_vol = risk.portfolio_vol(w)
        if abs(beta) > limits.max_beta_abs + TOL:
            breaches.append(_breach("max_beta_abs", abs(beta), limits.max_beta_abs))
        if ex_ante_vol > limits.max_ann_vol + TOL:
            breaches.append(_breach("max_ann_vol", ex_ante_vol, limits.max_ann_vol))
        elif ex_ante_vol > limits.target_ann_vol + TOL:
            breaches.append(
                _breach("target_ann_vol", ex_ante_vol, limits.target_ann_vol,
                        "above vol target", Severity.WARN)
            )

    passed = not any(b.severity == Severity.HARD for b in breaches)
    return RiskCheckResult(
        passed=passed, breaches=breaches, ex_ante_vol=ex_ante_vol, beta=beta,
        gross=gross, net=net,
    )
