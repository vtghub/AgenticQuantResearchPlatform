"""Daily-resolution backtest engine.

Timing convention (the single most important thing in this file)
----------------------------------------------------------------
* Row ``t`` of ``alpha`` is information known at the close of ``t``.
* Rebalance dates ``t`` are the last trading day of each week/month (or every day)
  inside ``[start, end]``.
* With ``execution_lag_days = L >= 1`` the target weights derived from ``alpha[t]``
  are traded at the close of ``t + L`` (``L`` trading days later) and first earn the
  return ``close(t+L) -> close(t+L+1)``. Returns that ``alpha[t]`` could not have
  captured (anything up to the close of ``t+L``) are never earned by these weights.
* Between trades weights drift: ``w_i <- w_i (1 + r_i) / (1 + r_p)``.
* Trade costs are charged on the day of the trade; borrow is charged every day on
  the short notional held at the start of the day. Both reduce the net return.
* Turnover is *one-way*: ``sum|w_target - w_drifted| / 2``; costs use the full
  ``sum|dw|``.
* The weight_fn receives the drifted weights held just before the trade (the weights
  that are actually being rebalanced), restricted to non-zero positions.

Holdout: the evaluated window never reaches ``holdout_start`` unless
``allow_holdout`` is set; the panel is sliced at the window end so later data is
physically unreachable by construction code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from aqp.backtest.costs import borrow_cost_rows, one_way_turnover, trade_cost
from aqp.backtest.metrics import compute_metrics
from aqp.core.errors import BacktestError, HoldoutLockedError
from aqp.core.interfaces import WeightFn
from aqp.core.logging import get_logger
from aqp.core.panel import PanelData
from aqp.core.schemas import BacktestConfig, BacktestResult

log = get_logger(__name__)


@dataclass
class BacktestOutput:
    result: BacktestResult
    returns: pd.Series  # net daily returns
    gross_returns: pd.Series  # before costs and borrow
    weights: pd.DataFrame  # daily, end of day (post-trade, post-drift)
    turnover: pd.Series  # one-way, indexed by trade (effective) date
    costs: pd.Series  # daily total cost (trading + borrow), fraction of NAV


@dataclass(frozen=True)
class Window:
    start: pd.Timestamp
    end: pd.Timestamp
    used_holdout: bool
    notes: tuple[str, ...]


def resolve_window(config: BacktestConfig) -> Window:
    """Apply the holdout lock to the configured evaluation window."""
    start, end = pd.Timestamp(config.start), pd.Timestamp(config.end)
    notes: list[str] = []
    used = False
    if config.holdout_start is not None:
        hs = pd.Timestamp(config.holdout_start)
        if config.allow_holdout:
            used = end >= hs
        else:
            if start >= hs:
                raise HoldoutLockedError(
                    f"evaluation start {start.date()} is inside the locked holdout "
                    f"(>= {hs.date()}); promotion approval required"
                )
            if end >= hs:
                end = hs - pd.Timedelta(days=1)
                notes.append(f"window truncated to {end.date()}: holdout from {hs.date()} locked")
    return Window(start, end, used, tuple(notes))


def rebalance_dates(dates: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Last trading day of each week / month in ``dates`` (or every date for 'D')."""
    if freq == "D":
        return dates
    per = "W" if freq == "W" else "M"
    s = pd.Series(dates, index=dates)
    return pd.DatetimeIndex(s.groupby(dates.to_period(per)).max().to_numpy())


def construct_weights(alpha: pd.Series, config: BacktestConfig) -> pd.Series:
    """Built-in portfolio construction from a clean (non-NaN) alpha cross-section."""
    a = alpha.dropna()
    n = len(a)
    out = pd.Series(0.0, index=alpha.index)
    if n < 2:
        return out
    g = config.target_gross
    if config.construction == "quantile_ls":
        k = max(1, min(int(np.floor(config.quantile * n)), n // 2))
        order = a.sort_values(kind="mergesort")
        longs = order.index[-k:]
        if config.long_only:
            out[longs] = g / k
        else:
            shorts = order.index[:k]
            out[longs] = g / 2.0 / k
            out[shorts] = -g / 2.0 / k
    elif config.construction == "signal_weighted":
        x = a - a.mean()
        if config.long_only:
            x = x.clip(lower=0.0)
        tot = float(x.abs().sum())
        if tot > 0:
            out[x.index] = x / tot * g
    else:  # pragma: no cover - guarded by caller
        raise BacktestError(f"unsupported built-in construction '{config.construction}'")
    return out


def run_backtest(
    alpha: pd.DataFrame,
    panel: PanelData,
    config: BacktestConfig,
    *,
    strategy: str,
    weight_fn: WeightFn | None = None,
) -> BacktestOutput:
    if config.construction == "optimizer" and weight_fn is None:
        raise BacktestError("construction='optimizer' requires a weight_fn")
    win = resolve_window(config)
    notes = list(win.notes)
    panel = panel.slice(end=win.end)
    dates, symbols = panel.dates, panel.symbols
    in_win = np.flatnonzero((dates >= win.start) & (dates <= win.end))
    if len(in_win) < 3:
        raise BacktestError("evaluation window contains fewer than 3 trading days")
    first_pos, end_pos = int(in_win[0]), int(in_win[-1])

    alpha = alpha.reindex(index=dates, columns=symbols)
    px = panel.field("adj_close")
    price_ok = px.notna().to_numpy()
    rets = px.pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    univ = panel.universe.to_numpy(dtype=bool)
    alpha_np = alpha.to_numpy(dtype=float)

    reb = rebalance_dates(dates[in_win], config.rebalance)
    reb_pos = dates.get_indexer(reb)
    eff_pos = reb_pos + config.execution_lag_days
    keep = eff_pos < end_pos  # a trade on the very last close can earn nothing
    reb_pos, eff_pos = reb_pos[keep], eff_pos[keep]
    if len(eff_pos) == 0:
        raise BacktestError("no rebalance can be executed inside the evaluation window")

    n_sym = len(symbols)
    gross_ret = np.zeros(len(dates))
    borrow_arr = np.zeros(len(dates))
    trade_arr = np.zeros(len(dates))
    w_hist = np.zeros((len(dates), n_sym))
    turnover: dict[pd.Timestamp, float] = {}
    state = {"cur": first_pos}  # last processed day; flat (no weights) up to here
    w = np.zeros(n_sym)

    def advance(w0: np.ndarray, to_pos: int) -> np.ndarray:
        """Drift ``w0`` over days cur+1..to_pos; fill returns/borrow; return end weights."""
        cur = state["cur"]
        if to_pos <= cur:
            return w0
        r_seg = rets[cur + 1 : to_pos + 1]
        v = w0[None, :] * np.cumprod(1.0 + r_seg, axis=0)
        nav = (1.0 - w0.sum()) + v.sum(axis=1)  # cash earns 0
        nav_prev = np.concatenate(([1.0], nav[:-1]))
        gross_ret[cur + 1 : to_pos + 1] = nav / nav_prev - 1.0
        w_seg = v / nav[:, None]  # w_i (1+r_i)/(1+r_p), compounded
        w_start = np.vstack([w0[None, :], w_seg[:-1]])
        borrow_arr[cur + 1 : to_pos + 1] = borrow_cost_rows(w_start, config.borrow_bps_annual)
        w_hist[cur + 1 : to_pos + 1] = w_seg
        state["cur"] = to_pos
        last: np.ndarray = w_seg[-1]
        return last

    for t_, e_ in zip(reb_pos, eff_pos, strict=True):
        t, e = int(t_), int(e_)
        pre = advance(w, e)
        valid = univ[t] & ~np.isnan(alpha_np[t]) & price_ok[t]
        a_cs = pd.Series(alpha_np[t][valid], index=symbols[valid])
        if config.construction == "optimizer":
            assert weight_fn is not None
            prev = pd.Series(pre, index=symbols)
            tw = weight_fn(dates[t], a_cs, prev[prev != 0.0], panel.slice(end=dates[t]))
            target_s = tw.reindex(symbols).fillna(0.0)
            target_s[~valid] = 0.0  # never hold names outside the universe / without a price
        else:
            target_s = construct_weights(a_cs, config).reindex(symbols).fillna(0.0)
        target = target_s.to_numpy(dtype=float).copy()
        target[~price_ok[e]] = 0.0
        delta = target - pre
        trade_arr[e] = trade_cost(delta, config.cost_bps, config.slippage_bps)
        turnover[dates[e]] = one_way_turnover(delta)
        w = target
        w_hist[e] = target
    advance(w, end_pos)

    start_out = int(eff_pos[0])
    idx = dates[start_out : end_pos + 1]
    gross_s = pd.Series(gross_ret[start_out : end_pos + 1], index=idx)
    cost_s = pd.Series((borrow_arr + trade_arr)[start_out : end_pos + 1], index=idx)
    net_s = gross_s - cost_s
    weights_df = pd.DataFrame(w_hist[start_out : end_pos + 1], index=idx, columns=symbols)
    turnover_s = pd.Series(turnover, dtype=float)
    turnover_s.index = pd.DatetimeIndex(turnover_s.index)

    metrics = compute_metrics(net_s, turnover_s, weights_df, cost_s, config.initial_capital)
    result = BacktestResult(
        strategy=strategy,
        config=config,
        metrics=metrics,
        used_holdout=win.used_holdout,
        notes=notes,
    )
    log.info("backtest_done", strategy=strategy, sharpe=metrics.sharpe, n_days=metrics.n_days)
    return BacktestOutput(result, net_s, gross_s, weights_df, turnover_s, cost_s)
