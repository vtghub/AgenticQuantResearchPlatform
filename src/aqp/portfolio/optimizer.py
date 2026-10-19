"""Convex mean-variance optimiser with transaction costs and hard risk limits.

    max  (alpha_scale * alpha)'w - lam * (|S' B'w|^2 + sum_i d_i w_i^2) - kappa * |w - w0|_1

with F = S S' (factor form, O(n*K) instead of the dense n x n covariance),
kappa = tcost_bps / 1e4, lam = risk_aversion * multiplier. All ``RiskLimits`` are hard
constraints (see ``optimize``). Free solvers only: CLARABEL -> OSQP -> SCS.

Modelling notes
* Cardinality (``max_names``) is handled by *pre-selection*: currently held names first
  (ranked by |alpha|), then the highest-|alpha| remaining names, up to ``max_names``.
  The optimiser is free to leave selected names at zero, so the cap always holds.
* Names absent from the risk model, priced below ``min_price`` (or with unknown price when
  prices are given) are forced to zero; liquidating them counts towards turnover.
* Turnover is only constrained when a non-empty previous book exists (initial build is
  not turnover-limited). If the problem is infeasible the turnover constraint is dropped
  once (recorded in ``relaxed``); if still infeasible ``OptimizationError`` is raised.
* OSQP cannot handle the second-order-cone vol cap, so in practice the chain is
  CLARABEL then SCS (OSQP is attempted and skipped on a SolverError).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cvxpy as _cvxpy
import numpy as np
import pandas as pd

from aqp.core.errors import OptimizationError
from aqp.core.logging import get_logger
from aqp.core.schemas import OptimizerConfig, RiskLimits, Severity
from aqp.risk.checks import check_portfolio
from aqp.risk.model import RiskModelSnapshot

log = get_logger(__name__)
cp: Any = _cvxpy  # cvxpy ships incomplete type information

_MARGIN = 1e-5  # constraints are tightened by this relative margin (solver tolerance headroom)
_CLEAN = 1e-5
_SOLVER_CHAIN = ("CLARABEL", "OSQP", "SCS")
_OK_STATUSES = {"optimal", "optimal_inaccurate"}
_INFEASIBLE = {"infeasible", "infeasible_inaccurate"}


@dataclass
class OptimizationResult:
    weights: pd.Series
    status: str
    expected_alpha: float
    ex_ante_vol: float
    solver: str
    relaxed: list[str] = field(default_factory=list)


class _Infeasible(Exception):
    pass


def _select_candidates(
    eligible: pd.Index, alpha: pd.Series, w0: pd.Series, max_names: int
) -> pd.Index:
    """Pre-select at most ``max_names`` names: held first, then top |alpha|."""
    if len(eligible) <= max_names:
        return eligible
    score = alpha.reindex(eligible).abs()
    held = eligible[(w0.reindex(eligible).abs() > 1e-9).to_numpy()]
    held_sorted = score[held].sort_values(ascending=False).index[:max_names]
    rest = eligible.difference(held_sorted)
    fill = score[rest].sort_values(ascending=False).index[: max_names - len(held_sorted)]
    return eligible[eligible.isin(held_sorted.union(fill))]


def _solve(
    *,
    a: np.ndarray,
    b: np.ndarray,
    s_mat: np.ndarray,
    d: np.ndarray,
    beta: np.ndarray,
    w0: np.ndarray,
    sector_mat: np.ndarray,
    adv_bound: np.ndarray | None,
    limits: RiskLimits,
    lam: float,
    kappa: float,
    turnover_cap: float | None,
    solver_order: list[str],
) -> tuple[np.ndarray, str, str]:
    n = len(a)
    m = 1.0 - _MARGIN
    w = cp.Variable(n)
    y = s_mat.T @ (b.T @ w)  # factor risk vector, |y|^2 = w'B F B'w
    spec = cp.multiply(np.sqrt(d), w)
    var = cp.sum_squares(y) + cp.sum_squares(spec)
    obj = a @ w - lam * var - kappa * cp.norm1(w - w0)
    cons: list[Any] = [
        cp.norm1(w) <= limits.max_gross * m,
        cp.abs(cp.sum(w)) <= limits.max_net_abs * m,
        cp.abs(w) <= limits.max_position * m,
        cp.abs(beta @ w) <= limits.max_beta_abs * m,
        cp.norm(cp.hstack([y, spec]), 2) <= limits.max_ann_vol * m,
    ]
    if sector_mat.shape[0]:
        cons.append(cp.abs(sector_mat @ w) <= limits.max_sector_net_abs * m)
    if limits.long_only:
        cons.append(w >= 0)
    if turnover_cap is not None:
        cons.append(cp.norm1(w - w0) <= turnover_cap * m)
    if adv_bound is not None:
        cons.append(cp.abs(w - w0) <= adv_bound * m)
    prob = cp.Problem(cp.Maximize(obj), cons)

    last_err = "no solver ran"
    for name in solver_order:
        kwargs: dict[str, object] = {}
        if name == "SCS":
            kwargs = {"eps": 1e-7, "max_iters": 50000}
        try:
            prob.solve(solver=name, **kwargs)
        except (cp.error.SolverError, cp.error.DCPError, ValueError) as exc:
            last_err = f"{name}: {exc}"
            log.debug("solver_failed", solver=name, error=str(exc))
            continue
        status = str(prob.status)
        if status in _OK_STATUSES and w.value is not None:
            return np.asarray(w.value, dtype=float), status, name
        if status in _INFEASIBLE:
            raise _Infeasible(status)
        last_err = f"{name}: status {status}"
    raise OptimizationError(f"all solvers failed ({last_err})")


def optimize(
    alpha: pd.Series,
    risk: RiskModelSnapshot,
    limits: RiskLimits,
    config: OptimizerConfig,
    *,
    prev_weights: pd.Series | None = None,
    sectors: pd.Series,
    adv_dollar: pd.Series | None = None,
    nav: float | None = None,
    prices: pd.Series | None = None,
    risk_aversion_multiplier: float = 1.0,
) -> OptimizationResult:
    """Solve for target weights under hard ``limits``; see module docstring."""
    prev = (
        prev_weights.astype(float).fillna(0.0)
        if prev_weights is not None
        else pd.Series(dtype=float)
    )
    alpha_c = alpha.astype(float).fillna(0.0)
    syms = pd.Index(risk.symbols)

    eligible_mask = pd.Series(True, index=syms)
    if prices is not None:
        eligible_mask &= (prices.reindex(syms) >= limits.min_price).fillna(False)
    cand = _select_candidates(
        syms[eligible_mask.to_numpy()], alpha_c.reindex(syms).fillna(0.0), prev, limits.max_names
    )
    n = len(cand)
    out_index = syms.union(prev.index).union(alpha_c.index)
    if n == 0:
        zeros = pd.Series(0.0, index=out_index)
        return OptimizationResult(zeros, "optimal", 0.0, 0.0, "none", [])

    a = config.alpha_scale * alpha_c.reindex(cand).fillna(0.0).to_numpy()
    b = risk.B.loc[cand].to_numpy(float)
    d = risk.specific_var.loc[cand].to_numpy(float)
    beta = risk.betas.loc[cand].to_numpy(float)
    w0 = prev.reindex(cand).fillna(0.0).to_numpy()
    dropped = float(prev.drop(index=prev.index.intersection(cand)).abs().sum())
    has_book = float(prev.abs().sum()) > 1e-12
    sec = sectors.reindex(cand).fillna("Unknown")
    sector_mat = pd.get_dummies(sec).astype(float).T.to_numpy()
    adv_bound = None
    if adv_dollar is not None and nav is not None and nav > 0:
        adv = adv_dollar.reindex(cand).fillna(0.0).clip(lower=0.0).to_numpy()
        adv_bound = limits.max_adv_participation * adv / nav

    lam = config.risk_aversion * risk_aversion_multiplier
    kappa = config.tcost_bps / 1e4
    order = list(dict.fromkeys([config.solver, *_SOLVER_CHAIN]))
    common = dict(
        a=a, b=b, s_mat=risk.factor_sqrt(), d=d, beta=beta, w0=w0, sector_mat=sector_mat,
        adv_bound=adv_bound, limits=limits, lam=lam, kappa=kappa, solver_order=order,
    )
    relaxed: list[str] = []
    turnover_cap = limits.max_turnover - dropped if has_book else None
    try:
        sol, status, solver = _solve(turnover_cap=turnover_cap, **common)  # type: ignore[arg-type]
    except _Infeasible as exc:
        if turnover_cap is None:
            raise OptimizationError(f"optimisation infeasible ({exc})") from exc
        log.warning("optimizer_relaxing_turnover", reason=str(exc))
        relaxed.append("max_turnover")
        try:
            sol, status, solver = _solve(turnover_cap=None, **common)  # type: ignore[arg-type]
        except _Infeasible as exc2:
            raise OptimizationError(
                f"optimisation infeasible even with turnover relaxed ({exc2})"
            ) from exc2

    w = pd.Series(0.0, index=out_index)
    w[cand] = sol

    def ok(x: pd.Series) -> bool:
        res = check_portfolio(
            x, limits, risk=risk, sectors=sectors, prev_weights=prev, adv_dollar=adv_dollar,
            nav=nav, prices=prices,
        )
        return not any(
            br.severity == Severity.HARD and br.limit not in relaxed for br in res.breaches
        )

    def clean(x: pd.Series) -> pd.Series:
        c = x.where(x.abs() >= _CLEAN, 0.0)
        return c if ok(c) else x

    w = clean(w)
    if config.vol_target and ok(w):
        vol = risk.portfolio_vol(w)
        if vol > 1e-9:
            s_t = limits.target_ann_vol / vol
            if abs(s_t - 1.0) > 1e-3:
                if ok(w * s_t):
                    w = w * s_t
                else:  # largest feasible move from s=1 towards the target scale
                    lo, hi = 1.0, s_t
                    for _ in range(25):
                        mid = 0.5 * (lo + hi)
                        lo, hi = (mid, hi) if ok(w * mid) else (lo, mid)
                    w = w * lo
                w = clean(w)

    expected = float((config.alpha_scale * alpha_c.reindex(w.index).fillna(0.0) * w).sum())
    return OptimizationResult(
        weights=w, status=status, expected_alpha=expected, ex_ante_vol=risk.portfolio_vol(w),
        solver=solver, relaxed=relaxed,
    )
