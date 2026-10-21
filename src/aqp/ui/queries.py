"""Read-only data access for the dashboard.

Everything here only SELECTs from the platform database, reads report JSON files and reads
the Parquet price store; it never writes and never builds the platform (so opening the
dashboard cannot create tables, call a broker, or place an order). Functions return plain
DataFrames/dicts so they can be unit-tested without Streamlit. A table that does not exist
yet (fresh install) yields an empty frame instead of an error.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, inspect, text

from aqp.core.config import Settings

_STAMP = re.compile(r"_(\d{8}T\d{6})")


# --------------------------------------------------------------------------- helpers
def _has(engine: Engine, table: str) -> bool:
    return inspect(engine).has_table(table)


def _sql(engine: Engine, query: str, **params: Any) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params)


def _json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str | bytes) and value:
        out = json.loads(value)
        return out if isinstance(out, dict) else {}
    return {}


def _ts(series: pd.Series) -> pd.Series:
    """Stored UTC timestamps -> naive local time, the same clock as report file names."""
    local = datetime.now().astimezone().tzinfo
    return pd.to_datetime(series, errors="coerce", utc=True).dt.tz_convert(local).dt.tz_localize(
        None)


def readonly_engine(settings: Settings) -> Engine:
    """Engine that cannot write: SQLite is opened ``mode=ro``; other databases are used as-is
    (the dashboard only ever issues SELECTs)."""
    from sqlalchemy import create_engine

    path = db_path(settings)
    if path is None:
        return create_engine(settings.db_url, pool_pre_ping=True)
    return create_engine(f"sqlite:///file:{path.as_posix()}?mode=ro&uri=true")


# ---------------------------------------------------------------------------- reports
def load_reports(settings: Settings, kind: str = "research") -> list[dict[str, Any]]:
    """Report JSON files written by the CLI (`research_*`, `rebalance_*`), newest first."""
    folder = settings.data_dir / "reports"
    out: list[dict[str, Any]] = []
    for path in sorted(folder.glob(f"{kind}_*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        m = _STAMP.search(path.stem)
        when = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S") if m else datetime.fromtimestamp(
            path.stat().st_mtime)
        out.append({**data, "_file": path.name, "_when": when})
    return out


def research_cycles(reports: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per research cycle: what was explored and what came out."""
    rows = []
    for r in reports:
        bt = r.get("backtest") or {}
        m = bt.get("metrics") or {}
        new = [f for f in r.get("factors", []) if f.get("author") != "library"]
        rows.append({
            "when": r["_when"], "in_sample_end": r.get("in_sample_end"),
            "themes": " | ".join(r.get("themes", [])),
            "agent_proposals": len(new),
            "proposals_passed": sum(1 for f in new if f.get("status") == "candidate"),
            "candidates": ", ".join(r.get("candidates", [])),
            "strategy_saved": bool(r.get("strategy_saved")),
            "overfit_risk": r.get("overfit_risk"),
            "sharpe": m.get("sharpe"), "deflated_sharpe": bt.get("deflated_sharpe"),
            "n_trials": bt.get("n_trials"), "file": r["_file"],
        })
    return pd.DataFrame(rows)


def report_factors(report: dict[str, Any]) -> pd.DataFrame:
    rows = [{
        "name": f.get("name"), "author": f.get("author"), "status": f.get("status"),
        "t_stat": f.get("ic_tstat"), "max_corr": f.get("max_corr"), "critic": f.get("critic"),
        "expression": f.get("expression"), "why": "; ".join(f.get("reasons") or []),
    } for f in report.get("factors", [])]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- factors
def factors(engine: Engine) -> pd.DataFrame:
    """Latest version of every factor joined to its most recent evaluation."""
    if not _has(engine, "factors"):
        return pd.DataFrame()
    f = _sql(engine, "SELECT name, version, family, status, status_reason, author, expression, "
                     "created_at, updated_at FROM factors")
    if f.empty:
        return f
    f = f.sort_values("version").groupby("name", as_index=False).tail(1)
    if _has(engine, "factor_evaluations"):
        ev = _sql(engine, "SELECT factor_name, eval_json, created_at AS evaluated_at "
                          "FROM factor_evaluations ORDER BY created_at")
        if not ev.empty:
            last = ev.groupby("factor_name", as_index=False).tail(1)
            parsed = last["eval_json"].map(_json)
            last = last.assign(
                ic_mean=parsed.map(lambda d: d.get("ic_mean")),
                t_stat=parsed.map(lambda d: d.get("ic_tstat_nw")),
                icir=parsed.map(lambda d: d.get("icir")),
                ls_sharpe=parsed.map(lambda d: d.get("long_short_sharpe")),
                turnover=parsed.map(lambda d: d.get("turnover")),
                coverage=parsed.map(lambda d: d.get("avg_coverage")),
                passed=parsed.map(lambda d: d.get("passed")),
            ).drop(columns="eval_json")
            f = f.merge(last, left_on="name", right_on="factor_name", how="left").drop(
                columns="factor_name")
    return f.sort_values(["status", "name"]).reset_index(drop=True)


def factor_history(engine: Engine, name: str) -> pd.DataFrame:
    if not _has(engine, "factor_evaluations"):
        return pd.DataFrame()
    ev = _sql(engine, "SELECT version, created_at, eval_json FROM factor_evaluations "
                      "WHERE factor_name = :n ORDER BY created_at", n=name)
    if ev.empty:
        return ev
    parsed = ev["eval_json"].map(_json)
    return pd.DataFrame({
        "evaluated_at": _ts(ev["created_at"]), "version": ev["version"],
        "end": parsed.map(lambda d: d.get("end")),
        "t_stat": parsed.map(lambda d: d.get("ic_tstat_nw")),
        "ic_mean": parsed.map(lambda d: d.get("ic_mean")),
        "passed": parsed.map(lambda d: d.get("passed")),
    })


# --------------------------------------------------------------------------- backtests
def trials(engine: Engine) -> pd.DataFrame:
    """Every multiple-testing trial (factor screens and full backtests)."""
    if not _has(engine, "backtest_trials"):
        return pd.DataFrame()
    t = _sql(engine, "SELECT id, family, strategy, config_hash, sharpe, n_obs, created_at "
                     "FROM backtest_trials ORDER BY created_at")
    if t.empty:
        return t
    t["kind"] = t["config_hash"].map(lambda h: "screen" if str(h).startswith("screen") else
                                     "backtest")
    t["created_at"] = _ts(t["created_at"])
    return t.drop(columns="config_hash")


def backtests(engine: Engine) -> pd.DataFrame:
    """Full backtest results (not screens), newest first, with headline metrics."""
    if not _has(engine, "backtest_trials"):
        return pd.DataFrame()
    t = _sql(engine, "SELECT id, strategy, created_at, result_json FROM backtest_trials "
                     "WHERE config_hash NOT LIKE 'screen%' ORDER BY created_at DESC")
    rows = []
    for r in t.itertuples():
        d = _json(r.result_json)
        m, cfg = d.get("metrics", {}), d.get("config", {})
        rows.append({
            "run_id": r.id, "strategy": r.strategy, "created_at": _ts(pd.Series([r.created_at]))[0],
            "start": cfg.get("start"), "end": cfg.get("end"), "rebalance": cfg.get("rebalance"),
            "sharpe": m.get("sharpe"), "cagr": m.get("cagr"), "ann_vol": m.get("ann_vol"),
            "max_drawdown": m.get("max_drawdown"), "turnover": m.get("avg_turnover"),
            "gross": m.get("avg_gross"), "deflated_sharpe": d.get("deflated_sharpe"),
            "prob_sharpe": d.get("probabilistic_sharpe"), "n_trials": d.get("n_trials"),
            "fold_sharpe_std": d.get("fold_sharpe_std"), "used_holdout": d.get("used_holdout"),
        })
    return pd.DataFrame(rows)


def backtest_detail(engine: Engine, run_id: str) -> dict[str, Any]:
    if not _has(engine, "backtest_trials"):
        return {}
    t = _sql(engine, "SELECT result_json FROM backtest_trials WHERE id = :i", i=run_id)
    return _json(t["result_json"].iloc[0]) if not t.empty else {}


# ---------------------------------------------------------------------------- strategies
def strategies(engine: Engine) -> pd.DataFrame:
    if not _has(engine, "strategies"):
        return pd.DataFrame()
    s = _sql(engine, "SELECT name, status, approved_by, updated_at, signal_spec, backtest "
                     "FROM strategies ORDER BY updated_at DESC")
    if s.empty:
        return s
    spec = s["signal_spec"].map(_json)
    bt = s["backtest"].map(_json)
    return pd.DataFrame({
        "name": s["name"], "status": s["status"], "approved_by": s["approved_by"],
        "updated_at": _ts(s["updated_at"]),
        "factors": spec.map(lambda d: ", ".join(d.get("factors", []))),
        "weighting": spec.map(lambda d: d.get("weighting")),
        "sharpe": bt.map(lambda d: (d.get("metrics") or {}).get("sharpe")),
        "deflated_sharpe": bt.map(lambda d: d.get("deflated_sharpe")),
    })


# -------------------------------------------------------------------------------- orders
def batches(engine: Engine) -> pd.DataFrame:
    if not _has(engine, "order_batches"):
        return pd.DataFrame()
    b = _sql(engine, "SELECT id, strategy, as_of, status, created_at, updated_at, payload_json "
                     "FROM order_batches ORDER BY created_at DESC")
    if b.empty:
        return b
    p = b["payload_json"].map(_json)
    orders = p.map(lambda d: d.get("orders", []))
    return pd.DataFrame({
        "batch_id": b["id"], "strategy": b["strategy"], "as_of": b["as_of"],
        "status": b["status"], "created_at": _ts(b["created_at"]),
        "orders": orders.map(len),
        "gross_notional": orders.map(
            lambda os: sum(o.get("quantity", 0) * o.get("reference_price", 0.0) for o in os)),
        "escalations": p.map(lambda d: len(d.get("escalation_reasons", []))),
        "approved_by": p.map(lambda d: ", ".join(
            a.get("approver", "") for a in d.get("approvals", []) if a.get("approved"))),
    })


def batch_detail(engine: Engine, batch_id: str) -> dict[str, Any]:
    if not _has(engine, "order_batches"):
        return {}
    b = _sql(engine, "SELECT payload_json FROM order_batches WHERE id = :i", i=batch_id)
    return _json(b["payload_json"].iloc[0]) if not b.empty else {}


def batch_orders(detail: dict[str, Any]) -> pd.DataFrame:
    rows = [{
        "symbol": o.get("symbol"), "side": o.get("side"), "quantity": o.get("quantity"),
        "reference_price": o.get("reference_price"), "notional": o.get("quantity", 0) *
        o.get("reference_price", 0.0), "status": o.get("status"),
        "filled": o.get("filled_quantity"), "avg_fill_price": o.get("avg_fill_price"),
    } for o in detail.get("orders", [])]
    return pd.DataFrame(rows)


def fills(engine: Engine) -> pd.DataFrame:
    if not _has(engine, "fills"):
        return pd.DataFrame()
    f = _sql(engine, "SELECT symbol, qty, price, at, order_id, payload_json FROM fills "
                     "ORDER BY at DESC")
    if f.empty:
        return f
    p = f["payload_json"].map(_json)
    f = f.assign(side=p.map(lambda d: d.get("side")), fees=p.map(lambda d: d.get("fees")),
                 at=_ts(f["at"])).drop(columns="payload_json")
    return f


# ------------------------------------------------------------------------------ portfolio
def account_history(engine: Engine) -> pd.DataFrame:
    if not _has(engine, "account_snapshots"):
        return pd.DataFrame()
    h = _sql(engine, "SELECT day, broker, cash, equity, gross, net, n_positions "
                     "FROM account_snapshots ORDER BY day")
    if not h.empty:
        h["day"] = pd.to_datetime(h["day"])
    return h


def positions(engine: Engine, settings: Settings) -> pd.DataFrame:
    """Paper-account positions marked at the latest stored close."""
    if not _has(engine, "paper_positions"):
        return pd.DataFrame()
    p = _sql(engine, "SELECT symbol, quantity, avg_cost FROM paper_positions ORDER BY symbol")
    if p.empty:
        return p
    last: dict[str, float] = {}
    try:
        from aqp.data import ParquetStore

        today = date.today()
        px = ParquetStore(settings.store_root).read_prices(
            p["symbol"].tolist(), today - timedelta(days=14), today)
        if not px.empty:
            px = px[px["close"].notna()].sort_values("date").groupby("symbol").tail(1)
            last = dict(zip(px["symbol"], px["close"], strict=True))
    except Exception:  # price store unavailable: show positions at cost
        last = {}
    p["last_close"] = p["symbol"].map(last).fillna(p["avg_cost"])
    p["market_value"] = p["quantity"] * p["last_close"]
    p["unrealized_pnl"] = p["quantity"] * (p["last_close"] - p["avg_cost"])
    p["side"] = p["quantity"].map(lambda q: "long" if q > 0 else "short")
    return p.sort_values("market_value", key=abs, ascending=False).reset_index(drop=True)


def paper_cash(engine: Engine) -> float | None:
    if not _has(engine, "paper_account"):
        return None
    c = _sql(engine, "SELECT cash FROM paper_account WHERE id = 1")
    return float(c["cash"].iloc[0]) if not c.empty else None


# --------------------------------------------------------------------- agents / decisions
def agent_runs(engine: Engine, limit: int = 500) -> pd.DataFrame:
    if not _has(engine, "agent_runs"):
        return pd.DataFrame()
    a = _sql(engine, "SELECT id, agent, model, prompt_version, status, steps, input_tokens, "
                     "output_tokens, latency_ms, started_at, payload FROM agent_runs "
                     "ORDER BY started_at DESC LIMIT :n", n=limit)
    if a.empty:
        return a
    p = a["payload"].map(_json)
    a["started_at"] = _ts(a["started_at"])
    a["seconds"] = (a["latency_ms"] / 1000).round(1)
    a["tools"] = p.map(lambda d: ", ".join(d.get("tool_calls") or []))
    a["error"] = p.map(lambda d: d.get("error") or "")
    a["output"] = p.map(lambda d: json.dumps(d.get("output"), indent=1) if d.get("output") else "")
    return a.drop(columns=["payload", "latency_ms"])


def decisions(engine: Engine, limit: int = 1000) -> pd.DataFrame:
    if not _has(engine, "decisions"):
        return pd.DataFrame()
    d = _sql(engine, "SELECT decision_type, provider, kind, action, probability, created_at, "
                     "payload_json FROM decisions ORDER BY created_at DESC LIMIT :n", n=limit)
    if d.empty:
        return d
    res = d["payload_json"].map(lambda v: _json(v).get("result", {}))
    d["created_at"] = _ts(d["created_at"])
    d["score"] = res.map(lambda r: r.get("score"))
    d["choice"] = res.map(lambda r: max(r["choice_probs"], key=r["choice_probs"].get)
                          if r.get("choice_probs") else None)
    d["rationale"] = res.map(lambda r: r.get("rationale") or "")
    return d.drop(columns="payload_json")


# ------------------------------------------------------------------------------------ data
def ingest_history(engine: Engine) -> pd.DataFrame:
    if not _has(engine, "data_partitions"):
        return pd.DataFrame()
    d = _sql(engine, "SELECT dataset, partition_key, rows, source, ingested_at "
                     "FROM data_partitions ORDER BY ingested_at DESC")
    if not d.empty:
        d["ingested_at"] = _ts(d["ingested_at"])
    return d


def price_coverage(settings: Settings) -> dict[str, Any]:
    """Symbols, date range and rows per year of the price store (cheap column scan)."""
    try:
        import pyarrow.dataset as ds

        from aqp.data.store import resolve_store_url

        fs, base = resolve_store_url(settings.store_root)
        dset = ds.dataset(f"{base}/prices", filesystem=fs, format="parquet")
        t = dset.to_table(columns=["date", "symbol"]).to_pandas()
    except Exception:
        return {}
    t["date"] = pd.to_datetime(t["date"])
    per_year = t.groupby(t["date"].dt.year).size().rename("rows").reset_index()
    per_year.columns = ["year", "rows"]
    return {"symbols": int(t["symbol"].nunique()), "first": t["date"].min().date(),
            "last": t["date"].max().date(), "rows": len(t), "per_year": per_year}


# --------------------------------------------------------------------------------- overview
def overview(engine: Engine, settings: Settings) -> dict[str, Any]:
    strat = strategies(engine)
    bat = batches(engine)
    hist = account_history(engine)
    runs = agent_runs(engine, 1)
    reports = load_reports(settings, "research")
    ing = ingest_history(engine)
    return {
        "active_strategies": int((strat["status"] == "active").sum()) if not strat.empty else 0,
        "draft_strategies": int((strat["status"] == "draft").sum()) if not strat.empty else 0,
        "awaiting_approval": int((bat["status"] == "pending_approval").sum())
        if not bat.empty else 0,
        "in_flight": int(bat["status"].isin(["approved", "submitted"]).sum())
        if not bat.empty else 0,
        "equity": float(hist["equity"].iloc[-1]) if not hist.empty else None,
        "equity_day": hist["day"].iloc[-1].date() if not hist.empty else None,
        "last_research": reports[0]["_when"] if reports else None,
        "last_ingest": ing["ingested_at"].max() if not ing.empty else None,
        "last_agent_run": runs["started_at"].iloc[0] if not runs.empty else None,
        "n_factors": len(factors(engine)),
        "n_trials": len(trials(engine)),
    }


def db_path(settings: Settings) -> Path | None:
    url = settings.db_url
    return Path(url.removeprefix("sqlite:///")) if url.startswith("sqlite:///") else None
