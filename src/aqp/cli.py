"""``aqp`` command line: ingest, research, strategy lifecycle, rebalance, order approval.

Safety: ``rebalance`` only creates a PENDING_APPROVAL batch; approval needs a
``human:<id>`` approver (re-checked by the OMS); agents have no CLI path to orders.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from aqp.core.config import get_settings
from aqp.core.errors import AQPError
from aqp.core.logging import configure_logging
from aqp.core.schemas import BatchStatus, OrderBatch

app = typer.Typer(name="aqp", help="Agentic Quant Research Platform", no_args_is_help=True,
                  add_completion=False)
db_app = typer.Typer(help="Database commands", no_args_is_help=True)
strategy_app = typer.Typer(help="Strategy lifecycle", no_args_is_help=True)
orders_app = typer.Typer(help="Order batches (human approval workflow)", no_args_is_help=True)
decisions_app = typer.Typer(help="Typed decision reports", no_args_is_help=True)
agents_app = typer.Typer(help="Agent audit trail", no_args_is_help=True)
app.add_typer(db_app, name="db")
app.add_typer(strategy_app, name="strategy")
app.add_typer(orders_app, name="orders")
app.add_typer(decisions_app, name="decisions")
app.add_typer(agents_app, name="agents")

@app.callback()
def _main() -> None:
    s = get_settings()
    configure_logging(s.log_level, s.log_json)


def _fail(msg: str, code: int = 1) -> NoReturn:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(code)


def _guard[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Turn domain errors into a clean message + non-zero exit code."""

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except AQPError as exc:
            _fail(f"{type(exc).__name__}: {exc}")

    return wrapper


def _parse_date(value: str | None, name: str) -> date | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        _fail(f"--{name} must be YYYY-MM-DD, got {value!r}", 2)


def _require_human(approver: str) -> None:
    if not approver.startswith("human:") or not approver.removeprefix("human:").strip():
        _fail(f"approver must be 'human:<id>', got {approver!r}", 2)


def _platform() -> Any:
    from aqp.orchestration.platform import build_platform

    return build_platform()


def _emit(obj: Any) -> None:
    typer.echo(json.dumps(obj, indent=2, default=str))


def _write_report(kind: str, payload: dict[str, Any]) -> Path:
    out = get_settings().data_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{kind}_{datetime.now().strftime('%Y%m%dT%H%M%S%f')}.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------- db
@db_app.command("init")
@_guard
def db_init() -> None:
    """Create all tables (idempotent)."""
    from aqp.core.db import get_engine, init_db

    engine = get_engine()
    init_db(engine)
    typer.echo(f"database ready: {engine.url.render_as_string(hide_password=True)}")


# ------------------------------------------------------------------------ ingest
@app.command()
@_guard
def ingest(  # noqa: PLR0917
    start: str = typer.Option(..., help="YYYY-MM-DD"),
    end: str | None = typer.Option(None, help="YYYY-MM-DD (default today)"),
    symbols: str | None = typer.Option(None, help="Comma-separated; default = universe"),
    skip_fundamentals: bool = typer.Option(False, "--skip-fundamentals"),
    skip_macro: bool = typer.Option(False, "--skip-macro"),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Ingest universe -> prices -> fundamentals -> macro (safe to re-run)."""
    from aqp.data import default_ingest_service

    d0 = _parse_date(start, "start")
    d1 = _parse_date(end, "end") or date.today()
    assert d0 is not None
    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else None
    svc = default_ingest_service()
    result: dict[str, Any] = {}
    result["membership_rows"] = svc.ingest_universe(d0, d1)
    quality = svc.ingest_prices(d0, d1, syms)
    result["price_rows"] = quality.n_rows
    result["quality"] = {"passed": quality.passed, "summary": quality.summary,
                         "n_issues": len(quality.issues)}
    if not skip_fundamentals:
        result["fundamental_rows"] = svc.ingest_fundamentals(syms)
    if not skip_macro:
        result["macro_rows"] = svc.ingest_macro(d0, d1)
    if as_json:
        _emit(result)
        return
    typer.echo(f"universe rows: {result['membership_rows']}")
    typer.echo(f"prices: {result['price_rows']} rows, quality "
               f"{'PASSED' if quality.passed else 'FAILED'} {quality.summary}")
    if "fundamental_rows" in result:
        typer.echo(f"fundamentals: {result['fundamental_rows']} rows")
    if "macro_rows" in result:
        typer.echo(f"macro: {result['macro_rows']} rows")


# ---------------------------------------------------------------------- research
@app.command()
@_guard
def research(
    cycles: int = typer.Option(1, min=1),
    lookback_days: int = typer.Option(1500, min=60),
    n_proposals: int = typer.Option(3, min=1),
    max_themes: int = typer.Option(2, min=1),
    strategy_name: str = typer.Option("research_blend"),
) -> None:
    """Run agentic factor-research cycle(s) on stored data; saves a DRAFT strategy."""
    from aqp.orchestration.research import ResearchCycle

    platform = _platform()
    for i in range(cycles):
        end = date.today()
        panel = platform.load_panel(end - timedelta(days=lookback_days), end)
        rep = ResearchCycle(platform).run(panel, n_proposals=n_proposals,
                                          max_themes=max_themes, strategy_name=strategy_name)
        path = _write_report("research", rep.to_dict())
        typer.echo(f"cycle {i + 1}/{cycles}: themes={len(rep.themes)} "
                   f"factors={len(rep.factors)} candidates={len(rep.candidates)} "
                   f"strategy_saved={rep.strategy_saved} overfit_risk={rep.overfit_risk}")
        for note in rep.notes:
            typer.echo(f"  note: {note}")
        typer.echo(f"  report: {path}")


# ---------------------------------------------------------------------- strategy
@strategy_app.command("list")
@_guard
def strategy_list(as_json: bool = typer.Option(False, "--json")) -> None:
    """List strategies."""
    rows = _platform().strategies.list()
    if as_json:
        _emit(rows)
        return
    if not rows:
        typer.echo("no strategies")
    for r in rows:
        typer.echo(f"{r['name']:<28} {r['status']:<8} approved_by={r['approved_by']} "
                   f"updated={r['updated_at']}")


@strategy_app.command("show")
@_guard
def strategy_show(name: str) -> None:
    """Show a strategy's signal spec and backtest."""
    spec, status, backtest = _platform().strategies.get(name)
    _emit({"name": name, "status": status.value, "signal_spec": spec.model_dump(mode="json"),
           "backtest": backtest})


@strategy_app.command("activate")
@_guard
def strategy_activate(name: str, approver: str = typer.Option(..., help="human:<id>")) -> None:
    """Activate a DRAFT strategy (human only)."""
    _require_human(approver)
    _platform().strategies.activate(name, approver)
    typer.echo(f"strategy {name} ACTIVE (approved by {approver})")


@strategy_app.command("retire")
@_guard
def strategy_retire(name: str) -> None:
    """Retire a strategy."""
    _platform().strategies.retire(name)
    typer.echo(f"strategy {name} retired")


# --------------------------------------------------------------------- rebalance
@app.command()
@_guard
def rebalance(
    strategy: str = typer.Option(..., help="ACTIVE strategy name"),
    as_of: str | None = typer.Option(None, help="YYYY-MM-DD (default latest)"),
) -> None:
    """Create an order batch for an ACTIVE strategy. Never submits."""
    from aqp.core.logging import get_logger
    from aqp.orchestration.rebalance import RebalancePipeline

    log = get_logger("aqp.cli")
    d = _parse_date(as_of, "as-of")
    platform = _platform()
    macro = None
    try:
        from aqp.data import default_ingest_service

        end = d or date.today()
        macro = default_ingest_service().load_macro(end - timedelta(days=900), end)
    except Exception as exc:  # macro is optional; regime falls back to a vol proxy
        log.warning("rebalance.macro_unavailable", error=str(exc))
    rep = RebalancePipeline(platform).run(strategy, as_of=d, macro=macro)
    path = _write_report("rebalance", rep.to_dict())
    b = rep.batch
    assert b is not None
    typer.echo(f"batch {b.id}: {b.status.value}, {len(b.orders)} orders, "
               f"gross notional {b.gross_notional:,.0f}")
    for reason in b.escalation_reasons:
        typer.echo(f"  escalation: {reason}")
    typer.echo(f"  report: {path}")
    if b.status == BatchStatus.PENDING_APPROVAL:
        typer.echo(f"  next: aqp orders approve {b.id} --approver human:<id>")


# ------------------------------------------------------------------------ orders
def _batch_line(b: OrderBatch) -> str:
    return (f"{b.id}  {b.status.value:<17} {b.strategy:<20} as_of={b.as_of} "
            f"orders={len(b.orders)} esc={len(b.escalation_reasons)}")


@orders_app.command("list")
@_guard
def orders_list(status: Annotated[BatchStatus | None, typer.Option("--status")] = None,
                as_json: bool = typer.Option(False, "--json")) -> None:
    """List order batches."""
    batches = _platform().oms.store.list_batches(status)
    if as_json:
        _emit([b.model_dump(mode="json") for b in batches])
        return
    if not batches:
        typer.echo("no batches")
    for b in batches:
        typer.echo(_batch_line(b))


@orders_app.command("show")
@_guard
def orders_show(batch_id: str) -> None:
    """Show a batch with orders, breaches and approvals."""
    b = _platform().oms.store.get_batch(batch_id)
    if b is None:
        _fail(f"unknown batch {batch_id}")
    _emit(b.model_dump(mode="json"))


@orders_app.command("approve")
@_guard
def orders_approve(batch_id: str, approver: str = typer.Option(..., help="human:<id>"),
                   comment: str = typer.Option("")) -> None:
    """Approve a PENDING batch (human only)."""
    _require_human(approver)
    b = _platform().oms.approve(batch_id, approver, comment)
    typer.echo(f"{b.id} -> {b.status.value} by {approver}")


@orders_app.command("reject")
@_guard
def orders_reject(batch_id: str, approver: str = typer.Option(..., help="human:<id>"),
                  comment: str = typer.Option("")) -> None:
    """Reject a batch (human only)."""
    _require_human(approver)
    b = _platform().oms.reject(batch_id, approver, comment)
    typer.echo(f"{b.id} -> {b.status.value} by {approver}")


@orders_app.command("submit")
@_guard
def orders_submit(batch_id: str) -> None:
    """Submit an APPROVED batch to the broker."""
    b = _platform().oms.submit(batch_id)
    typer.echo(f"{b.id} -> {b.status.value}")
    if b.status == BatchStatus.FAILED:
        _fail("submission failed: " + "; ".join(b.escalation_reasons[-1:]))


@orders_app.command("reconcile")
@_guard
def orders_reconcile() -> None:
    """Apply new broker fills and complete finished batches."""
    fills = _platform().oms.reconcile()
    typer.echo(f"{len(fills)} fills applied")


# ------------------------------------------------------------- decisions / agents
@decisions_app.command("report")
@_guard
def decisions_report(decision_type: str, provider: str | None = typer.Option(None)) -> None:
    """Calibration report for a decision type."""
    rep = _platform().decisions.calibration_report(decision_type, provider)
    _emit(rep.model_dump(mode="json"))


@agents_app.command("runs")
@_guard
def agents_runs(agent: str | None = typer.Option(None), limit: int = typer.Option(20, min=1),
                as_json: bool = typer.Option(False, "--json")) -> None:
    """Recent agent runs (audit trail)."""
    runs = _platform().agent_runs.recent(agent, limit)
    if as_json:
        _emit([r.model_dump(mode="json") for r in runs])
        return
    if not runs:
        typer.echo("no agent runs")
    for r in runs:
        typer.echo(f"{r.id} {r.agent:<12} {r.status.value:<10} model={r.model} "
                   f"steps={r.steps} cost=${r.cost_usd:.4f} {r.latency_ms:.0f}ms")


# ---------------------------------------------------------------------- api/demo
@app.command()
def api(host: str = typer.Option("0.0.0.0"), port: int = typer.Option(8000)) -> None:  # noqa: S104
    """Serve the HTTP API (put authentication in front of it)."""
    import uvicorn

    uvicorn.run("aqp.api.app:app", host=host, port=port)


@app.command()
@_guard
def demo(
    workdir: Annotated[Path | None, typer.Option(help="Scratch dir")] = None,
    with_llm: bool = typer.Option(False, "--with-llm/--no-llm"),
    approver: str = typer.Option("human:demo"),
) -> None:
    """Offline end-to-end demo on synthetic data."""
    from aqp.orchestration.demo import run_demo

    _require_human(approver)
    wd = workdir or get_settings().data_dir / "demo"
    res = run_demo(wd, approver=approver, router=True if with_llm else None)
    for step in res.steps:
        typer.echo(step)
    typer.echo(f"fills={res.fills} positions={res.positions}")


# ----------------------------------------------------------------------- account / ui
@app.command()
@_guard
def account(snapshot: bool = typer.Option(True, "--snapshot/--no-snapshot",
                                          help="Record today's snapshot (powers the equity curve)"),
            as_json: bool = typer.Option(False, "--json")) -> None:
    """Show the broker account; by default also record today's snapshot."""
    from aqp.execution.snapshots import record_snapshot

    platform = _platform()
    acct = platform.broker.account()
    if snapshot:
        record_snapshot(platform.engine, acct)
    if as_json:
        _emit(acct.model_dump(mode="json"))
        return
    longs = sum(1 for p in acct.positions.values() if p.quantity > 0)
    typer.echo(f"{acct.broker}: cash {acct.cash:,.0f}  equity {acct.equity:,.0f}  "
               f"positions {len(acct.positions)} ({longs} long / "
               f"{len(acct.positions) - longs} short)  marked {acct.trading_date}")


@app.command()
def ui(host: str = typer.Option("127.0.0.1", help="Bind address; no authentication, keep loopback"),
       port: int = typer.Option(8501)) -> None:
    """Open the read-only Streamlit dashboard (runs, factors, backtests, orders, portfolio)."""
    import subprocess
    import sys

    try:
        import streamlit  # noqa: F401
    except ImportError:
        typer.echo("error: the dashboard needs the 'ui' extra: uv sync --extra ui", err=True)
        raise typer.Exit(1) from None
    script = Path(__file__).parent / "ui" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(script), "--server.address", host,
           "--server.port", str(port), "--server.headless", "true",
           "--browser.gatherUsageStats", "false"]
    raise typer.Exit(subprocess.call(cmd))  # noqa: S603


# ------------------------------------------------------------------------ worker
@app.command()
def worker() -> None:
    """Serve scheduled Prefect flows (research weekdays 06:00 UTC, rebalance 21:30 UTC)."""
    try:
        from prefect import flow, serve
    except ImportError:
        typer.echo("prefect is not installed; install the 'orchestration' extra "
                   "(pip install 'aqp[orchestration]') or run the CLI commands from cron.",
                   err=True)
        raise typer.Exit(1) from None

    @flow(name="aqp-research")  # type: ignore[untyped-decorator]
    def research_flow(lookback_days: int = 1500) -> None:
        from aqp.orchestration.research import ResearchCycle

        platform = _platform()
        end = date.today()
        panel = platform.load_panel(end - timedelta(days=lookback_days), end)
        rep = ResearchCycle(platform).run(panel)
        _write_report("research", rep.to_dict())

    @flow(name="aqp-rebalance")  # type: ignore[untyped-decorator]
    def rebalance_flow(strategy: str) -> None:
        from aqp.orchestration.rebalance import RebalancePipeline

        rep = RebalancePipeline(_platform()).run(strategy)  # creates a batch; never submits
        _write_report("rebalance", rep.to_dict())

    serve(
        research_flow.to_deployment(name="research", cron="0 6 * * 1-5"),
        rebalance_flow.to_deployment(name="rebalance", cron="30 21 * * 1-5",
                                     parameters={"strategy": "research_blend"}),
    )


if __name__ == "__main__":
    app()
