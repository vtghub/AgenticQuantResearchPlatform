"""AQP dashboard (Streamlit): runs, factors, backtests, orders, portfolio, agents, data.

Run with ``aqp ui`` (loopback only, no authentication). It is deliberately READ-ONLY: it
opens the database read-only and never builds the platform, so it cannot approve, submit,
activate or trade. Human actions stay in the CLI/API where the `human:<id>` gate lives.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from aqp.core.config import get_settings
from aqp.ui import queries as q

st.set_page_config(page_title="AQP", page_icon=":chart_with_upwards_trend:", layout="wide")

STATUS_COLORS = {
    "candidate": "#2a9d8f", "promoted": "#1d6f65", "rejected": "#c8553d", "evaluated": "#8d99ae",
    "proposed": "#adb5bd", "retired": "#6c757d",
}
PAGES = ["Overview", "Research runs", "Factors", "Backtests & trials", "Strategies & orders",
         "Portfolio", "Agents & decisions", "Data"]
SETTINGS = get_settings()
ENGINE = q.readonly_engine(SETTINGS)


# ----------------------------------------------------------------------------- helpers
_SETTINGS_ONLY = {"load_reports", "price_coverage"}
_ENGINE_AND_SETTINGS = {"positions", "overview"}


@st.cache_data(ttl=20, show_spinner=False)
def cached(name: str, *args: Any) -> Any:
    """Run a query from ``aqp.ui.queries`` and cache it briefly (sidebar *Refresh* clears it)."""
    fn = getattr(q, name)
    if name in _SETTINGS_ONLY:
        return fn(SETTINGS, *args)
    if name in _ENGINE_AND_SETTINGS:
        return fn(ENGINE, SETTINGS, *args)
    return fn(ENGINE, *args)


def money(x: float | None) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:,.0f}"


def num(x: float | None, nd: int = 2) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{nd}f}"


def when(x: Any) -> str:
    return "never" if x is None or pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d %H:%M")


def empty(msg: str) -> None:
    st.info(msg)


def table(df: pd.DataFrame, **kw: Any) -> None:
    st.dataframe(df, width="stretch", hide_index=True, **kw)


def fig_show(fig: go.Figure, height: int = 320) -> None:
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      legend={"orientation": "h", "y": -0.2})
    st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------------------- pages
def page_overview() -> None:
    o = cached("overview")
    c = st.columns(5)
    c[0].metric("Paper equity", money(o["equity"]), help=f"as of {o['equity_day']}")
    c[1].metric("Active / draft strategies", f"{o['active_strategies']} / {o['draft_strategies']}")
    c[2].metric("Awaiting approval", o["awaiting_approval"])
    c[3].metric("Orders in flight", o["in_flight"])
    c[4].metric("Factors / trials", f"{o['n_factors']} / {o['n_trials']}")
    c = st.columns(3)
    c[0].caption(f"Last data ingest: {when(o['last_ingest'])}")
    c[1].caption(f"Last research cycle: {when(o['last_research'])}")
    c[2].caption(f"Last agent run: {when(o['last_agent_run'])}")

    if o["awaiting_approval"]:
        st.warning(f"{o['awaiting_approval']} order batch(es) await a human decision. In a "
                   "terminal: `aqp orders list --status pending_approval`, then "
                   "`aqp orders approve BATCH_ID --approver human:YOU`.")
    if o["active_strategies"] == 0:
        st.info("No active strategy, so nothing trades. Research saves *draft* strategies; a "
                "human activates one with `aqp strategy activate NAME --approver human:YOU`.")

    hist = cached("account_history")
    st.subheader("Paper account equity")
    if len(hist) >= 2:
        fig = px.line(hist, x="day", y="equity", markers=True)
        fig_show(fig, 260)
    else:
        empty("The equity curve appears once the daily job has recorded a few days of snapshots.")

    left, right = st.columns(2)
    with left:
        st.subheader("Recent research cycles")
        cyc = q.research_cycles(cached("load_reports", "research")[:5])
        if cyc.empty:
            empty("No research cycles yet (`aqp research`).")
        else:
            table(cyc[["when", "agent_proposals", "proposals_passed", "candidates",
                       "strategy_saved", "deflated_sharpe"]])
    with right:
        st.subheader("Recent agent runs")
        runs = cached("agent_runs", 8)
        if runs.empty:
            empty("No agent runs recorded.")
        else:
            table(runs[["started_at", "agent", "model", "status", "seconds"]])


def page_research() -> None:
    reports = cached("load_reports", "research")
    if not reports:
        return empty("No research reports yet. Run `aqp research` (the weekly task does this).")
    cyc = q.research_cycles(reports)
    st.subheader("Research cycles")
    table(cyc.drop(columns=["themes", "file"]))
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_scatter(x=cyc["when"], y=cyc["deflated_sharpe"], name="Deflated Sharpe",
                        mode="lines+markers")
        fig.add_scatter(x=cyc["when"], y=cyc["overfit_risk"], name="Overfit risk",
                        mode="lines+markers")
        fig.update_layout(title="Strength of the best strategy per cycle")
        fig_show(fig)
    with right:
        fig = px.bar(cyc, x="when", y="n_trials", title="Hypotheses counted (multiple testing)")
        fig_show(fig)

    st.subheader("Cycle detail")
    labels = [f"{r['_when']:%Y-%m-%d %H:%M}  ({r['_file']})" for r in reports]
    pick = st.selectbox("Cycle", range(len(reports)), format_func=lambda i: labels[i])
    r = reports[pick]
    st.markdown("**Themes explored**")
    for t in r.get("themes", []):
        st.markdown(f"- {t}")
    for n in r.get("notes", []):
        st.caption(n)
    bt = r.get("backtest") or {}
    if bt:
        m = bt.get("metrics", {})
        c = st.columns(6)
        c[0].metric("Sharpe (net)", num(m.get("sharpe")))
        c[1].metric("CAGR", f"{(m.get('cagr') or 0):.1%}")
        c[2].metric("Max drawdown", f"{(m.get('max_drawdown') or 0):.1%}")
        c[3].metric("Deflated Sharpe", num(bt.get("deflated_sharpe"), 3))
        c[4].metric("Trials", bt.get("n_trials", "n/a"))
        c[5].metric("Strategy saved", "yes" if r.get("strategy_saved") else "no")
    fac = q.report_factors(r)
    if not fac.empty:
        new_only = st.toggle("Only factors proposed by agents", value=True)
        if new_only:
            fac = fac[fac["author"] != "library"]
        table(fac)


def page_factors() -> None:
    f = cached("factors")
    if f.empty:
        return empty("No factors registered yet.")
    c = st.columns(3)
    status = c[0].multiselect("Status", sorted(f["status"].unique()),
                              default=sorted(f["status"].unique()))
    fam = c[1].multiselect("Family", sorted(f["family"].unique()),
                           default=sorted(f["family"].unique()))
    auth = c[2].multiselect("Author", sorted(f["author"].unique()),
                            default=sorted(f["author"].unique()))
    v = f[f["status"].isin(status) & f["family"].isin(fam) & f["author"].isin(auth)]
    st.caption(f"{len(v)} of {len(f)} factors")
    if "t_stat" in v and v["t_stat"].notna().any():
        fig = px.scatter(v, x="t_stat", y="ls_sharpe", color="status", hover_name="name",
                         color_discrete_map=STATUS_COLORS,
                         labels={"t_stat": "IC t-stat (Newey-West)",
                                 "ls_sharpe": "Long-short Sharpe"})
        fig.add_vline(x=2, line_dash="dot")
        fig.add_vline(x=-2, line_dash="dot")
        fig_show(fig, 360)
    cols = ["name", "status", "family", "author", "t_stat", "ic_mean", "ls_sharpe", "turnover",
            "coverage", "status_reason", "expression"]
    table(v[[c for c in cols if c in v]])
    st.subheader("Evaluation history")
    name = st.selectbox("Factor", v["name"].tolist()) if not v.empty else None
    if name:
        row = v[v["name"] == name].iloc[0]
        st.code(row["expression"], language="text")
        st.caption(row.get("status_reason") or "")
        h = cached("factor_history", name)
        if len(h) >= 2:
            fig_show(px.line(h, x="evaluated_at", y="t_stat", markers=True,
                             title="t-stat across evaluations"), 260)
        elif len(h) == 1:
            st.caption(f"One evaluation so far: t = {num(h['t_stat'].iloc[0])}")


def page_backtests() -> None:
    t = cached("trials")
    if t.empty:
        return empty("No trials yet.")
    st.subheader("Hypotheses examined (the multiple-testing count)")
    c = st.columns(3)
    c[0].metric("Total trials", len(t))
    c[1].metric("Factor screens", int((t["kind"] == "screen").sum()))
    c[2].metric("Full backtests", int((t["kind"] == "backtest").sum()))
    left, right = st.columns(2)
    with left:
        fig = px.histogram(t, x="sharpe", color="kind", nbins=30, barmode="overlay",
                           title="Distribution of trial Sharpes")
        fig_show(fig)
    with right:
        cum = t.assign(n=range(1, len(t) + 1))
        fig_show(px.line(cum, x="created_at", y="n", title="Cumulative trials over time"))

    st.subheader("Backtest results")
    b = cached("backtests")
    if b.empty:
        return empty("No full backtests recorded.")
    table(b.drop(columns=["run_id"]))
    pick = st.selectbox("Backtest", b["run_id"].tolist(),
                        format_func=lambda i: f"{b.set_index('run_id').loc[i, 'strategy']}  "
                        f"({when(b.set_index('run_id').loc[i, 'created_at'])})")
    d = cached("backtest_detail", pick)
    m = d.get("metrics", {})
    c = st.columns(6)
    c[0].metric("Sharpe", num(m.get("sharpe")))
    c[1].metric("Sortino", num(m.get("sortino")))
    c[2].metric("CAGR", f"{(m.get('cagr') or 0):.1%}")
    c[3].metric("Ann. vol", f"{(m.get('ann_vol') or 0):.1%}")
    c[4].metric("Max DD", f"{(m.get('max_drawdown') or 0):.1%}")
    c[5].metric("Avg turnover", f"{(m.get('avg_turnover') or 0):.2f}")
    folds = pd.DataFrame(d.get("folds", []))
    if not folds.empty:
        fig = px.bar(folds, x="fold", y="sharpe", title="Walk-forward fold Sharpes")
        fig.add_hline(y=0, line_color="gray")
        fig_show(fig, 260)
    with st.expander("Config and notes"):
        st.json({"config": d.get("config"), "notes": d.get("notes"),
                 "used_holdout": d.get("used_holdout")})


def page_orders() -> None:
    st.caption("Read-only. Approving, rejecting and submitting happen in the CLI or API, "
               "where only `human:<id>` approvers are accepted.")
    s = cached("strategies")
    st.subheader("Strategies")
    if s.empty:
        empty("No strategies yet. Research saves drafts only when a blend passes the gates.")
    else:
        table(s)
    st.subheader("Order batches")
    b = cached("batches")
    if b.empty:
        return empty("No order batches yet. The daily job creates one per active strategy.")
    status = st.multiselect("Status", sorted(b["status"].unique()),
                            default=sorted(b["status"].unique()))
    v = b[b["status"].isin(status)]
    table(v)
    if v.empty:
        return
    bid = st.selectbox("Batch", v["batch_id"].tolist())
    d = cached("batch_detail", bid)
    c = st.columns(4)
    c[0].metric("Status", d.get("status", "n/a"))
    c[1].metric("Orders", len(d.get("orders", [])))
    gross = (d.get("pretrade") or {}).get("gross")
    c[2].metric("Gross / NAV", num(gross))
    c[3].metric("As of", str(d.get("as_of")))
    for reason in d.get("escalation_reasons", []):
        st.warning(reason)
    breaches = (d.get("pretrade") or {}).get("breaches") or []
    if breaches:
        st.markdown("**Risk / pre-trade breaches**")
        table(pd.DataFrame(breaches))
    for a in d.get("approvals", []):
        st.success(f"{'Approved' if a.get('approved') else 'Rejected'} by {a.get('approver')} "
                   f"at {a.get('at')}: {a.get('comment') or ''}")
    orders = q.batch_orders(d)
    if not orders.empty:
        table(orders.sort_values("notional", ascending=False))
        fig = px.bar(orders.sort_values("notional"), x="notional", y="symbol", color="side",
                     orientation="h", title="Order notionals",
                     color_discrete_map={"buy": "#2a9d8f", "sell": "#c8553d"})
        fig_show(fig, max(300, 14 * len(orders)))
    if d.get("status") == "pending_approval":
        st.code(f"aqp orders approve {bid} --approver human:YOU", language="bash")


def page_portfolio() -> None:
    hist = cached("account_history")
    pos = cached("positions")
    cash = cached("paper_cash")
    if hist.empty and pos.empty:
        return empty("No paper account activity yet. Once an approved batch fills (the daily "
                     "job reconciles), positions and the equity curve appear here.")
    if not pos.empty:
        longs, shorts = pos[pos["quantity"] > 0], pos[pos["quantity"] < 0]
        c = st.columns(5)
        c[0].metric("Cash", money(cash))
        c[1].metric("Positions", f"{len(longs)} long / {len(shorts)} short")
        c[2].metric("Long value", money(longs["market_value"].sum()))
        c[3].metric("Short value", money(shorts["market_value"].sum()))
        c[4].metric("Unrealized P&L", money(pos["unrealized_pnl"].sum()))
    if len(hist) >= 2:
        left, right = st.columns(2)
        with left:
            fig_show(px.line(hist, x="day", y="equity", markers=True, title="Equity"))
        with right:
            fig = go.Figure()
            fig.add_scatter(x=hist["day"], y=hist["gross"], name="Gross exposure")
            fig.add_scatter(x=hist["day"], y=hist["net"], name="Net exposure")
            fig.update_layout(title="Exposure ($)")
            fig_show(fig)
    elif len(hist) == 1:
        st.caption("One snapshot so far; curves appear after a second day.")
    if not pos.empty:
        st.subheader("Positions")
        table(pos)
        top = pd.concat([pos.head(15), pos.tail(15)]).drop_duplicates("symbol")
        fig = px.bar(top.sort_values("market_value"), x="market_value", y="symbol",
                     color="side", orientation="h", title="Largest positions",
                     color_discrete_map={"long": "#2a9d8f", "short": "#c8553d"})
        fig_show(fig, max(320, 16 * len(top)))
    f = cached("fills")
    if not f.empty:
        st.subheader("Fills")
        table(f)


def page_agents() -> None:
    runs = cached("agent_runs", 500)
    dec = cached("decisions", 1000)
    st.subheader("Agent runs (LLM calls)")
    if runs.empty:
        empty("No agent runs recorded.")
    else:
        agent = st.multiselect("Agent", sorted(runs["agent"].unique()),
                               default=sorted(runs["agent"].unique()))
        v = runs[runs["agent"].isin(agent)]
        left, right = st.columns(2)
        with left:
            by = v.groupby(["agent", "status"]).size().reset_index(name="runs")
            fig_show(px.bar(by, x="agent", y="runs", color="status", title="Runs by agent/status"))
        with right:
            sec = v.groupby(["agent", "model"])["seconds"].mean().reset_index()
            fig_show(px.bar(sec, x="agent", y="seconds", color="model", barmode="group",
                            title="Mean seconds per run"))
        table(v.drop(columns=["output", "id"]))
        pick = st.selectbox("Inspect output of run", v["id"].tolist(),
                            format_func=lambda i: f"{v.set_index('id').loc[i, 'agent']} "
                            f"{when(v.set_index('id').loc[i, 'started_at'])}")
        out = v.set_index("id").loc[pick, "output"]
        st.code(out or "(no output)", language="json")
    st.subheader("Typed decisions")
    if dec.empty:
        return empty("No decisions recorded.")
    types = st.multiselect("Decision type", sorted(dec["decision_type"].unique()),
                           default=sorted(dec["decision_type"].unique()))
    d = dec[dec["decision_type"].isin(types)]
    left, right = st.columns(2)
    with left:
        by = d.groupby(["decision_type", "action"]).size().reset_index(name="n")
        fig_show(px.bar(by, x="decision_type", y="n", color="action",
                        title="Outcome by decision type"))
    with right:
        p = d.dropna(subset=["probability"])
        if not p.empty:
            fig_show(px.histogram(p, x="probability", color="decision_type", nbins=20,
                                  title="Predicate probabilities"))
    table(d)


def page_data() -> None:
    cov = cached("price_coverage")
    if cov:
        c = st.columns(4)
        c[0].metric("Symbols", cov["symbols"])
        c[1].metric("First bar", str(cov["first"]))
        c[2].metric("Last bar", str(cov["last"]))
        c[3].metric("Price rows", f"{cov['rows']:,}")
        fig_show(px.bar(cov["per_year"], x="year", y="rows", title="Price rows per year"), 260)
    else:
        empty("Price store not found or empty. Run `aqp ingest --start 2018-01-01`.")
    h = cached("ingest_history")
    st.subheader("Ingest history")
    if h.empty:
        return empty("No ingests recorded.")
    daily = h.assign(day=h["ingested_at"].dt.date).groupby(["day", "dataset"])["rows"] \
        .sum().reset_index()
    fig_show(px.bar(daily, x="day", y="rows", color="dataset", title="Rows written per day"), 280)
    rej = h[h["dataset"] == "prices_rejected"]
    if not rej.empty:
        st.caption(f"{int(rej['rows'].sum())} price rows were dropped by the hard quality gate "
                   "(non-positive price, high < low, close outside range).")
    table(h.head(200))


PAGE_FUNCS = {
    "Overview": page_overview, "Research runs": page_research, "Factors": page_factors,
    "Backtests & trials": page_backtests, "Strategies & orders": page_orders,
    "Portfolio": page_portfolio, "Agents & decisions": page_agents, "Data": page_data,
}


def main() -> None:
    with st.sidebar:
        st.title("AQP")
        st.caption("Agentic Quant Research Platform")
        page = st.radio("Page", PAGES, label_visibility="collapsed")
        if st.button("Refresh data"):
            st.cache_data.clear()
        st.divider()
        st.caption("Read-only dashboard")
        st.caption(f"DB: {q.db_path(SETTINGS) or 'external'}")
        st.caption(f"Updated {datetime.now():%H:%M:%S}")
    st.header(page)
    PAGE_FUNCS[page]()


main()
