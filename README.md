# AQP — Agentic Quant Research Platform

A modular, production-shaped platform that mines free public US-equity data, discovers
and validates factors, builds signals, backtests them with research hygiene, constructs and
optimizes portfolios under hard risk limits, and generates orders for a paper broker.
LLM agents and typed decision models are used where judgement helps; **every number that
matters is computed by deterministic, tested code**, and **every order needs a human**.

> Research software. Not investment advice. Paper trading only.

## Design in one picture

```
            ┌────────────── agentic shell (free LLMs via LiteLLM, typed decisions) ─────────────┐
            │ supervisor → research agent → critic agent → signal agent   risk agent  reporting │
            │      ▲            │ DSL only        ▲            │            (advisory)          │
            └──────┼────────────┼─────────────────┼────────────┼──────────────────────────────────┘
                   │            ▼                 │            ▼
 data ──► PanelData (PIT) ──► factor DSL ──► evaluation ──► registry ──► signal ──► backtest (purged WF, DSR)
 (yfinance, EDGAR,                │ gates: t-stat, coverage, redundancy, plausibility decision,
  FRED, S&P 500)                  │        critic verdict  (agents can't loosen them)
                                  ▼
                 DRAFT strategy ──(human activates)──► rebalance: regime decision → risk model →
                 cvxpy optimizer under hard limits → TargetPortfolio → OMS pre-trade checks →
                 OrderBatch PENDING_APPROVAL ──(human approves)──► sim / Alpaca-paper broker
```

Key principles:

* **Deterministic core, agentic shell.** Agents propose (hypotheses, critiques, blends,
  reviews). Engines and gates decide. Agents cannot place orders, approve batches,
  activate strategies or change risk limits; those paths require `human:<id>`.
* **Factor DSL, never `exec`.** Agents write expressions like
  `-rank(pct_change(adj_close, 5))`, parsed with an AST whitelist, window limits and no
  negative lags. A property test proves no look-ahead.
* **Point-in-time everything.** Fundamentals become visible the business day after SEC
  `filed`; signals at close *t* trade at *t+1*; index membership masks survivorship.
* **Research hygiene.** Untouched final holdout, purged/embargoed walk-forward folds,
  trial registry → deflated Sharpe, costs + slippage + borrow always on.
* **Typed decisions.** Closed-set judgements (is this price jump a data error? what regime
  are we in? escalate this batch?) go through a `DecisionProvider` with calibrated
  probabilities and an ACT / ESCALATE / REJECT policy. Providers: deterministic rules,
  local Ollama (free), and opt-in TypeSafe **Jev** and **OpenAI Decisions API** adapters.
* **Free-first.** Ollama locally, then free API tiers (Gemini, Groq, OpenRouter) via
  LiteLLM; paid models are refused unless you set a budget. OSS solvers (Clarabel, OSQP,
  SCS). Runs on a laptop, kind, or Oracle Cloud Always Free.
* **Graceful degradation.** Every agent step has a deterministic fallback, so the whole
  pipeline runs with `AQP_AGENTS_ENABLED=false` or when the LLM backend is down.

## Packages (`src/aqp/`)

| Package | Responsibility |
|---|---|
| `core` | Settings, logging, contracts (`schemas`), protocols, `PanelData`, shared stats, DB |
| `data` | yfinance / SEC EDGAR / FRED / Wikipedia S&P 500 sources, Parquet store, PIT fundamentals, quality checks |
| `features` | Safe factor expression DSL (28 operators) |
| `factors` | Classic factor library, IC/decay/quantile evaluation, versioned registry |
| `signals` | Winsorize → z-score → neutralize → blend (equal / IC-weighted / ridge, lag-safe) |
| `backtest` | Vectorised engine, costs, purged walk-forward CV, PSR/DSR, trial registry |
| `risk` | Factor risk model (market + sector + PCA), limits, pre-trade portfolio checks |
| `portfolio` | cvxpy optimizer under hard limits, vol targeting, construction, allocation |
| `execution` | OMS with approval state machine, pre-trade checks, sim + Alpaca-paper brokers |
| `decisions` | Typed decision service, providers (rule, local, Jev, OpenAI), policy, calibration |
| `llm` | Tiered free-first router, schema repair loop, fallback chains, cache, rate limits, budget |
| `agents` | Research, critic, signal, risk, reporting, data-triage, supervisor agents + prompts |
| `orchestration` | Platform wiring, research cycle, rebalance pipeline, strategy lifecycle, demo |
| `api`, `cli` | FastAPI service and `aqp` CLI |

## Quick start

```bash
uv sync --extra data --extra api --extra agents
uv run pytest -m "not network and not llm"
uv run aqp demo --no-llm
```

`aqp demo` runs the whole loop offline on a synthetic market with planted alpha:
research → DRAFT strategy → human activation → rebalance → approval → fills.

With a local LLM:

```bash
ollama pull llama3.2 && ollama pull qwen2.5:7b
uv run aqp demo --with-llm
```

Real data (free sources; set `AQP_SEC_USER_AGENT="Your Name you@example.com"`):

```bash
uv run aqp db init
uv run aqp ingest --start 2018-01-01
uv run aqp research
uv run aqp strategy activate research_blend --approver human:you
uv run aqp rebalance --strategy research_blend
uv run aqp orders approve <batch_id> --approver human:you
```

Dashboard: `uv sync --extra ui && uv run aqp ui` opens a read-only view of runs, factors, backtests,
orders, the paper portfolio and agent/decision audit at <http://127.0.0.1:8501>.

Deployment (compose, kind, Oracle Cloud Always Free OKE): see [docs/deploy.md](docs/deploy.md).
Architecture details and agentic practices: [docs/architecture.md](docs/architecture.md).
Coding conventions: [docs/CONVENTIONS.md](docs/CONVENTIONS.md).

## Configuration

Environment variables (prefix `AQP_`, see `src/aqp/core/config.py` and `.env.example`) plus
versioned policy files in `config/`:

* `limits.yaml`: hard risk limits per strategy (code-reviewed; nothing agentic can change them)
* `llm.yaml`: model chains per tier (reasoning / coding / light) and per-agent step limits
* `decisions.yaml`: decision types, provider chains and ACT/REJECT thresholds

## Known limitations

* Free data: S&P 500 membership is reconstructed from Wikipedia's change log (incomplete
  pre-2000, delisted tickers often lack yfinance history); FRED values are latest-revised,
  not vintage; fundamentals use annual flow items (no TTM yet).
* Jev and OpenAI Decisions adapters implement an *assumed* wire format (both APIs are new);
  verify against official docs before enabling (search for `VERIFY`).
* The backtest is daily, close-to-close with linear costs; no intraday or market-impact model.
