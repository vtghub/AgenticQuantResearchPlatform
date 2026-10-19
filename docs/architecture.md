# Architecture

## 1. Layers

1. **Contracts** (`aqp.core.schemas`, `aqp.core.interfaces`, `aqp.core.panel`). Versioned
   Pydantic models and Protocols. Packages depend on contracts, never on each other's
   internals; the orchestration layer is the only place that wires packages together.
2. **Deterministic engines**: data, DSL, factor evaluation, signals, backtest, risk,
   optimizer, OMS. Pure functions where possible, fully unit- and property-tested.
3. **Judgement layer**:
   * *Typed decisions* (`aqp.decisions`): closed-answer questions with calibrated
     probabilities. Cheap, fast, auditable, calibratable against outcomes.
   * *Generative agents* (`aqp.agents`): open-ended work (hypotheses, critiques, reviews,
     memos) through structured outputs.
4. **Orchestration** (`aqp.orchestration`): research cycle, rebalance pipeline, strategy
   lifecycle; exposed through the CLI, API, CronJobs and an optional Prefect worker.

## 2. Where LLMs and decisions are used (and where they are not)

| Step | Mechanism | Fallback when unavailable | Can it move money or limits? |
|---|---|---|---|
| Plan research themes | Supervisor agent (reasoning tier) | Rotating default themes | No |
| Propose factors | Research agent → DSL, repair loop on parse errors | Library factors only | No |
| Economic plausibility | Decision `factor.economically_plausible` | ESCALATE (no veto) | No |
| Critique | Critic agent (adversarial) | Stricter t-stat gate (≥ 3) | No |
| Blend factors | Signal agent (tool-using) / decision `signal.blend_method` | Greedy low-corr blend | No |
| Overfitting | Decision `backtest.overfit_risk` (rule, DSR-based) | n/a (rule always on) | No |
| Market regime | Decision `risk.regime` | Rule on VIX / credit / trend | Indirectly: picks a risk-aversion bucket, bounded to 0.5×–2× λ, never limits |
| Escalate batch | Decision `execution.escalate_batch` | ESCALATE | Adds escalation reasons only |
| Risk review | Risk agent (advisory memo) | None | Can only add an escalation |
| Approve orders / activate strategy | **Human only** (`human:<id>`) | n/a | Yes — the only path |

## 3. Agent engineering practices

* **Narrow agents, typed I/O.** Each agent has one job, a Pydantic output model small enough
  for 3B–14B local models, and deterministic `check()` domain validation.
* **Two repair loops.** The router fixes *schema* errors (returns validation errors to the
  model); the agent fixes *domain* errors (e.g. unparseable DSL, duplicate factor).
* **Tool use for capable models.** `ToolAgent` runs a ReAct-style loop where the model may
  only request registered deterministic tools with validated arguments.
* **Bounded and budgeted.** Step limits, retries, per-provider rate limits, a daily budget
  that refuses paid models by default, and response caching for reproducibility.
* **Versioned prompts** (`agents/prompts/<name>.v1.md`); the version is stamped on every
  `AgentRunRecord`, persisted in `agent_runs` for audit and evaluation.
* **Evals.** Unit tests drive agents with scripted completions (no model needed in CI);
  integration tests run the full research cycle with a rule-based fake model; live
  evaluation against Ollama is marked `@pytest.mark.llm`.
* **Fail closed.** A failed agent never produces a weaker gate: missing critic ⇒ stricter
  statistical bar; failed decision ⇒ ESCALATE, never ACT.

## 4. Research hygiene

* Point-in-time panel; signals at close *t* are traded at *t + lag* (lag ≥ 1).
* The last 20% of history is a holdout that research never sees
  (`BacktestConfig.holdout_start`, `HoldoutLockedError`). Holdout evaluation needs an
  explicit, human-approved promotion.
* Every evaluated factor and backtest is a *trial*; the trial registry feeds the Deflated
  Sharpe Ratio, and the overfit decision uses DSR, trial count and fold dispersion.
* Purged and embargoed walk-forward folds; costs, slippage and borrow always on.

## 5. Safety invariants (tested)

* Only `human:<id>` approvers can approve or reject batches, activate strategies or promote
  factors; agents and decision providers have no code path to these actions.
* A batch with any HARD pre-trade or portfolio breach is created REJECTED and can never be
  submitted.
* With approval disabled, any escalation still blocks auto-submission.
* The Alpaca adapter refuses any host other than `paper-api.alpaca.markets`.
* Risk limits load from `config/limits.yaml` only; decision buckets scale risk aversion
  within fixed bounds and cannot touch limits.

## 6. Data flow and storage

* Parquet store (local path or S3-compatible object storage: MinIO, OCI, R2) for prices,
  fundamentals, macro, membership; SQL metadata (SQLite dev / Postgres prod) for registries,
  trials, strategies, orders, decisions, agent runs.
* All contracts are persisted as JSON payloads plus indexed key columns, so schema
  evolution doesn't require migrations for every contract change.
