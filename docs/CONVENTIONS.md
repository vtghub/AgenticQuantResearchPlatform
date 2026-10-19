# Engineering conventions (read before writing code)

## Layout & ownership
- Package code: `src/aqp/<package>/`. Tests: `tests/unit/<package>/test_*.py` (+ `tests/property/` for hypothesis tests).
- Contracts live in `aqp.core.schemas` and protocols in `aqp.core.interfaces`. **Do not edit `src/aqp/core/**`** —
  if a contract needs to change, stop and report the proposed change instead.
- Do not edit `pyproject.toml`. If you need a new dependency, report it; use only installed libs meanwhile
  (numpy, pandas, scipy, statsmodels, scikit-learn, cvxpy+clarabel/osqp/scs, duckdb, pyarrow, pydantic,
  sqlalchemy, httpx, structlog, pyyaml, tenacity, yfinance, typer, fastapi).
- Only touch files in the package(s) you were assigned.

## Data conventions (see `aqp/core/panel.py`)
- Market data = `PanelData`: wide DataFrames, index = DatetimeIndex (dates), columns = symbols.
- Row t = info known at close of t. Never use `shift(-k)` on inputs to produce a value at t, except in
  explicitly named forward-return helpers (`PanelData.forward_returns`).
- Respect `panel.universe` (bool mask): values outside it are ignored.
- Shared helpers in `aqp.core.stats` (cs_rank, cs_zscore, cs_winsorize, cs_demean_by_group, rank_ic,
  newey_west_tstat, ewma_beta, annualise_sharpe). Reuse them; don't re-implement.

## Code style
- Python 3.12+, `from __future__ import annotations`, full type hints (mypy --strict clean), ruff clean
  (line length 100).
- Vectorise with pandas/numpy; no per-symbol Python loops over dates when avoidable.
- Pure functions for numerics; side effects (I/O, DB, network) behind small classes.
- Errors: raise subclasses from `aqp.core.errors`; never swallow exceptions silently.
- Logging: `from aqp.core.logging import get_logger; log = get_logger(__name__)`; structured kv logs.
- Persistence: SQLAlchemy 2.0 typed ORM on `aqp.core.db.Base`; store contracts as JSON
  (`model_dump(mode="json")`) plus indexed key columns. Module paths registered in `aqp.core.tables`.
- Config: `aqp.core.config.get_settings()`; YAML policy via `settings.load_yaml(name)`.
- Docstrings: short; explain *why* and any finance subtleties (PIT, look-ahead, cost assumptions).

## Tests
- Offline by default. Use `aqp.testing.synthetic.make_panel()` (planted alpha in `book_to_market` and
  5-day reversal; `noise_field` is pure noise). Network tests are marked `@pytest.mark.network`.
- Use `tmp_path` and `sqlite:///` in tmp dirs for DB tests; never write to the repo.
- Run: `uv run pytest tests/unit/<package> -q` and `uv run ruff check src/aqp/<package>`.

## Safety invariants (must hold everywhere)
- Agents / decision providers can never place orders, approve batches or change risk limits.
- Holdout data is only evaluated when `allow_holdout=True` (set by a human-approved promotion).
- Transaction costs are always applied in backtests.
