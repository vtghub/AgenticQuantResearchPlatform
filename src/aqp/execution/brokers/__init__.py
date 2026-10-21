"""Broker adapters and the config-driven factory."""

from __future__ import annotations

from sqlalchemy import Engine

from aqp.core.config import Settings
from aqp.core.errors import ConfigError
from aqp.core.interfaces import Broker
from aqp.execution.brokers.alpaca_paper import AlpacaPaperBroker
from aqp.execution.brokers.local_paper import LocalPaperBroker, StorePriceLookup
from aqp.execution.brokers.sim_broker import SimBroker


def make_broker(settings: Settings, engine: Engine | None = None) -> Broker:
    """``sim``: in-memory (tests/demo). ``local_paper``: persistent simulated account fed by the
    price store (local daily use). ``alpaca_paper``: Alpaca PAPER, only with both keys."""
    if settings.broker == "sim":
        return SimBroker(initial_cash=settings.sim_initial_cash)
    if settings.broker == "local_paper":
        from aqp.core.db import get_engine
        from aqp.data import ParquetStore

        return LocalPaperBroker(engine or get_engine(settings.db_url),
                                StorePriceLookup(ParquetStore(settings.store_root)),
                                settings.sim_initial_cash)
    if settings.broker == "alpaca_paper":
        if settings.alpaca_api_key is None or settings.alpaca_secret_key is None:
            raise ConfigError("broker=alpaca_paper requires AQP_ALPACA_API_KEY and _SECRET_KEY")
        return AlpacaPaperBroker(
            settings.alpaca_api_key.get_secret_value(),
            settings.alpaca_secret_key.get_secret_value(),
        )
    raise ConfigError(f"unknown broker {settings.broker!r}")


__all__ = ["AlpacaPaperBroker", "LocalPaperBroker", "SimBroker", "make_broker"]
