"""Broker adapters and the config-driven factory."""

from __future__ import annotations

from aqp.core.config import Settings
from aqp.core.errors import ConfigError
from aqp.core.interfaces import Broker
from aqp.execution.brokers.alpaca_paper import AlpacaPaperBroker
from aqp.execution.brokers.sim_broker import SimBroker

DEFAULT_SIM_CASH = 1_000_000.0


def make_broker(settings: Settings) -> Broker:
    """Sim broker by default; Alpaca PAPER only when selected and both keys are present."""
    if settings.broker == "sim":
        return SimBroker(initial_cash=DEFAULT_SIM_CASH)
    if settings.broker == "alpaca_paper":
        if settings.alpaca_api_key is None or settings.alpaca_secret_key is None:
            raise ConfigError("broker=alpaca_paper requires AQP_ALPACA_API_KEY and _SECRET_KEY")
        return AlpacaPaperBroker(
            settings.alpaca_api_key.get_secret_value(),
            settings.alpaca_secret_key.get_secret_value(),
        )
    raise ConfigError(f"unknown broker {settings.broker!r}")


__all__ = ["AlpacaPaperBroker", "SimBroker", "make_broker"]
