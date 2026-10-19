"""PanelData: the in-memory market data contract shared by every engine.

Conventions (enforced across the platform):

* Every field is a *wide* ``pd.DataFrame``: index = trading dates
  (``DatetimeIndex``, tz-naive, sorted, unique), columns = symbols (str, sorted).
  All fields share exactly the same index and columns.
* **Point in time**: row ``t`` contains only information known at the close of
  day ``t``. Fundamentals are aligned on their SEC *filed* date (not period end)
  and forward-filled. Anything derived from row ``t`` may trade no earlier than
  the open of ``t+1`` (the backtest engine applies that lag, not the factor code).
* ``universe`` is a boolean mask of the same shape: True where the symbol was an
  index member on that date (survivorship-bias control). Factor values outside
  the universe are ignored by evaluation and construction.
* ``sectors`` maps symbol -> sector label (GICS-like); unknown = "Unknown".

Standard price fields: open, high, low, close, adj_close, volume.
Derived conveniences (computed lazily, see ``field``): ret_1d (adj_close pct
change), dollar_volume, vwap_proxy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from aqp.core.errors import DataError

PRICE_FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "adj_close", "volume")
DERIVED_FIELDS: tuple[str, ...] = ("ret_1d", "dollar_volume", "vwap_proxy")


@dataclass(frozen=True)
class PanelData:
    fields: Mapping[str, pd.DataFrame]
    universe: pd.DataFrame
    sectors: pd.Series = field(default_factory=lambda: pd.Series(dtype=str))
    _cache: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if "adj_close" not in self.fields:
            raise DataError("PanelData requires at least the 'adj_close' field")
        ref = self.fields["adj_close"]
        if not isinstance(ref.index, pd.DatetimeIndex):
            raise DataError("panel index must be a DatetimeIndex")
        if not ref.index.is_monotonic_increasing or not ref.index.is_unique:
            raise DataError("panel index must be sorted and unique")
        for name, frame in self.fields.items():
            if not frame.index.equals(ref.index) or not frame.columns.equals(ref.columns):
                raise DataError(f"field '{name}' is not aligned with adj_close")
        if not self.universe.index.equals(ref.index) or not self.universe.columns.equals(
            ref.columns
        ):
            raise DataError("universe mask is not aligned with adj_close")

    # ------------------------------------------------------------------ access
    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.fields["adj_close"].index)

    @property
    def symbols(self) -> pd.Index:
        return self.fields["adj_close"].columns

    @property
    def available_fields(self) -> list[str]:
        return sorted(set(self.fields) | set(DERIVED_FIELDS))

    def has(self, name: str) -> bool:
        return name in self.fields or name in DERIVED_FIELDS

    def field(self, name: str) -> pd.DataFrame:
        if name in self.fields:
            return self.fields[name]
        if name in self._cache:
            return self._cache[name]
        if name == "ret_1d":
            out = self.fields["adj_close"].pct_change(fill_method=None)
        elif name == "dollar_volume":
            out = self.field("close") * self.field("volume")
        elif name == "vwap_proxy":
            out = (self.field("high") + self.field("low") + self.field("close")) / 3.0
        else:
            raise DataError(f"unknown field '{name}'; available: {self.available_fields}")
        self._cache[name] = out
        return out

    def forward_returns(self, horizon: int = 1) -> pd.DataFrame:
        """Conservative forward return for a signal formed at close ``t``.

        Row ``t`` = adj_close(t+1+h) / adj_close(t+1) - 1: the position is assumed
        to be established during session t+1 and earns returns from close t+1 for
        ``h`` days. Skipping day t+1's move is deliberately pessimistic and keeps
        factor(t) from ever overlapping a return it could not have captured.
        """
        px = self.fields["adj_close"]
        return (px.shift(-(horizon + 1)) / px.shift(-1)) - 1.0

    def sector_of(self, symbols: Iterable[str]) -> pd.Series:
        s = pd.Index(list(symbols))
        return self.sectors.reindex(s).fillna("Unknown")

    # ---------------------------------------------------------------- slicing
    def slice(self, start: pd.Timestamp | str | None = None,
              end: pd.Timestamp | str | None = None) -> PanelData:
        """Date slice (inclusive). Returns a new, independent PanelData."""
        sl = slice(start, end)
        return PanelData(
            fields={k: v.loc[sl] for k, v in self.fields.items()},
            universe=self.universe.loc[sl],
            sectors=self.sectors,
        )

    def select(self, symbols: Iterable[str]) -> PanelData:
        cols = pd.Index(sorted(set(symbols) & set(self.symbols)))
        return PanelData(
            fields={k: v[cols] for k, v in self.fields.items()},
            universe=self.universe[cols],
            sectors=self.sectors.reindex(cols).fillna("Unknown"),
        )

    def masked(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Set values outside the universe to NaN."""
        return frame.where(self.universe.reindex_like(frame).fillna(False).astype(bool))

    # ----------------------------------------------------------- construction
    @classmethod
    def from_long(cls, df: pd.DataFrame, sectors: pd.Series | None = None,
                  universe: pd.DataFrame | None = None) -> PanelData:
        """Build from a long frame with columns [date, symbol, <fields...>]."""
        if not {"date", "symbol"} <= set(df.columns):
            raise DataError("long frame needs 'date' and 'symbol' columns")
        df = df.assign(date=pd.to_datetime(df["date"]).dt.tz_localize(None))
        value_cols = [c for c in df.columns if c not in ("date", "symbol")]
        wide = {
            c: df.pivot_table(index="date", columns="symbol", values=c, aggfunc="last")
            .sort_index()
            .sort_index(axis=1)
            for c in value_cols
        }
        idx = wide["adj_close"].index
        cols = wide["adj_close"].columns
        wide = {k: v.reindex(index=idx, columns=cols).astype(float) for k, v in wide.items()}
        if universe is None:
            universe = wide["adj_close"].notna()
        else:
            universe = universe.reindex(index=idx, columns=cols).fillna(False).astype(bool)
        sec = (sectors if sectors is not None else pd.Series(dtype=str)).reindex(cols)
        return cls(fields=wide, universe=universe, sectors=sec.fillna("Unknown"))

    def with_fields(self, extra: Mapping[str, pd.DataFrame]) -> PanelData:
        """Return a copy with extra (already PIT-aligned) fields reindexed to this panel."""
        merged = dict(self.fields)
        for k, v in extra.items():
            merged[k] = v.reindex(index=self.dates, columns=self.symbols).astype(float)
        return PanelData(fields=merged, universe=self.universe, sectors=self.sectors)


def empty_like(panel: PanelData, fill: float = np.nan) -> pd.DataFrame:
    return pd.DataFrame(fill, index=panel.dates, columns=panel.symbols)
