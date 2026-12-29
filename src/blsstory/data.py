"""Cached access to the processed tables (read once per process; the app never touches raw data)."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import config as C
from . import geo


@lru_cache(maxsize=None)
def table(name: str, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Read a processed table once per process; pass `columns` to keep memory small on a server."""
    return pd.read_parquet(C.DATA_PROCESSED / f"{name}.parquet", columns=list(columns) if columns else None)


@lru_cache(maxsize=1)
def ts() -> pd.DataFrame:
    """Monthly wide time series indexed by date."""
    return table("ts_wide").set_index("date").sort_index()


@lru_cache(maxsize=1)
def counties_geojson() -> dict:
    return geo.load_geojson()


@lru_cache(maxsize=1)
def cleaning_log() -> pd.DataFrame:
    return pd.read_csv(C.DATA_PROCESSED / "cleaning_log.csv")
