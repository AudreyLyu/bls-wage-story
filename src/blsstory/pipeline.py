"""
End-to-end data build: raw CSVs -> cleaned, feature-rich parquet files + cleaning log.

    python -m blsstory.pipeline          (or: make data)

Everything the notebooks and the Dash app read lives in data/processed/, so the app never
touches raw data and starts fast.
"""
from __future__ import annotations

import time

import pandas as pd

from . import cleaning as CL
from . import concentration as K
from . import config as C
from . import features as F
from . import geo


def build(verbose: bool = True) -> dict[str, pd.DataFrame]:
    t0 = time.perf_counter()
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    log = CL.CleaningLog()
    raw = CL.load_raw()

    # geography first (county names feed the QCEW join)
    geojson, county_names = geo.read_counties()
    geo.write_geojson(geojson, C.DATA_PROCESSED / "us_counties_2024.geojson")

    ts_long, ts_wide = CL.clean_timeseries(raw["timeseries"], log)
    ts_feat = F.add_timeseries_features(ts_wide)
    qcew, qcew_total = CL.clean_qcew(raw["qcew"], county_names, log)
    official = CL.clean_qcew_official(raw["qcew_official"])
    oews = CL.clean_oews(raw["oews_msa"], raw["oews_nat"], raw["oews_nonmetro"], log)
    CL.log_feature_step(log, ts_feat, qcew, oews)

    out = {
        "ts_long": ts_long,
        "ts_wide": ts_feat.reset_index(),
        "qcew_county": qcew,
        "qcew_county_total": qcew_total,
        "qcew_official": official,
        **oews,
        # county vs worker averages (computed once here; the app only reads them)
        "task3_gap": K.weighted_vs_unweighted(qcew, qcew_total),
        "task3_reconcile_national": K.reconcile_with_official(qcew, qcew_total, raw["qcew"], official),
        "task3_reconcile_states": K.reconcile_states(qcew, official),
        "concentration": K.concentration_table(qcew, qcew_total),
    }
    for name, df in out.items():
        df.to_parquet(C.DATA_PROCESSED / f"{name}.parquet", index=False)

    log_df = log.to_frame()
    log_df["_order"] = log_df["step"].str.extract(r"(\d+)", expand=False).astype(int) * 10 + log_df["step"].str.len()  # S8a before S8b
    log_df = log_df.sort_values("_order", kind="stable").drop(columns="_order")
    log_df.to_csv(C.DATA_PROCESSED / "cleaning_log.csv", index=False)
    out["cleaning_log"] = log_df

    if verbose:
        print(f"Built {len(out) - 1} tables in {time.perf_counter() - t0:.1f}s -> data/processed")
        for name, df in out.items():
            print(f"  {name:26s} {df.shape[0]:>8,} rows x {df.shape[1]:>3} cols")
    return out


def load(name: str) -> pd.DataFrame:
    """Read one processed table (used by notebooks and the app)."""
    return pd.read_parquet(C.DATA_PROCESSED / f"{name}.parquet")


if __name__ == "__main__":
    build()
