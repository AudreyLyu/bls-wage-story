"""
Engineered features.

All functions are pure: DataFrame in, new DataFrame out. Missing inputs stay missing;
nothing here forward-fills, so the Oct-2025 shutdown gap propagates honestly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Hourly-earnings series that get a CPI-deflated ("real") version.
AHE_METRICS = [
    "Avg_Hourly_Earnings_Private",
    "AHE_Nonsupervisory_Private",
    "AHE_Information",
    "AHE_Financial_Activities",
    "AHE_Mining_Logging",
    "AHE_Manufacturing",
    "AHE_Leisure_Hospitality",
]

# OEWS top-coding ceiling for May 2024 estimates (wages at or above are not published).
OEWS_TOPCODE_ANNUAL = 239_200
OEWS_TOPCODE_HOURLY = 115.00


# ============================================================================ time series
def regime_of(dates: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Label each date with its macro regime (pre-pandemic, shock, surge, normalization)."""
    dates = pd.Series(pd.to_datetime(dates))
    out = pd.Series(pd.NA, index=dates.index, dtype="string")
    for name, start, end in C.REGIMES:
        out[(dates >= start) & (dates <= end)] = name
    return out


def add_timeseries_features(wide: pd.DataFrame, base: str = C.BASE_MONTH) -> pd.DataFrame:
    """
    Add real wages, labor-tightness ratio, YoY / MoM changes and base-100 indices.

    ``wide`` is the monthly metric-by-column frame indexed by a complete month-start index.
    """
    out = wide.copy()
    cpi = out["CPI_All_Items"]
    cpi_base = cpi.loc[base]

    # Real_Wage: hourly pay in constant base-month dollars. CPI NaN -> real wage NaN (no fill).
    for m in AHE_METRICS:
        out[f"Real_{m}"] = out[m] * cpi_base / cpi
    out["Real_Wage"] = out["Real_Avg_Hourly_Earnings_Private"]

    # quits_to_layoffs: worker bargaining power (>1 = more voluntary quits than layoffs).
    out["quits_to_layoffs"] = out["JOLTS_Quits_k"] / out["JOLTS_Layoffs_Discharges_k"]

    # Year-over-year % change. fill_method=None so a missing month is NOT silently padded.
    level_cols = list(wide.columns) + [f"Real_{m}" for m in AHE_METRICS]
    yoy = out[level_cols].pct_change(12, fill_method=None) * 100
    out = out.join(yoy.add_suffix("_yoy"))

    # Month-over-month CPI inflation for the calendar heatmap.
    out["CPI_All_Items_mom"] = cpi.pct_change(1, fill_method=None) * 100

    out["regime"] = regime_of(out.index).to_numpy()
    return out


def index_to_window_start(frame: pd.DataFrame, start=None) -> pd.DataFrame:
    """Rescale each column to 100 at the first valid value on/after ``start``."""
    sub = frame.loc[start:] if start is not None else frame
    first = sub.apply(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)
    return 100 * sub / first


# ============================================================================ QCEW
def add_qcew_features(sector: pd.DataFrame, county_total: pd.DataFrame) -> pd.DataFrame:
    """workers_per_estab, log wage, and the sector's share of all county jobs."""
    out = sector.copy()
    out["workers_per_estab"] = out["annual_avg_emplvl"] / out["annual_avg_estabs"]
    out["log_wkly_wage"] = np.log(out["annual_avg_wkly_wage"])
    totals = county_total[["area_fips", "annual_avg_emplvl", "annual_avg_wkly_wage"]].rename(
        columns={
            "annual_avg_emplvl": "county_total_emp",
            "annual_avg_wkly_wage": "county_total_wkly_wage",
        }
    )
    out = out.merge(totals, on="area_fips", how="left", validate="many_to_one")
    out["sector_emp_share"] = out["annual_avg_emplvl"] / out["county_total_emp"]
    return out


# ============================================================================ OEWS
def add_oews_spread_features(df: pd.DataFrame) -> pd.DataFrame:
    """spread_ratio (90/10), dollar gap, pay_skew, and a top-coding flag on the 90th pct."""
    out = df.copy()
    # Top-coding vs suppression: BLS suppresses a whole row ('*' -> every wage NaN) but
    # top-codes individual percentiles ('#' -> only the high ones NaN). So a percentile is
    # top-coded exactly when the 10th percentile is published but that percentile is not.
    published = out["a_pct10"].notna()
    for col, flag in [("a_pct90", "p90_topcoded"), ("a_pct75", "p75_topcoded"),
                      ("a_median", "median_topcoded"), ("a_mean", "mean_topcoded")]:
        out[flag] = published & out[col].isna()
    out["spread_ratio"] = out["a_pct90"] / out["a_pct10"]
    out["dollar_gap"] = out["a_pct90"] - out["a_pct10"]
    out["pay_skew"] = (out["a_mean"] - out["a_median"]) / out["a_median"]
    # For display only: a top-coded value is drawn at the ceiling and labeled ">= $239,200";
    # its spread_ratio is then a LOWER BOUND, never mixed into averages as an exact value.
    out["a_pct90_display"] = out["a_pct90"].where(~out["p90_topcoded"], OEWS_TOPCODE_ANNUAL)
    out["a_median_display"] = out["a_median"].where(~out["median_topcoded"], OEWS_TOPCODE_ANNUAL)
    out["spread_ratio_lower_bound"] = out["a_pct90_display"] / out["a_pct10"]
    return out


def add_metro_pay_premium(msa: pd.DataFrame, nat: pd.DataFrame) -> pd.DataFrame:
    """Metro Pay Premium (%) = 100 * (metro median - national median) / national median."""
    nat_cols = nat[["occ_code", "a_median", "tot_emp"]].rename(
        columns={"a_median": "a_median_nat", "tot_emp": "tot_emp_nat"}
    )
    out = msa.merge(nat_cols, on="occ_code", how="left", validate="many_to_one")
    out["metro_pay_premium_pct"] = (
        100 * (out["a_median"] - out["a_median_nat"]) / out["a_median_nat"]
    )
    return out
