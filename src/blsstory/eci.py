"""
Composition-fixed check for RQ1: the Employment Cost Index (ECI), private industry, wages and salaries
(series CIU2020000000000I, quarterly index, December 2005 = 100). Unlike average hourly earnings, the ECI holds
the mix of jobs fixed, so it is not moved by low-paid workers leaving the payroll.

    python -m blsstory.eci        # fetches once into data/raw/bls_eci_private_wages.csv (public API, no key)
"""
from __future__ import annotations

import json
import urllib.request

import pandas as pd

from . import config as C

SERIES = "CIU2020000000000I"
RAW = C.PROJECT_ROOT / "data" / "raw" / "bls_eci_private_wages.csv"


def fetch(start: int = 2018, end: int = 2025) -> pd.DataFrame:
    url = f"https://api.bls.gov/publicAPI/v2/timeseries/data/{SERIES}?startyear={start}&endyear={end}"
    with urllib.request.urlopen(url, timeout=60) as r:
        js = json.load(r)
    rows = [{"series_id": SERIES, "year": int(d["year"]), "quarter": d["period"], "value": float(d["value"])}
            for d in js["Results"]["series"][0]["data"]]
    df = pd.DataFrame(rows).sort_values(["year", "quarter"]).reset_index(drop=True)
    df.to_csv(RAW, index=False)
    return df


def load() -> pd.DataFrame:
    return pd.read_csv(RAW) if RAW.exists() else fetch()


def compare(w: pd.DataFrame | None = None) -> dict:
    """Dec 2018 -> Dec 2025 growth of the ECI vs average hourly earnings and CPI over the same months."""
    from . import data
    w = data.ts() if w is None else w
    e = load().set_index(["year", "quarter"])["value"]
    b, t = pd.Timestamp("2018-12-01"), pd.Timestamp("2025-12-01")
    pct = lambda a, z: 100 * (z / a - 1)  # noqa: E731
    out = {"eci": pct(e[(2018, "Q04")], e[(2025, "Q04")]),
           "ahe": pct(w.loc[b, "Avg_Hourly_Earnings_Private"], w.loc[t, "Avg_Hourly_Earnings_Private"]),
           "cpi": pct(w.loc[b, "CPI_All_Items"], w.loc[t, "CPI_All_Items"]),
           "eci_2020q1_q2": pct(e[(2020, "Q01")], e[(2020, "Q02")]),
           "ahe_mar_jun_2020": pct(w.loc["2020-03-01", "Avg_Hourly_Earnings_Private"],
                                   w.loc["2020-06-01", "Avg_Hourly_Earnings_Private"])}
    return out


if __name__ == "__main__":
    fetch()
    print(json.dumps(compare(), indent=2))
