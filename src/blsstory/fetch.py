"""
Download the public BLS files behind the project and write tidy CSVs to data/raw.

    python -m blsstory.fetch                  # everything, into data/raw
    python -m blsstory.fetch --out /tmp/raw   # somewhere else, to compare with the committed files
    python -m blsstory.fetch --only qcew      # one source: series | qcew | oews

Three sources:
  series  monthly CPI, CES, CPS and JOLTS series from the BLS public data API
  qcew    county employment and wages, one CSV per industry from the QCEW open-data service
  oews    occupational wages, May 2024, from the published Excel archives

Bulk downloads are cached in data/raw/_cache, so a second run is offline. The API needs no key; set BLS_API_KEY
to use a registered one. BLS revises some monthly series each year, so a fresh download can differ from the
committed snapshot in the most recent months.
"""
from __future__ import annotations

import argparse
import os
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from . import config as C

CACHE = C.DATA_RAW / "_cache"
AGENT = {"User-Agent": "Mozilla/5.0 (compatible; bls-wage-story/1.0)"}  # BLS rejects library default agents
FIRST_YEAR, LAST_YEAR = 2014, 2025  # 2014 is needed for year-over-year changes from January 2015


class DownloadError(RuntimeError):
    """A BLS endpoint answered with something other than the requested data."""


def request(method: str, url: str, tries: int = 4, **kwargs) -> requests.Response:
    """One HTTP call with retries on throttling and server errors; an HTML page counts as a failure."""
    for attempt in range(tries):
        try:
            r = requests.request(method, url, headers=AGENT, timeout=180, **kwargs)
            problem = None if r.ok else f"HTTP {r.status_code}"
            retry = r.status_code == 429 or r.status_code >= 500
        except (requests.ConnectionError, requests.Timeout) as err:
            problem, retry = type(err).__name__, True
        if problem is None:
            if "html" in r.headers.get("Content-Type", "").lower():
                raise DownloadError(f"{url} returned a web page instead of data")
            return r
        if not retry:
            break
        time.sleep(2 ** attempt)
    raise DownloadError(f"{url}: {problem}")


def cached(name: str, url: str) -> Path:
    """Path to a bulk file, downloaded on first use."""
    path = CACHE / name
    if not path.exists():
        print(f"  downloading {url}", flush=True)
        body = request("GET", url).content
        CACHE.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")  # an interrupted download never looks complete
        part.write_bytes(body)
        part.rename(path)
    return path


# ------------------------------------------------------------------------------------------- monthly series
def year_windows(first: int, last: int, width: int) -> list[tuple[int, int]]:
    return [(y, min(y + width - 1, last)) for y in range(first, last + 1, width)]


def to_number(text) -> float | None:
    """BLS prints a dash for a value that was not collected (for example CPI in October 2025)."""
    try:
        return float(str(text).replace(",", ""))
    except ValueError:
        return None


def monthly_series(names: dict[str, str] = C.BLS_SERIES) -> pd.DataFrame:
    key = os.environ.get("BLS_API_KEY")
    version, width = ("v2", 20) if key else ("v1", 10)
    records = []
    for first, last in year_windows(FIRST_YEAR, LAST_YEAR, width):
        query = {"seriesid": list(names), "startyear": str(first), "endyear": str(last)}
        if key:
            query["registrationkey"] = key
        reply = request("POST", f"https://api.bls.gov/publicAPI/{version}/timeseries/data/", json=query).json()
        if reply.get("status") != "REQUEST_SUCCEEDED":
            raise DownloadError(f"BLS API: {reply.get('status')} {reply.get('message')}")
        for series in reply["Results"]["series"]:
            for obs in series["data"]:
                month = int(obs["period"][1:]) if obs["period"].startswith("M") else 13
                if month > 12:  # M13 is the annual average
                    continue
                notes = [n["text"].strip() for n in obs.get("footnotes", []) if n and n.get("text")]
                records.append((series["seriesID"], names[series["seriesID"]], int(obs["year"]), month,
                                to_number(obs["value"]), "; ".join(notes)))
    table = pd.DataFrame(records, columns=["series_id", "metric", "year", "month", "value", "footnotes"])
    absent = set(names) - set(table["series_id"])
    if absent:
        raise DownloadError(f"no observations for {sorted(absent)}")
    table.insert(4, "date", pd.to_datetime(table[["year", "month"]].assign(day=1)))
    return table.sort_values(["metric", "date"], ignore_index=True)


# ------------------------------------------------------------------------------------------- QCEW
@dataclass(frozen=True)
class Level:
    """Aggregation codes of one geography: (all industries, all owners), (all industries, private), (sector, private)."""
    total: int
    private_total: int
    sector: int


COUNTY, STATE, NATION = Level(70, 71, 74), Level(50, 51, 54), Level(10, 11, 14)
ALL_OWNERS, PRIVATE = 0, 5

MEASURES = ["annual_avg_estabs", "annual_avg_emplvl", "total_annual_wages", "annual_avg_wkly_wage", "avg_annual_pay"]
COUNTY_COLUMNS = ["area_fips", "own_code", "industry_code", "industry_label", "agglvl_code", "year", "qtr", *MEASURES]
OFFICIAL_COLUMNS = ["area_fips", "geo_level", "own_code", "industry_code", "industry_label", "agglvl_code",
                    "disclosure_code", "year", "qtr", *MEASURES]


def qcew_industry(code: str, label: str, year: int = C.QCEW_YEAR) -> pd.DataFrame:
    path = cached(f"qcew_{year}_a_{code}.csv", f"https://data.bls.gov/cew/data/api/{year}/a/industry/{code}.csv")
    return pd.read_csv(path, dtype={"area_fips": str, "industry_code": str}, low_memory=False).assign(
        industry_label=label)


def qcew(names: dict[str, str] = C.QCEW_INDUSTRIES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(disclosed county rows, BLS's own state and national rows). The second table checks sums of the first."""
    counties, official = [], []
    for code, label in names.items():
        table, all_industries = qcew_industry(code, label), code == "10"
        level, owner = table["agglvl_code"], table["own_code"]
        if all_industries:
            keep = level.eq(COUNTY.total) & owner.eq(ALL_OWNERS)
            check = (level.isin([NATION.total, STATE.total]) & owner.eq(ALL_OWNERS)
                     | level.isin([NATION.private_total, STATE.private_total]) & owner.eq(PRIVATE))
        else:
            keep = level.eq(COUNTY.sector) & owner.eq(PRIVATE)
            check = level.isin([NATION.sector, STATE.sector]) & owner.eq(PRIVATE)
        counties.append(table[keep & table["disclosure_code"].ne("N")])  # N = suppressed to protect an employer
        official.append(table[check].assign(geo_level=lambda d: d["area_fips"].eq("US000").map(
            {True: "national", False: "state"})))
    return (pd.concat(counties, ignore_index=True)[COUNTY_COLUMNS],
            pd.concat(official, ignore_index=True)[OFFICIAL_COLUMNS])


# ------------------------------------------------------------------------------------------- OEWS
OEWS_TEXT = {"area", "area_title", "area_type", "prim_state", "naics", "naics_title", "i_group", "own_code",
             "occ_code", "occ_title", "o_group", "annual", "hourly", "pct_total", "pct_rpt"}


def oews(archive: str, workbook: str) -> pd.DataFrame:
    """
    One OEWS workbook. It is chosen by name because the metro archive holds two: MSA_ (metropolitan) and
    BOS_ (nonmetropolitan). Taking the first .xlsx in the archive silently gives the nonmetropolitan one.
    """
    path = cached(f"{archive}.zip", f"https://www.bls.gov/oes/special-requests/{archive}.zip")
    with zipfile.ZipFile(path) as z:
        match = [n for n in z.namelist() if Path(n).name.startswith(workbook) and n.endswith(".xlsx")]
        if len(match) != 1:
            raise DownloadError(f"expected one {workbook}*.xlsx in {path.name}, found {match}")
        with z.open(match[0]) as f:
            table = pd.read_excel(f, dtype={"AREA": str})
    table.columns = table.columns.str.strip().str.lower()
    # '*' and '**' (not released) and '#' (top-coded) become missing; cleaning step S7 tells them apart
    figures = [c for c in table.columns if c not in OEWS_TEXT]
    table[figures] = table[figures].apply(pd.to_numeric, errors="coerce")
    return table


# ------------------------------------------------------------------------------------------- command line
def run(out: Path, only: str | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def save(table: pd.DataFrame, key: str) -> None:
        target = out / C.RAW_FILES[key].name
        table.to_csv(target, index=False)
        print(f"{target.name}: {len(table):,} rows", flush=True)

    if only in (None, "series"):
        save(monthly_series(), "timeseries")
    if only in (None, "qcew"):
        counties, official = qcew()
        save(counties, "qcew")
        save(official, "qcew_official")
    if only in (None, "oews"):
        yy = str(C.OEWS_YEAR)[2:]
        save(oews(f"oesm{yy}ma", "MSA_"), "oews_msa")
        save(oews(f"oesm{yy}nat", "national_"), "oews_nat")
        save(oews(f"oesm{yy}ma", "BOS_"), "oews_nonmetro")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Download the BLS source files.")
    cli.add_argument("--out", type=Path, default=C.DATA_RAW)
    cli.add_argument("--only", choices=["series", "qcew", "oews"])
    args = cli.parse_args()
    run(args.out, args.only)
