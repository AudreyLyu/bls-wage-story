"""
Audit-driven cleaning of the four BLS datasets.

Each step is a small function that (1) measures the problem it fixes, (2) fixes it, and
(3) appends a row to a ``CleaningLog`` with the evidence. The log is saved next to the
processed data and rendered verbatim in the Dash "Data Preparation" tab, so the narrative
can never drift from what the code actually did.

    S1  Time series: Oct-2025 shutdown gap (kept as NaN, flagged, never filled)
    S2  Time series: mixed units -> long-to-wide reshape, unit metadata, rescaling
    S3  OEWS: wrong workbook in the metro archive (nonmetro file loaded as "MSA")
    S4  QCEW: FIPS as strings; drop 000/999 non-county rows, territories, non-positive values
    S5  Geography: boundary vintage (CT planning regions) and county-name join
    S6  OEWS: SOC hierarchy, one o_group level per table (no double counting)
    S7  OEWS: suppressed, top-coded and pay-basis (annual-only / hourly-only) wages
    S8  Small-area noise: MSA employment floor for LQ; robust outlier flags for counties
    S9  Labels, dates and engineered features
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import pandas as pd

from . import config as C
from . import features as F


# ============================================================================ log
@dataclass
class LogEntry:
    step: str
    title: str
    dataset: str
    finding: str
    action: str
    rows_before: int
    rows_after: int
    affected: int
    rationale: str


class CleaningLog:
    """Ordered record of every cleaning decision, with the numbers behind it."""

    def __init__(self) -> None:
        self.entries: list[LogEntry] = []

    def add(self, **kwargs) -> None:
        self.entries.append(LogEntry(**kwargs))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(e) for e in self.entries])


# ============================================================================ loaders
def load_raw() -> dict[str, pd.DataFrame]:
    """Read the raw CSVs with explicit string dtypes for every code column."""
    str_codes = {"area_fips": str, "industry_code": str, "area": str, "occ_code": str,
                 "naics": str, "prim_state": str}
    raw = {
        "timeseries": pd.read_csv(C.RAW_FILES["timeseries"], parse_dates=["date"]),
        "qcew": pd.read_csv(C.RAW_FILES["qcew"], dtype=str_codes),
        "qcew_official": pd.read_csv(C.RAW_FILES["qcew_official"], dtype=str_codes),
    }
    for key in ("oews_msa", "oews_nat", "oews_nonmetro"):
        raw[key] = pd.read_csv(C.RAW_FILES[key], dtype=str_codes, low_memory=False)
    return raw


# ============================================================================ time series
TS_UNITS = {
    "CPI": "Index (1982-84 = 100)",
    "AHE": "Dollars per hour",
    "Avg_Hourly_Earnings": "Dollars per hour",
    "Total_Nonfarm": "Thousands of jobs",
    "JOLTS": "Thousands of workers",
    "Unemployment": "Percent of labor force",
}


def _unit_for(metric: str) -> str:
    for prefix, unit in TS_UNITS.items():
        if metric.startswith(prefix):
            return unit
    raise KeyError(f"No unit registered for metric {metric!r}")


def clean_timeseries(raw: pd.DataFrame, log: CleaningLog) -> tuple[pd.DataFrame, pd.DataFrame]:
    ts = raw.copy()
    ts["date"] = pd.to_datetime(ts["date"])
    ts = ts.sort_values(["metric", "date"]).reset_index(drop=True)
    n = len(ts)

    # ---- S1: shutdown gap
    gap = ts["value"].isna()
    lapse_note = ts["footnotes"].fillna("").str.contains("lapse in appropriations", case=False)
    gap_metrics = sorted(ts.loc[gap, "metric"].unique())
    gap_dates = sorted(ts.loc[gap, "date"].dt.strftime("%Y-%m").unique())
    ts["is_gap"] = gap
    log.add(
        step="S1", title="Shutdown gap in the time series", dataset="bls_timeseries.csv",
        finding=(f"{int(gap.sum())} missing values, all in {', '.join(gap_dates)} "
                 f"({', '.join(gap_metrics)}); {int((gap & lapse_note).sum())} of them carry the "
                 "footnote 'Data unavailable due to the 2025 lapse in appropriations'."),
        action=("Kept as NaN and flagged (is_gap). No forward-fill or interpolation; all % changes "
                "use pct_change(..., fill_method=None), so Oct-2025 YoY/MoM and real wage stay NaN "
                "and the gap is annotated on every chart that spans it."),
        rows_before=n, rows_after=n, affected=int(gap.sum()),
        rationale=("CPI and the household survey were never collected that month. A filled value "
                   "would be invented data and would shift the next month's MoM change into it."),
    )

    # ---- S2: mixed units
    ts["unit"] = ts["metric"].map(_unit_for)
    wide = ts.pivot(index="date", columns="metric", values="value").sort_index()
    wide = wide.asfreq("MS")  # complete monthly index, so shift(12) is exactly 12 months
    units = ts.groupby("unit")["metric"].nunique()
    log.add(
        step="S2", title="Mixed units in one value column", dataset="bls_timeseries.csv",
        finding=(f"The single `value` column mixes {len(units)} units: "
                 + "; ".join(f"{u} ({k} series)" for u, k in units.items()) + "."),
        action=("Attached a unit to every series; reshaped long-to-wide "
                f"({wide.shape[0]} months x {wide.shape[1]} series) on a complete month-start "
                "index; charts compare series only after rescaling (Index = 100 at the start of "
                "the selected window, or YoY %), or on facets with independent y-axes."),
        rows_before=n, rows_after=wide.shape[0], affected=wide.shape[1],
        rationale="Dollars, index points and thousands of workers on one raw axis are meaningless.",
    )
    return ts, wide


# ============================================================================ QCEW
_NONCOUNTY_RE = r"(?:000|999)$"


def clean_qcew(raw: pd.DataFrame, county_names: pd.DataFrame, log: CleaningLog
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    q = raw.copy()
    n0 = len(q)
    assert q["area_fips"].str.fullmatch(r"\d{5}").all(), "area_fips must be 5-digit strings"

    # ---- S4: non-county rows, territories, non-positive values
    noncounty = q["area_fips"].str.contains(_NONCOUNTY_RE, regex=True)
    n_999 = int(q["area_fips"].str.endswith("999").sum())
    q = q[~noncounty]
    territory = q["area_fips"].str[:2] > "56"
    terr_counts = q.loc[territory, "area_fips"].str[:2].value_counts().to_dict()
    q = q[~territory]
    num = ["annual_avg_estabs", "annual_avg_emplvl", "total_annual_wages", "annual_avg_wkly_wage"]
    nonpos = (q[num] <= 0).any(axis=1) | q[num].isna().any(axis=1)
    q = q[~nonpos].copy()
    log.add(
        step="S4", title="Leading zeros, non-county rows and territories", dataset="bls_qcew_county.csv",
        finding=(f"area_fips read as 5-char strings (e.g. '01001', not 1001). {int(noncounty.sum())} "
                 f"rows end in 000/999 ({n_999} are 'unknown county' XX999 rows); "
                 f"{int(territory.sum())} rows are territories (PR '72': {terr_counts.get('72', 0)}, "
                 f"VI '78': {terr_counts.get('78', 0)}); {int(nonpos.sum())} rows have a "
                 "zero/negative/missing count or wage."),
        action=("Dropped rows matching the end-anchored regex (000|999)$, dropped state FIPS > '56', "
                "and guarded ratios/logs against non-positive values."),
        rows_before=n0, rows_after=len(q), affected=n0 - len(q),
        rationale=("XX999 rows are payroll that BLS could not place in a county, so they cannot be "
                   "mapped or compared. The story covers the 50 states + DC."),
    )

    # ---- S5: geography vintage / county-name join
    q = q.merge(county_names, on="area_fips", how="left", validate="many_to_one")
    unmatched = int(q["county_name"].isna().sum())
    ct = sorted(q.loc[q["area_fips"].str.startswith("09"), "area_fips"].unique())
    log.add(
        step="S5", title="Boundary vintage and county names", dataset="bls_qcew_county.csv + Census",
        finding=(f"QCEW 2024 reports Connecticut as {len(ct)} planning regions ({ct[0]}-{ct[-1]}), "
                 "which replaced its 8 counties in 2022; the QCEW slice also has no county names. "
                 "Plotly's sample county GeoJSON predates both changes."),
        action=("Joined to Census 2024 cartographic boundaries (cb_2024_us_county_20m) for shapes "
                f"and names: {q['area_fips'].nunique():,} counties, {unmatched} unmatched rows."),
        rows_before=len(q), rows_after=len(q), affected=unmatched,
        rationale="An old boundary file would silently leave Connecticut blank on the choropleth.",
    )

    # state & sector labels
    q["state_fips"] = q["area_fips"].str[:2]
    q["state"] = q["state_fips"].map(C.STATE_ABBR)
    q["state_name"] = q["state_fips"].map(C.STATE_NAME)
    q["region"] = q["state_fips"].map(C.STATE_REGION)
    q["sector"] = q["industry_label"].map(C.SECTOR_NAMES)
    q["is_focus"] = q["industry_label"].isin(C.FOCUS_SECTORS)

    total = q[q["industry_label"] == "Total_All_Industries"].copy()
    sector = q[q["industry_label"] != "Total_All_Industries"].copy()
    sector = F.add_qcew_features(sector, total)

    # ---- S8 (county part): robust outlier flags within each industry
    def robust_z(s: pd.Series) -> pd.Series:
        mad = (s - s.median()).abs().median() * 1.4826
        return (s - s.median()) / mad if mad > 0 else s * 0.0

    sector["wage_robust_z"] = sector.groupby("industry_label")["log_wkly_wage"].transform(robust_z)
    sector["is_wage_outlier"] = sector["wage_robust_z"].abs() > 3.5
    sector["is_small_cell"] = sector["annual_avg_emplvl"] < 50
    top = sector.nlargest(1, "annual_avg_wkly_wage").iloc[0]
    log.add(
        step="S8a", title="Small-county outliers (QCEW)", dataset="bls_qcew_county.csv",
        finding=(f"{int(sector['is_wage_outlier'].sum())} county-sector rows sit > 3.5 robust SDs "
                 f"from their industry's median log wage; {int(sector['is_small_cell'].sum()):,} "
                 f"rows have < 50 workers. Most extreme: {top['sector']} in {top['county_label']} at "
                 f"${top['annual_avg_wkly_wage']:,.0f}/week."),
        action=("Flagged (is_wage_outlier, is_small_cell) rather than dropped: distribution charts "
                "use a log axis and annotate the tail; the model trains on all rows."),
        rows_before=len(sector), rows_after=len(sector),
        affected=int(sector["is_wage_outlier"].sum()),
        rationale=("A county with one data center or one mine is real, not an error. Deleting it "
                   "would hide exactly the concentration the story is about."),
    )
    return sector.reset_index(drop=True), total.reset_index(drop=True)


def clean_qcew_official(raw: pd.DataFrame) -> pd.DataFrame:
    o = raw.copy()
    o["sector"] = o["industry_label"].map(C.SECTOR_NAMES)
    o["state_fips"] = o["area_fips"].str[:2]
    o["state"] = o["state_fips"].map(C.STATE_ABBR)
    return o


# ============================================================================ OEWS
_MSA_OVERRIDES = {
    "Winston-Salem, NC": "Winston-Salem, NC",
    "Nashville-Davidson--Murfreesboro--Franklin, TN": "Nashville, TN",
    "Urban Honolulu, HI": "Honolulu, HI",
    "Louisville/Jefferson County, KY-IN": "Louisville, KY",
}


def short_msa_name(title: str) -> str:
    """'San Jose-Sunnyvale-Santa Clara, CA' -> 'San Jose, CA' (first city, first state)."""
    if title in _MSA_OVERRIDES:
        return _MSA_OVERRIDES[title]
    cities, _, states = title.rpartition(", ")
    sep = "--" if "--" in cities else r"[-/]"
    first_city = re.split(sep, cities)[0].strip()
    return f"{first_city}, {states.split('-')[0]}"


def clean_occ_title(title: str) -> str:
    """Tidy SOC titles for axis labels: ', All Other' -> ' (all other)'."""
    return re.sub(r",\s*All Other$", " (all other)", str(title)).strip()


def clean_oews(msa: pd.DataFrame, nat: pd.DataFrame, nonmetro: pd.DataFrame, log: CleaningLog
               ) -> dict[str, pd.DataFrame]:
    # ---- S3: wrong workbook (avoided in fetch.py; verified here)
    assert msa["area_type"].eq(4).all(), "bls_oews_msa.csv must contain MSAs (area_type 4)"
    assert nonmetro["area_type"].eq(6).all()
    log.add(
        step="S3", title="Wrong workbook inside the OEWS metro archive", dataset="bls_oews_msa.csv",
        finding=("oesm24ma.zip holds BOS_M2024_dl.xlsx (nonmetropolitan) and MSA_M2024_dl.xlsx. "
                 "Reading the first .xlsx in the archive returns BOS, which has "
                 f"137 nonmetro areas (area_type 6) instead of {msa['area'].nunique()} metros."),
        action=("fetch.py selects the workbook by name prefix; the MSA file is verified "
                f"here to be all area_type 4 ({len(msa):,} rows), and the nonmetro file is kept "
                "separately as bls_oews_nonmetro.csv."),
        rows_before=len(nonmetro), rows_after=len(msa), affected=len(msa),
        rationale="Every metro chart and the Metro Pay Premium would otherwise describe rural areas.",
    )

    # ---- S6: SOC hierarchy
    levels = {name: df["o_group"].value_counts().to_dict()
              for name, df in [("national", nat), ("msa", msa)]}
    nat_d = nat[nat["o_group"] == "detailed"].copy()
    nat_m = nat[nat["o_group"] == "major"].copy()
    msa_d = msa[msa["o_group"] == "detailed"].copy()
    msa_m = msa[msa["o_group"] == "major"].copy()
    nm_d = nonmetro[nonmetro["o_group"] == "detailed"].copy()
    log.add(
        step="S6", title="SOC hierarchy double counting", dataset="bls_oews_*.csv",
        finding=(f"o_group mixes levels in one table: national {levels['national']}; "
                 f"MSA {levels['msa']}. Summing all rows would count each worker up to 5 times."),
        action=("Split into one table per level (detailed / major). Rankings, spreads, scatters and "
                f"the model use detailed rows only (national {len(nat_d)}, MSA {len(msa_d):,}); "
                "family-level views use major rows only."),
        rows_before=len(nat) + len(msa), rows_after=len(nat_d) + len(msa_d),
        affected=(len(nat) - len(nat_d)) + (len(msa) - len(msa_d)),
        rationale="A 'major' group ranked next to its own member occupations is double counting.",
    )

    # ---- S7: suppressed, top-coded and pay-basis wages
    def pay_flags(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["annual_only"] = df["annual"].eq(True)
        df["hourly_only"] = df["hourly"].eq(True)
        return F.add_oews_spread_features(df)

    nat_d, msa_d, nm_d = pay_flags(nat_d), pay_flags(msa_d), pay_flags(nm_d)
    log.add(
        step="S7", title="Suppressed, top-coded and pay-basis wages", dataset="bls_oews_*.csv",
        finding=(f"National detailed: {int(nat_d['annual_only'].sum())} annual-only occupations "
                 "(teachers, legislators: hourly columns NaN by design), "
                 f"{int(nat_d['hourly_only'].sum())} hourly-only (actors, musicians: annual NaN), "
                 f"{int(nat_d['p90_topcoded'].sum())} with a top-coded 90th percentile "
                 f"(>= ${F.OEWS_TOPCODE_ANNUAL:,}/yr, e.g. Chief Executives). "
                 f"MSA detailed: {int(msa_d['tot_emp'].isna().sum()):,} rows without tot_emp/LQ, "
                 f"{int(msa_d['a_median'].isna().sum()):,} without a median."),
        action=("Use annual columns for cross-occupation comparisons; exclude hourly-only jobs from "
                "annual rankings; flag top-coded p90 (p90_topcoded) and draw it at the ceiling with "
                "an open-ended '>=' marker, so its 90/10 ratio is reported as a lower bound; drop "
                "rows with missing inputs only inside the specific chart or model that needs them."),
        rows_before=len(nat_d) + len(msa_d), rows_after=len(nat_d) + len(msa_d),
        affected=int(nat_d["p90_topcoded"].sum() + msa_d["p90_topcoded"].sum()),
        rationale=("A top-coded NaN means 'very high', not 'unknown': imputing the mean or dropping "
                   "it would understate exactly the top-heavy pay the story measures."),
    )

    # ---- S8 (MSA part): territories + employment floor for LQ scatter plots
    n_before = len(msa_d)
    terr = ~msa_d["prim_state"].isin(C.STATE_ABBR.values())
    n_terr_areas = msa_d.loc[terr, "area"].nunique()
    msa_d = msa_d[~terr].copy()
    msa_d["meets_emp_floor"] = msa_d["tot_emp"] >= C.MIN_MSA_EMP
    lq_all = msa_d["loc_quotient"]
    small = msa_d[~msa_d["meets_emp_floor"] & msa_d["loc_quotient"].notna()]
    noise = small.nlargest(1, "loc_quotient").iloc[0]
    real = msa_d[msa_d["meets_emp_floor"]].nlargest(1, "loc_quotient").iloc[0]
    log.add(
        step="S8b", title="Small-metro noise in location quotients", dataset="bls_oews_msa.csv",
        finding=(f"loc_quotient reaches {lq_all.max():.0f} (99th pct {lq_all.quantile(.99):.1f}); "
                 f"{int((msa_d['tot_emp'] < 500).sum()):,} detailed rows have < 500 workers. Some "
                 f"spikes are small-sample noise ({clean_occ_title(noise['occ_title'])} in {short_msa_name(noise['area_title'])}: "
                 f"{noise['tot_emp']:,.0f} workers, LQ {noise['loc_quotient']:.0f}), but others are "
                 f"genuine clusters ({clean_occ_title(real['occ_title'])} in {short_msa_name(real['area_title'])}: "
                 f"{real['tot_emp']:,.0f} workers, LQ {real['loc_quotient']:.0f}). "
                 f"{n_terr_areas} Puerto Rico metros fall outside the 50 states + DC."),
        action=(f"Dropped territory metros; flagged meets_emp_floor (tot_emp >= {C.MIN_MSA_EMP:,}; "
                f"{int(msa_d['meets_emp_floor'].sum()):,} rows) to remove small-sample spikes; "
                "and plot LQ on a log axis, because LQ is a ratio (0.5x and 2x are symmetric "
                "around 1) and real clusters should stay visible rather than be clipped."),
        rows_before=n_before, rows_after=len(msa_d), affected=n_before - len(msa_d),
        rationale=("A floor alone does not tame the axis: the largest LQs belong to real one-industry "
                   "towns, which are part of the story. Floor + log scale handles both cases."),
    )

    # ---- S9: labels & features
    for df in (nat_d, nat_m, msa_d, msa_m, nm_d):
        df["occ_title_clean"] = df["occ_title"].map(clean_occ_title)
        df["soc_major"] = df["occ_code"].str[:2]
        df["soc_major_name"] = df["soc_major"].map(C.SOC_MAJOR_NAMES)
    for df in (msa_d, msa_m):
        df["msa_short"] = df["area_title"].map(short_msa_name)
        df["state_fips"] = df["prim_state"].map({v: k for k, v in C.STATE_ABBR.items()})
        df["region"] = df["state_fips"].map(C.STATE_REGION)
    msa_d = F.add_metro_pay_premium(msa_d, nat_d)
    return {
        "oews_nat_detailed": nat_d.reset_index(drop=True),
        "oews_nat_major": nat_m.reset_index(drop=True),
        "oews_msa_detailed": msa_d.reset_index(drop=True),
        "oews_msa_major": msa_m.reset_index(drop=True),
        "oews_nonmetro_detailed": nm_d.reset_index(drop=True),
    }


def log_feature_step(log: CleaningLog, ts_wide: pd.DataFrame, qcew: pd.DataFrame,
                     oews: dict[str, pd.DataFrame]) -> None:
    """S9 summary: label cleaning, date handling, engineered features."""
    feats = ["Real_Wage (+6 sector real wages)", "quits_to_layoffs", "YoY % (fill_method=None)",
             "CPI MoM %", "regime", "workers_per_estab", "sector_emp_share", "log_wkly_wage",
             "spread_ratio", "dollar_gap", "pay_skew", "metro_pay_premium_pct"]
    msa = oews["oews_msa_detailed"]
    log.add(
        step="S9", title="Labels, dates and engineered features", dataset="all",
        finding=("Industry labels use underscores; MSA titles are long hyphenated lists "
                 "('San Jose-Sunnyvale-Santa Clara, CA'); SOC titles end in ', All Other'; month "
                 "names sort alphabetically (Apr..Sep) if treated as text."),
        action=("Mapped display names for 19 sectors; regex-shortened MSA names (first city, first "
                "state, with overrides for Winston-Salem etc.); kept dates as datetime64 with "
                "numeric months 1..12; engineered: " + ", ".join(feats) + "."),
        rows_before=len(qcew) + len(msa), rows_after=len(qcew) + len(msa),
        affected=len(feats),
        rationale="Readable labels avoid overlapping text; features turn raw columns into the "
                  "quantities the research questions are actually about.",
    )
