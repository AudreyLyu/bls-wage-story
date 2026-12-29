"""
"Typical county" vs "typical worker", verified against official BLS totals,
plus payroll-concentration measures (Lorenz curve, Gini, top-county shares).

Definitions (per industry, over the counties that remain after cleaning):
    unweighted median  = median of annual_avg_wkly_wage across counties       (1 county = 1 vote)
    weighted average   = sum(total_annual_wages) / (52 * sum(annual_avg_emplvl))  (1 worker = 1 vote)

Because total_annual_wages already scales with headcount, the weighted figure is what the
average worker in that industry earns; the unweighted median is what a typical *place* pays.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

WEEKS = 52


def _weighted_wkly(df: pd.DataFrame) -> float:
    return df["total_annual_wages"].sum() / (WEEKS * df["annual_avg_emplvl"].sum())


# ============================================================================ national gap
def weighted_vs_unweighted(qcew: pd.DataFrame, county_total: pd.DataFrame | None = None
                           ) -> pd.DataFrame:
    """One row per industry: unweighted county median/mean vs employment-weighted average."""
    frames = [qcew]
    if county_total is not None:
        frames.append(county_total.assign(sector=C.SECTOR_NAMES["Total_All_Industries"]))
    df = pd.concat(frames, ignore_index=True)

    rows = []
    for label, g in df.groupby("industry_label", sort=False):
        weighted = _weighted_wkly(g)
        med = g["annual_avg_wkly_wage"].median()
        rows.append({
            "industry_label": label,
            "sector": C.SECTOR_NAMES[label],
            "is_focus": label in C.FOCUS_SECTORS,
            "n_counties": g["area_fips"].nunique(),
            "employment": g["annual_avg_emplvl"].sum(),
            "unweighted_median": med,
            "unweighted_mean": g["annual_avg_wkly_wage"].mean(),
            "q25": g["annual_avg_wkly_wage"].quantile(.25),
            "q75": g["annual_avg_wkly_wage"].quantile(.75),
            "weighted_avg": weighted,
            "gap_dollars": weighted - med,
            "gap_pct": 100 * (weighted - med) / med,
        })
    out = pd.DataFrame(rows).sort_values("gap_pct", ascending=False).reset_index(drop=True)
    out["gap_rank"] = np.arange(1, len(out) + 1)
    return out


def state_weighted_vs_unweighted(qcew: pd.DataFrame, industry_label: str) -> pd.DataFrame:
    """One row per state for one industry (for the 50-state y = x scatter)."""
    g = qcew[qcew["industry_label"] == industry_label]
    out = g.groupby(["state_fips", "state", "state_name", "region"]).apply(
        lambda s: pd.Series({
            "n_counties": s["area_fips"].nunique(),
            "employment": s["annual_avg_emplvl"].sum(),
            "unweighted_median": s["annual_avg_wkly_wage"].median(),
            "weighted_avg": _weighted_wkly(s),
        }),
        include_groups=False,
    ).reset_index()
    out["gap_pct"] = 100 * (out["weighted_avg"] - out["unweighted_median"]) / out["unweighted_median"]
    return out


# ============================================================================ verification
def reconcile_with_official(qcew: pd.DataFrame, county_total: pd.DataFrame,
                            raw_qcew: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    """
    Compare our county-summed figures with BLS's own national row (area_fips "US000").

    US000 = (our cleaned counties) + (XX999 'unknown county' rows we dropped)
            + (counties BLS suppressed, disclosure_code 'N', never in our file)
    The last term is computed as the residual, so the three parts add up exactly.
    """
    raw = raw_qcew.copy()
    raw = raw[raw["area_fips"].str[:2] <= "56"]  # US000 covers the 50 states + DC
    unknown = raw[raw["area_fips"].str.endswith("999")]
    nat = official[official["geo_level"] == "national"]
    nat = nat[((nat["agglvl_code"] == 14) & (nat["own_code"] == 5))
              | ((nat["agglvl_code"] == 10) & (nat["own_code"] == 0))]

    ours_all = pd.concat([qcew, county_total], ignore_index=True)
    rows = []
    for label, g in ours_all.groupby("industry_label", sort=False):
        off = nat[nat["industry_label"] == label].iloc[0]
        unk = unknown[unknown["industry_label"] == label]
        our_emp, our_wages = g["annual_avg_emplvl"].sum(), g["total_annual_wages"].sum()
        unk_emp, unk_wages = unk["annual_avg_emplvl"].sum(), unk["total_annual_wages"].sum()
        off_emp, off_wages = off["annual_avg_emplvl"], off["total_annual_wages"]
        ours_w = our_wages / (WEEKS * our_emp)
        rows.append({
            "industry_label": label,
            "sector": C.SECTOR_NAMES[label],
            "our_weighted_avg": ours_w,
            "official_us000_wkly": off["annual_avg_wkly_wage"],
            "official_recomputed": off_wages / (WEEKS * off_emp),
            "diff_pct": 100 * (ours_w - off["annual_avg_wkly_wage"]) / off["annual_avg_wkly_wage"],
            "our_emp": our_emp,
            "official_emp": off_emp,
            "coverage_emp_pct": 100 * our_emp / off_emp,
            "unknown_county_emp": unk_emp,
            "suppressed_emp": off_emp - our_emp - unk_emp,
            "unknown_county_wkly": unk_wages / (WEEKS * unk_emp) if unk_emp else np.nan,
            "suppressed_wkly": ((off_wages - our_wages - unk_wages)
                                / (WEEKS * (off_emp - our_emp - unk_emp))
                                if off_emp - our_emp - unk_emp > 0 else np.nan),
        })
    return pd.DataFrame(rows).sort_values("coverage_emp_pct").reset_index(drop=True)


def reconcile_states(qcew: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    """Our state-summed weighted average vs the official statewide XX000 row, per industry."""
    st = official[(official["geo_level"] == "state") & (official["agglvl_code"] == 54)
                  & (official["own_code"] == 5) & (official["disclosure_code"].fillna("") != "N")
                  & official["state"].notna()]
    ours = (qcew.groupby(["industry_label", "state"])
            .agg(wages=("total_annual_wages", "sum"), emp=("annual_avg_emplvl", "sum"))
            .reset_index())
    ours["our_weighted_avg"] = ours["wages"] / (WEEKS * ours["emp"])
    out = ours.merge(
        st[["industry_label", "state", "annual_avg_wkly_wage", "annual_avg_emplvl"]]
        .rename(columns={"annual_avg_wkly_wage": "official_wkly", "annual_avg_emplvl": "official_emp"}),
        on=["industry_label", "state"], how="inner",
    )
    out["sector"] = out["industry_label"].map(C.SECTOR_NAMES)
    out["coverage_emp_pct"] = 100 * out["emp"] / out["official_emp"]
    out["diff_pct"] = 100 * (out["our_weighted_avg"] - out["official_wkly"]) / out["official_wkly"]
    return out


# ============================================================================ concentration
def lorenz_curve(values: pd.Series) -> pd.DataFrame:
    """Cumulative share of counties (poorest first) vs cumulative share of the total."""
    v = np.sort(values.to_numpy(dtype=float))
    cum = np.concatenate([[0.0], np.cumsum(v)]) / v.sum()
    x = np.linspace(0, 1, len(v) + 1)
    return pd.DataFrame({"share_of_counties": x, "share_of_total": cum})


def gini(values: pd.Series) -> float:
    v = np.sort(values.to_numpy(dtype=float))
    n = len(v)
    return float((2 * np.arange(1, n + 1) - n - 1) @ v / (n * v.sum()))


def concentration_table(qcew: pd.DataFrame, county_total: pd.DataFrame) -> pd.DataFrame:
    """Gini of county payroll, top-10-county share, and how few counties hold half the payroll."""
    df = pd.concat([qcew, county_total], ignore_index=True)
    rows = []
    for label, g in df.groupby("industry_label", sort=False):
        pay = g.set_index("county_label")["total_annual_wages"].sort_values(ascending=False)
        share = pay.cumsum() / pay.sum()
        rows.append({
            "industry_label": label,
            "sector": C.SECTOR_NAMES[label],
            "n_counties": len(pay),
            "gini_payroll": gini(pay),
            "top10_share_pct": 100 * pay.iloc[:10].sum() / pay.sum(),
            "counties_for_half": int((share < 0.5).sum() + 1),
            "top_county": pay.index[0],
            "top_county_share_pct": 100 * pay.iloc[0] / pay.sum(),
        })
    return pd.DataFrame(rows).sort_values("gini_payroll", ascending=False).reset_index(drop=True)
