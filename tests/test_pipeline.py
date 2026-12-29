"""
Invariants the cleaned data must satisfy. Run with:  pytest -q   (or: make test)

These encode the cleaning rules and the definitions of both averages, so a later change that
re-introduces a known pitfall (999 rows, mixed o_group levels, filled shutdown gap...) fails loudly.
"""
import numpy as np
import pandas as pd
import pytest

from blsstory import cleaning as CL
from blsstory import concentration as K
from blsstory import config as C
from blsstory.pipeline import load


@pytest.fixture(scope="module")
def qcew():
    return load("qcew_county")


# ----------------------------------------------------------------------------- cleaning
def test_qcew_fips_are_clean_county_codes(qcew):
    fips = qcew["area_fips"]
    assert fips.str.fullmatch(r"\d{5}").all()
    assert not fips.str.contains(r"(?:000|999)$").any()
    assert (fips.str[:2] <= "56").all()
    assert "Total_All_Industries" not in set(qcew["industry_label"])
    assert (qcew[["annual_avg_emplvl", "annual_avg_estabs", "annual_avg_wkly_wage"]] > 0).all().all()


def test_every_county_has_a_name_and_shape(qcew):
    total = load("qcew_county_total")
    assert qcew["county_name"].notna().all() and total["county_name"].notna().all()
    # all 3,143 counties of the 50 states + DC appear in the all-industry table; a few
    # small counties have every private sector suppressed, so they are absent by sector
    assert total["area_fips"].nunique() == 3143
    assert set(qcew["area_fips"]) <= set(total["area_fips"])


def test_oews_tables_hold_one_soc_level():
    for name, level in [("oews_nat_detailed", "detailed"), ("oews_msa_detailed", "detailed"),
                        ("oews_nat_major", "major"), ("oews_msa_major", "major")]:
        assert set(load(name)["o_group"]) == {level}, name


def test_msa_file_is_metros_not_nonmetro():
    msa = load("oews_msa_detailed")
    assert set(msa["area_type"]) == {4}
    assert msa["area"].nunique() > 380
    assert msa["prim_state"].isin(C.STATE_ABBR.values()).all()


def test_shutdown_gap_is_not_filled():
    w = load("ts_wide").set_index("date")
    oct25 = pd.Timestamp(C.SHUTDOWN_GAP_MONTH)
    for col in ["CPI_All_Items", "Unemployment_Rate_Pct", "Real_Wage",
                "CPI_All_Items_yoy", "CPI_All_Items_mom"]:
        assert np.isnan(w.loc[oct25, col]), col
    # payroll-survey series were collected, so they must NOT be missing
    assert w.loc[oct25, "Avg_Hourly_Earnings_Private"] > 0
    # Nov-2025 MoM needs Oct-2025, so it must also stay missing (no silent padding)
    assert np.isnan(w.loc[pd.Timestamp("2025-11-01"), "CPI_All_Items_mom"])


def test_topcoded_p90_is_flagged_not_imputed():
    nat = load("oews_nat_detailed")
    ceo = nat[nat["occ_title"] == "Chief Executives"].iloc[0]
    assert ceo["p90_topcoded"] and np.isnan(ceo["a_pct90"])
    assert ceo["a_pct90_display"] == 239_200


@pytest.mark.parametrize("title,expected", [
    ("San Jose-Sunnyvale-Santa Clara, CA", "San Jose, CA"),
    ("New York-Newark-Jersey City, NY-NJ", "New York, NY"),
    ("Scranton--Wilkes-Barre, PA", "Scranton, PA"),
    ("Winston-Salem, NC", "Winston-Salem, NC"),
    ("Detroit-Warren-Dearborn, MI", "Detroit, MI"),
])
def test_short_msa_name(title, expected):
    assert CL.short_msa_name(title) == expected


# ----------------------------------------------------------------------------- county vs worker averages
def test_weighted_vs_unweighted_matches_two_county_example():
    """County A: 10 workers at $500/wk; County B: 990 workers at $1,500/wk."""
    toy = pd.DataFrame({
        "industry_label": ["Manufacturing", "Manufacturing"],
        "area_fips": ["00001", "00002"],
        "annual_avg_emplvl": [10, 990],
        "annual_avg_wkly_wage": [500, 1500],
        "total_annual_wages": [260_000, 77_220_000],
    })
    row = K.weighted_vs_unweighted(toy).iloc[0]
    assert row["unweighted_median"] == pytest.approx(1_000)
    assert row["weighted_avg"] == pytest.approx(1_490)


def test_reconciliation_parts_add_up_to_official():
    r = load("task3_reconcile_national")
    parts = r["our_emp"] + r["unknown_county_emp"] + r["suppressed_emp"]
    assert np.allclose(parts, r["official_emp"])
    # BLS's published weekly wage equals its own payroll / (52 x employment), to the dollar
    assert (r["official_recomputed"] - r["official_us000_wkly"]).abs().max() < 1
    # our county-built averages land within 6% of the official national figure
    assert r["diff_pct"].abs().max() < 6


def test_gini_bounds():
    assert K.gini(pd.Series([1, 1, 1, 1])) == pytest.approx(0)
    assert 0.7 < K.gini(pd.Series([0.001] * 99 + [100])) <= 1
