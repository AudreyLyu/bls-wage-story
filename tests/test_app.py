"""
App checks: every page registers, and every callback runs (default view + edge cases) without error and
returns a non-empty figure. Catches broken callbacks before a grader clicks on them.
"""
import sys

import plotly.graph_objects as go
import pytest

from blsstory import config as C

sys.path.insert(0, str(C.PROJECT_ROOT / "app"))


@pytest.fixture(scope="module")
def pages():
    import dash

    import app  # noqa: F401  (instantiates Dash and imports every page)

    assert {p["path"] for p in dash.page_registry.values()} == {
        "/", "/time", "/place", "/position", "/model", "/data", "/conclusions"}
    return {n: sys.modules[f"pages.{n}"] for n in ["home", "act1_time", "act2_place", "act3_position", "model",
                                                   "data_methods"]}


def test_home_hero(pages):
    h = pages["home"]
    for sector in C.FOCUS_SECTORS:
        fig, reading = h._h0(sector)
        _check(fig)
        assert "typical worker" in reading


def _check(out):
    figs = [o for o in (out if isinstance(out, tuple) else (out,)) if isinstance(o, (go.Figure, dict))]
    for f in figs:
        data = f.data if isinstance(f, go.Figure) else f.get("data", [])
        assert len(data) > 0


def test_time_callbacks(pages):
    t = pages["act1_time"]
    last = len(t.MONTHS) - 1
    for args in [("CPI_Shelter", [t.BASE_I, last]), ("CPI_Energy", [0, 71]), ("CPI_Food", [60, 129])]:
        _check(t._a1(*args))
    for args in [(2019, 2025), (2021, 2021), (2025, 2015)]:
        _check(t._a2(*args))
    for m in ["Unemployment_Rate_Pct", "CPI_All_Items_mom", "quits_to_layoffs"]:
        _check(t._a3(m))
    _check(t._a4("level")), _check(t._a4("yoy"))
    _check(t._a5("JOLTS_Layoffs_Discharges_k"))
    fig, reading, _, _ = t._a6(None)
    assert len(fig.frames) > 60 and "Leisure & Hospitality" in reading  # animated race: one frame per month


def test_place_callbacks(pages):
    p = pages["act2_place"]
    _check(p._p2(list(C.FOCUS_SECTORS))), _check(p._p2([]))
    _check(p._p3("unweighted_median"))
    _check(p._p4(["Utilities", "Retail_Trade"]))
    _check(p._p1("Mining_Oil_Gas", "48", "state")), _check(p._p1("Information_Tech_Media", "26", "us"))
    _check(p._p6("Management_of_Companies", "11"))
    p._p5("Mining_Oil_Gas", "11")  # no published counties: must not crash
    assert p._click_state({"points": [{"customdata": ["Texas", 1, 1, 1]}]}, "26") == "48"


def test_position_callbacks(pages):
    o = pages["act3_position"]
    _check(o._o1("15", "a_median", 15)), _check(o._o1("all", "spread_ratio_lower_bound", 30))
    _check(o._o2("15-1252", o.FLOORS.index(1000), "MI"))
    o._o2("51-6064", len(o.FLOORS) - 1, "MI")  # too few metros: friendly message, no crash


def test_model_callbacks(pages):
    m = pages["model"]
    for metric in ["rmse_log", "mae_usd", "within_20pct"]:
        _check(m._m1(metric))
    _check(m._m2("hgb", "all")), _check(m._m2("base_sector_state", "Information_Tech_Media"))
    _check(m._m3(None)), _check(m._m4("rf"))
    workers, estabs, note = m._fill("26163", "Manufacturing")
    assert workers > 0 and estabs > 0 and "actual" in note
    hero, bench, whatif = m._predict("26163", "Manufacturing", workers, estabs, "wpe")
    _check(bench), _check(whatif)
    m._predict("06085", "Information_Tech_Media", 10, 500, "county")  # more establishments than workers
