"""
Chart-library checks: every story chart builds in its default view with a non-empty table,
uses the validated sector colors, and has narrative text. Run with `make test`.
"""
import plotly.graph_objects as go
import pytest

from blsstory import config as C
from blsstory import story as S
from blsstory.viz import theme as T
from blsstory.viz.export import build_default_charts


@pytest.fixture(scope="module")
def charts():
    return build_default_charts()


def test_every_chart_builds_with_data(charts):
    for cid, ch in charts.items():
        assert isinstance(ch.fig, go.Figure) and len(ch.fig.data) > 0, cid
        assert len(ch.table) > 0, cid


def test_story_covers_every_chart_and_ten_plus_types(charts):
    assert set(charts) == set(S.CHARTS)
    for cid, meta in S.CHARTS.items():
        for key in ("type", "rq", "headline", "subtitle", "insight", "source"):
            assert meta[key], f"{cid}.{key}"
    assert len({m["type"] for m in S.CHARTS.values()}) >= 10


def test_sector_colors_follow_the_entity():
    assert set(T.SECTOR_COLORS) == set(C.FOCUS_SECTORS)
    assert len(set(T.SECTOR_COLORS.values())) == 5
    assert T.sector_color("Utilities") == T.MUTED  # non-focus sectors are gray, never a new hue


def test_no_numeric_category_axes(charts):
    """Regression: numeric-looking category labels ('2022') break annotation placement."""
    for cid, ch in charts.items():
        for ax in ("xaxis", "yaxis"):
            assert getattr(ch.fig.layout, ax).type != "category", f"{cid}.{ax}"


def test_shutdown_gap_is_visible_in_charts(charts):
    a3 = charts["A3"].fig
    na = [tr for tr in a3.data if tr.type == "scatter" and tr.mode == "text"]
    assert na and "n/a" in na[0].text
