"""Act 2 · Place (bls_qcew_county.csv): charts P1–P6 + verification against official totals."""
import dash
from dash import Input, Output, State, callback, dcc, html, no_update

from blsstory import config as C
from blsstory import data
from blsstory import story as S
from blsstory.viz import place as P
from components import (minus, SECTOR_OPTIONS, STATE_OPTIONS, next_act, act_header, chart_card, control, data_table,
                        sector_legend, table_payload)

dash.register_page(__name__, path="/place", name="2 · Place", order=2, title=f"Act 2 · Place · {S.TITLE}")

Q = data.table("qcew_county")
TOT = data.table("qcew_county_total")
GAP = data.table("task3_gap")
REC = data.table("task3_reconcile_national")
FOCUS = list(C.FOCUS_SECTORS)

VERIFY_TEXT = """\
Our weighted averages are built **bottom-up from counties**. BLS publishes its own national figure in the
`US000` row of the same files, so we can check our work against an independent source. Employment reconciles
exactly in three parts:

**official U.S. total = our cleaned counties + "unknown county" (`XX999`) rows we dropped + counties BLS suppressed**

* Every sector lands within **−5.7% to +3.5%** of the official figure (all industries: −1.9%).
* Suppressed counties are the obvious suspect, but **unknown-county rows are often the bigger
  part**. For all industries combined, nothing is suppressed, and the entire gap is **5.5 million workers** that
  states could not place in a county, who earn about $2,200 a week. Leaving them out pulls our average down.
* The direction of each error matches the pay of the missing workers: Wholesale's unknown-county workers earn
  about $3,030 a week (we are 5.7% low); Mining's suppressed counties pay less than its disclosed ones (we are 3.5% high).
* At the state level, 955 state-sector pairs have a median difference of −0.45%; large errors occur only where
  coverage is low (see notebook 03).
"""

layout = html.Div([
    act_header("place"),
    sector_legend(),
    chart_card("P2", [
        control("Sectors", dcc.Dropdown(id="P2-sectors", options=SECTOR_OPTIONS, value=FOCUS, multi=True),
                "100%"),
    ]),
    chart_card("P3", [
        control("Sort sectors by", dcc.RadioItems(id="P3-sort", value="gap_pct", inline=True, options=[
            {"label": "Gap (%)", "value": "gap_pct"},
            {"label": "Typical worker's pay", "value": "weighted_avg"},
            {"label": "Typical county's pay", "value": "unweighted_median"}])),
    ]),
    chart_card("P4", [
        control("Sectors (the all-industry baseline is always shown)",
                dcc.Dropdown(id="P4-sectors", options=SECTOR_OPTIONS, value=FOCUS, multi=True), "100%"),
    ]),
    html.Div(className="explore-section", children=[  # sticky filters stay within this section
        html.Div(className="explore-sentinel", **{"aria-hidden": "true"}),  # motion.js: compact the bar once stuck
        html.Section(className="explore-bar", children=[
            html.H2("Explore one sector and one state", className="section-title"),
            html.P("These filters drive the next three charts. Tip: click a state in the scatter plot to select it.",
                   className="explore-note"),
            html.Div(className="controls", children=[
                control("Sector", dcc.Dropdown(id="place-sector", options=SECTOR_OPTIONS,
                                               value="Information_Tech_Media", clearable=False), "320px"),
                control("State", dcc.Dropdown(id="place-state", options=STATE_OPTIONS, value=C.DEFAULT_STATE,
                                              clearable=False), "240px"),
            ]),
        ]),
        chart_card("P1", [
            control("Map extent", dcc.RadioItems(id="P1-scope", value="us", inline=True, options=[
                {"label": "Whole U.S.", "value": "us"}, {"label": "Selected state", "value": "state"}])),
        ]),
        chart_card("P6"),
        chart_card("P5"),
    ]),
    html.Section(className="chart-card", id="card-verify", children=[
        html.Div(className="chart-meta", children=[html.Span("Verification table", className="chart-type"),
                                                   html.Span("Check", className="chart-rq")]),
        html.H3("Our county-built averages match BLS's official national figures within a few percent",
                className="chart-headline"),
        dcc.Markdown(VERIFY_TEXT, className="chart-insight"),
        data_table("verify-table", page_size=20),
        html.P("Source: U.S. Bureau of Labor Statistics · QCEW 2024 annual, county rows vs the US000 national row "
               "(agglvl 14 / own 5 for private sectors; agglvl 10 / own 0 for all industries).",
               className="chart-source"),
    ]),
    next_act("place"),
])


def _out(chart, reading):
    data_, cols = table_payload(chart.table)
    return chart.fig, minus(reading), data_, cols


@callback(Output("P2-graph", "figure"), Output("P2-reading", "children"),
          Output("P2-table", "data"), Output("P2-table", "columns"), Input("P2-sectors", "value"))
def _p2(sectors):
    sectors = sectors or FOCUS
    ch = P.violin_weighted(Q, GAP, sectors)
    g = GAP.set_index("industry_label").loc[sectors]
    top = g["gap_pct"].idxmax()
    reading = (f"Largest gap among the selected sectors: {C.SECTOR_NAMES[top]}, typical worker "
               f"${g.loc[top, 'weighted_avg']:,.0f} vs typical county ${g.loc[top, 'unweighted_median']:,.0f} "
               f"({g.loc[top, 'gap_pct']:+.0f}%).")
    return _out(ch, reading)


@callback(Output("P3-graph", "figure"), Output("P3-reading", "children"),
          Output("P3-table", "data"), Output("P3-table", "columns"), Input("P3-sort", "value"))
def _p3(sort_by):
    ch = P.dumbbell_gap(GAP, sort_by)
    g = GAP[GAP["industry_label"] != "Total_All_Industries"]
    rk = g.set_index("industry_label")[sort_by].rank(ascending=False).astype(int)
    reading = (f"Sorted by {P.SORTS[sort_by]}: Tech ranks #{rk['Information_Tech_Media']}, Finance "
               f"#{rk['Finance_Insurance']}, Mining #{rk['Mining_Oil_Gas']}, Manufacturing #{rk['Manufacturing']}, "
               f"Hospitality & Food #{rk['Accommodation_Food_Services']} of 19 private sectors.")
    return _out(ch, reading)


@callback(Output("P4-graph", "figure"), Output("P4-reading", "children"),
          Output("P4-table", "data"), Output("P4-table", "columns"), Input("P4-sectors", "value"))
def _p4(sectors):
    ch = P.concentration_curve(Q, TOT, sectors or FOCUS)
    t = ch.table.set_index("Sector").drop(index="All industries (baseline)")
    first = t.index[0]
    reading = (f"Most concentrated of those shown: {first}, where {t.loc[first, 'Counties paying half of payroll']} "
               f"counties pay half of the payroll (largest: {t.loc[first, 'Largest county']}, "
               f"{t.loc[first, 'Largest county share (%)']:.0f}%). All industries need 69.")
    return _out(ch, reading)


@callback(Output("P1-graph", "figure"), Output("P1-reading", "children"),
          Output("P1-table", "data"), Output("P1-table", "columns"),
          Input("place-sector", "value"), Input("place-state", "value"), Input("P1-scope", "value"))
def _p1(sector, state, scope):
    ch = P.county_map(Q, data.counties_geojson(), sector, state if scope == "state" else None)
    d = Q[Q["industry_label"] == sector]
    total_counties = TOT["area_fips"].nunique() if scope == "us" else int((TOT["state_fips"] == state).sum())
    shown = len(d) if scope == "us" else int((d["state_fips"] == state).sum())
    top = ch.table.iloc[0] if len(ch.table) else None
    where = "the U.S." if scope == "us" else C.STATE_NAME[state]
    reading = (f"{C.SECTOR_NAMES[sector]} in {where}: {shown:,} of {total_counties:,} counties have published "
               f"data" + (f"; highest-paying: {top['County']} (${top['Avg weekly wage ($)']:,.0f}/week)." if top is not None else "."))
    return _out(ch, reading)


@callback(Output("P6-graph", "figure"), Output("P6-reading", "children"),
          Output("P6-table", "data"), Output("P6-table", "columns"),
          Input("place-sector", "value"), Input("place-state", "value"))
def _p6(sector, state):
    ch = P.state_scatter(Q, sector, state)
    t = ch.table.set_index("state")
    ab = C.STATE_ABBR[state]
    above = int((t["gap_pct"] > 0).sum())
    reading = (f"{C.SECTOR_NAMES[sector]}: {above} of {len(t)} states have a positive gap. "
               + (f"{C.STATE_NAME[state]}: typical county ${t.loc[ab, 'unweighted_median']:,.0f}, typical worker "
                  f"${t.loc[ab, 'weighted_avg']:,.0f} ({t.loc[ab, 'gap_pct']:+.0f}%)." if ab in t.index
                  else f"{C.STATE_NAME[state]} has no published counties for this sector."))
    return _out(ch, reading)


@callback(Output("P5-graph", "figure"), Output("P5-reading", "children"),
          Output("P5-table", "data"), Output("P5-table", "columns"),
          Input("place-sector", "value"), Input("place-state", "value"))
def _p5(sector, state):
    ch = P.state_histogram(Q, sector, state)
    d = Q[Q["industry_label"] == sector]
    st, us = d[d["state_fips"] == state], d[d["state_fips"] != state]
    reading = (f"{C.SECTOR_NAMES[sector]}: median county in {C.STATE_NAME[state]} pays "
               f"${st['annual_avg_wkly_wage'].median():,.0f}/week ({len(st)} counties) vs "
               f"${us['annual_avg_wkly_wage'].median():,.0f} in the rest of the U.S." if len(st)
               else f"No published {C.SECTOR_NAMES[sector]} counties in {C.STATE_NAME[state]}.")
    return _out(ch, reading)


@callback(Output("place-state", "value"), Input("P6-graph", "clickData"), State("place-state", "value"),
          prevent_initial_call=True)
def _click_state(click, current):
    try:
        name = click["points"][0]["customdata"][0]
    except (TypeError, KeyError, IndexError):
        return no_update
    fips = {v: k for k, v in C.STATE_NAME.items()}.get(name)
    return fips if fips and fips != current else no_update


@callback(Output("verify-table", "data"), Output("verify-table", "columns"), Input("verify-table", "id"))
def _verify(_):
    return table_payload(P.verification_table(REC))
