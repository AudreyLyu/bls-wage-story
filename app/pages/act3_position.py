"""Act 3 · Position (bls_oews_national.csv + bls_oews_msa.csv): charts O1–O2."""
import dash
from dash import Input, Output, callback, dcc, html

from blsstory import config as C
from blsstory import data
from blsstory import story as S
from blsstory.viz import position as O
from components import minus, next_act, act_header, chart_card, control, sector_legend, table_payload

dash.register_page(__name__, path="/position", name="3 · Position", order=3, title=f"Act 3 · Position · {S.TITLE}")

NAT = data.table("oews_nat_detailed")
MSA = data.table("oews_msa_detailed", columns=(  # 12 of 54 columns: 84 MB -> 24 MB in memory
    "area", "area_title", "msa_short", "prim_state", "occ_code", "occ_title_clean", "tot_emp", "loc_quotient",
    "a_median", "a_median_nat", "metro_pay_premium_pct", "meets_emp_floor"))

_focus_soc = {m["soc_major"]: m["short"] for m in C.FOCUS_SECTORS.values()}
FAMILY_OPTIONS = (
    [{"label": f"{C.SOC_MAJOR_NAMES[s]} (staffs {sec})", "value": s} for s, sec in _focus_soc.items()]
    + [{"label": n, "value": s} for s, n in sorted(C.SOC_MAJOR_NAMES.items(), key=lambda kv: kv[1])
       if s not in _focus_soc]
    + [{"label": "All occupations", "value": "all"}])
_occ = (MSA[MSA["meets_emp_floor"]].groupby(["occ_code", "occ_title_clean"]).size()
        .reset_index(name="metros").query("metros >= 5").sort_values("occ_title_clean"))
OCC_OPTIONS = [{"label": f"{t} ({n} metros)", "value": c} for c, t, n in _occ.itertuples(index=False)]
FLOORS = [0, 250, 500, 1000, 2500, 5000]  # evenly spaced on the slider, not linear

layout = html.Div([
    act_header("position"),
    sector_legend(),
    chart_card("O1", [
        control("Occupation family", dcc.Dropdown(id="O1-family", options=FAMILY_OPTIONS, value="15",
                                                  clearable=False), "320px"),
        control("Show the occupations with", dcc.RadioItems(id="O1-sort", value="a_median", inline=True, options=[
            {"label": v[0], "value": k} for k, v in O.RANGE_SORTS.items()])),
        control("How many", dcc.Slider(id="O1-n", min=5, max=30, step=5, value=15,
                                       marks={i: str(i) for i in range(5, 31, 5)},
                                       allow_direct_input=False), "220px"),
    ]),
    chart_card("O2", [
        control("Occupation (try Registered Nurses or Construction Laborers)",
                dcc.Dropdown(id="O2-occ", options=OCC_OPTIONS, value="15-1252", clearable=False), "420px"),
        control("Employment floor (workers in the metro)", dcc.Slider(
            id="O2-floor", min=0, max=len(FLOORS) - 1, step=1, value=FLOORS.index(1000),
            marks={i: f"{f:,}" for i, f in enumerate(FLOORS)}, allow_direct_input=False), "320px"),
        control("Circle metros in", dcc.Dropdown(
            id="O2-state", value="MI", clearable=False,
            options=[{"label": n, "value": C.STATE_ABBR[f]} for f, n in sorted(C.STATE_NAME.items(), key=lambda kv: kv[1])]),
            "200px"),
    ]),
    next_act("position"),
])


@callback(Output("O1-graph", "figure"), Output("O1-reading", "children"),
          Output("O1-table", "data"), Output("O1-table", "columns"),
          Input("O1-family", "value"), Input("O1-sort", "value"), Input("O1-n", "value"))
def _o1(family, sort, n):
    ch = O.pay_ladder(NAT, family, sort, n)
    fam = NAT if family == "all" else NAT[NAT["soc_major"] == family]
    fam = fam[fam["a_pct10"].notna() & ~fam["hourly_only"]]
    name = "All occupations" if family == "all" else C.SOC_MAJOR_NAMES[family]
    reading = (f"{name}: {len(fam)} occupations; median 90/10 ratio {fam['spread_ratio'].median():.2f}× "
               f"(all occupations: {NAT['spread_ratio'].median():.2f}×); {int(fam['p90_topcoded'].sum())} "
               f"with a top-coded 90th percentile.")
    data_, cols = table_payload(ch.table)
    return ch.fig, minus(reading), data_, cols


@callback(Output("O2-graph", "figure"), Output("O2-reading", "children"),
          Output("O2-table", "data"), Output("O2-table", "columns"),
          Input("O2-occ", "value"), Input("O2-floor", "value"), Input("O2-state", "value"))
def _o2(occ, floor_i, state):
    floor = FLOORS[int(floor_i)]
    ch = O.cluster_premium(MSA, occ, floor, state)
    a = ch.table.attrs
    if "r" in a:
        sign = "rises" if a["r"] > 0.1 else ("falls" if a["r"] < -0.1 else "barely changes")
        reading = (f"{a['title']}, {a['n']} metros: pay premium {sign} with concentration (r = {a['r']:.2f}; "
                   f"{a['slope_per_doubling']:+.1f} points per doubling of the location quotient). "
                   f"Across 255 occupations in ≥ 20 metros, the median r is −0.09.")
    else:
        reading = "Not enough metros above this employment floor. Lower the floor to see this occupation."
    data_, cols = table_payload(ch.table)
    return ch.fig, minus(reading), data_, cols
