"""Act 4 · Prediction: model comparison, diagnostics and a live prediction form."""
import dash
import numpy as np
import pandas as pd
from dash import Input, Output, callback, dcc, html

from blsstory import config as C
from blsstory import data, modeling
from blsstory import story as S
from blsstory.viz import model as MV
from components import minus, next_act, SECTOR_OPTIONS, act_header, chart_card, control, table_payload

dash.register_page(__name__, path="/model", name="4 · Model", order=4, title=f"Act 4 · Prediction · {S.TITLE}")

CARD, MODEL = modeling.load_card(), modeling.load_model()
CV = pd.read_csv(C.MODELS_DIR / "cv_results.csv")
TEST = pd.read_csv(C.MODELS_DIR / "test_metrics.csv")
IMP = pd.read_csv(C.MODELS_DIR / "importance.csv")
TE = pd.read_parquet(C.MODELS_DIR / "test_predictions.parquet")
Q, TOT, GAP = data.table("qcew_county"), data.table("qcew_county_total"), data.table("task3_gap")
BEST = CARD["best_key"]

COUNTY_OPTIONS = [{"label": r.county_label, "value": r.area_fips}
                  for r in TOT.sort_values(["state", "county_label"]).itertuples()]
MODEL_OPTIONS = [{"label": n, "value": k} for k, n in modeling.MODEL_NAMES.items()] + [
    {"label": "Baseline: sector × state median", "value": "base_sector_state"}]
SECTOR_FILTER = [{"label": "All sectors", "value": "all"}] + SECTOR_OPTIONS

t = CARD["test"]
SETUP = f"""\
**The question (RQ5).** Given only a county-sector's *structure*, how well can we predict its average weekly
wage? One row = one county × one private sector in QCEW 2024 ({CARD['n_train'] + CARD['n_test']:,} rows,
{CARD['n_train_counties'] + CARD['n_test_counties']:,} counties). Target: **log** weekly wage, because wages
are right-skewed and errors are multiplicative. Errors are reported in log points *and* in dollars.

| Features (7) | Deliberately **excluded** (target leakage) |
|---|---|
| sector, state · log workers per establishment · log sector employment · sector's share of county jobs · log county jobs · log jobs per square mile | `total_annual_wages`, `avg_annual_pay` (the wage itself × a constant) · the county's **all-industry** wage (it contains this sector's own payroll) · outlier flags (computed from the wage) |

**Honest evaluation: the split is by county.** A random row split would put, say, Wayne County's
manufacturing row in the test set while its 15 other sectors stay in training, so the model could learn
Wayne's wage level from the other sectors. We hold out **whole counties** instead ({CARD['n_test_counties']} test counties,
GroupShuffleSplit) and tune with **grouped 5-fold CV** inside the training counties, so the score measures
what we want: accuracy for a county the model has never seen.

**Candidates:** two baselines (sector median; sector × state median), **Ridge regression** (one-hot + scaled
numeric), **Random forest** and **Histogram gradient boosting**, each tuned on a grid. **Selection rule:**
lowest CV RMSE, but prefer the simplest model within one standard error. Result: *{CARD['best_model']}*.
"""

TOOL_NOTE = """\
Pick a real county and a sector. The form fills in that county's actual 2024 workers and establishments
(or the sector's national median if BLS suppressed the cell). Then change the numbers to ask *what if*. The model
is the selected gradient-boosting model, refit on all counties; the 80% interval comes from its out-of-fold
errors for that sector and covered **{:.0f}%** of held-out counties.""".format(100 * CARD["interval"]["test_coverage"])

layout = html.Div([
    act_header("model"),
    html.Section(className="prose-card", children=[html.H2("Problem setup", className="section-title"),
                                                   dcc.Markdown(SETUP)]),
    html.Section(className="stat-row", children=[
        html.Div(className="stat-tile", children=[html.Div(f"{t['r2_log']:.2f}", className="stat-value"),
                                                  html.Div("R² on held-out counties", className="stat-label"),
                                                  html.Div("log weekly wage, 626 unseen counties", className="stat-note")]),
        html.Div(className="stat-tile", children=[html.Div(f"${t['mae_usd']:,.0f}", className="stat-value"),
                                                  html.Div("mean absolute error per week", className="stat-label"),
                                                  html.Div(f"median error {t['median_ape_pct']:.1f}% of the wage",
                                                           className="stat-note")]),
        html.Div(className="stat-tile", children=[html.Div(f"{t['within_20pct']:.0f}%", className="stat-value"),
                                                  html.Div("of predictions within ±20%", className="stat-label"),
                                                  html.Div("vs 62% for the best baseline", className="stat-note")]),
    ]),
    chart_card("M1", [control("Metric", dcc.Dropdown(id="M1-metric", value="rmse_log", clearable=False, options=[
        {"label": v[0], "value": k} for k, v in MV.METRICS.items()]), "420px")]),
    chart_card("M2", [
        control("Model", dcc.Dropdown(id="M2-model", options=MODEL_OPTIONS, value=BEST, clearable=False), "280px"),
        control("Sector", dcc.Dropdown(id="M2-sector", options=SECTOR_FILTER, value="all", clearable=False), "300px"),
    ]),
    chart_card("M3"),
    chart_card("M4", [control("Model", dcc.Dropdown(id="M4-model", options=MODEL_OPTIONS, value=BEST,
                                                    clearable=False), "280px")]),
    html.Section(className="chart-card tool-card", id="card-tool", children=[
        html.Div(className="chart-meta", children=[html.Span("Interactive prediction", className="chart-type"),
                                                   html.Span("RQ5", className="chart-rq")]),
        html.H3("Try it: predict a county's weekly wage", className="chart-headline"),
        dcc.Markdown(TOOL_NOTE, className="chart-subtitle"),
        html.Div(className="controls", children=[
            control("County", dcc.Dropdown(id="T-county", options=COUNTY_OPTIONS, value="26163", clearable=False),
                    "280px"),
            control("Sector", dcc.Dropdown(id="T-sector", options=SECTOR_OPTIONS, value="Manufacturing",
                                           clearable=False), "280px"),
            control("Workers in this sector", dcc.Input(id="T-workers", type="number", min=1, step=1, debounce=True,
                                                        className="num-input")),
            control("Establishments", dcc.Input(id="T-estabs", type="number", min=1, step=1, debounce=True,
                                                className="num-input")),
        ]),
        html.P(id="T-note", className="explore-note"),
        html.Div(id="T-hero", className="tool-hero", **{"aria-live": "polite"}),
        html.Div(className="tool-grid", children=[
            html.Div([html.H4("Prediction vs benchmarks", className="insight-title"),
                      dcc.Graph(id="T-bench", config={"displaylogo": False})]),
            html.Div([html.H4("What if…", className="insight-title"),
                      dcc.RadioItems(id="T-vary", value="wpe", inline=True, className="seg-group", labelClassName="seg", options=[
                          {"label": "workplace size changes", "value": "wpe"},
                          {"label": "county size changes", "value": "county"}]),
                      dcc.Graph(id="T-whatif", config={"displaylogo": False})]),
        ]),
        html.P(f"Source: U.S. Bureau of Labor Statistics · QCEW 2024 annual averages · model: "
               f"{CARD['best_model']} ({', '.join(f'{k.split('__')[1]}={v}' for k, v in CARD['best_params'].items())})",
               className="chart-source"),
    ]),
    next_act("model"),
])


def _out(chart, reading):
    d, c = table_payload(chart.table)
    return chart.fig, minus(reading), d, c


@callback(Output("M1-graph", "figure"), Output("M1-reading", "children"), Output("M1-table", "data"),
          Output("M1-table", "columns"), Input("M1-metric", "value"))
def _m1(metric):
    ch = MV.model_comparison(CV, TEST, BEST, metric)
    tt = TEST.set_index("key")
    lab, fmt, _ = MV.METRICS[metric]
    best, base = tt.loc[BEST, metric], tt.loc["base_sector_state", metric]
    return _out(ch, f"{lab.split(' (')[0]}: {CARD['best_model']} {best:{fmt}} vs the best baseline (sector × state "
                    f"median) {base:{fmt}}. CV and test agree, so the score is not an artifact of one split.")


@callback(Output("M2-graph", "figure"), Output("M2-reading", "children"), Output("M2-table", "data"),
          Output("M2-table", "columns"), Input("M2-model", "value"), Input("M2-sector", "value"))
def _m2(model_key, sector):
    ch = MV.predicted_vs_actual(TE, model_key, sector)
    d = TE if sector == "all" else TE[TE["industry_label"] == sector]
    ape = np.abs(np.exp(d[model_key]) / d["actual_wkly"] - 1)
    name = "all sectors" if sector == "all" else C.SECTOR_NAMES[sector]
    return _out(ch, f"{dict((o['value'], o['label']) for o in MODEL_OPTIONS)[model_key]}, {name}: {len(d):,} held-out "
                    f"rows, median error {100 * np.median(ape):.1f}%, {100 * np.mean(ape <= .2):.0f}% within ±20%.")


@callback(Output("M3-graph", "figure"), Output("M3-reading", "children"), Output("M3-table", "data"),
          Output("M3-table", "columns"), Input("M3-graph", "id"))
def _m3(_):
    ch = MV.importance(IMP)
    return _out(ch, f"Shuffling the sector raises test RMSE by {IMP.iloc[0]['importance']:.3f} log points; the next "
                    f"most important feature ({IMP.iloc[1]['label'].lower()}) adds {IMP.iloc[1]['importance']:.3f}.")


@callback(Output("M4-graph", "figure"), Output("M4-reading", "children"), Output("M4-table", "data"),
          Output("M4-table", "columns"), Input("M4-model", "value"))
def _m4(model_key):
    ch = MV.error_by_sector(TE, model_key)
    tb = ch.table.set_index("Sector")
    return _out(ch, f"Hardest sector to predict: {tb.index[0]} (median error {tb.iloc[0]['median_abs_error_pct']:.0f}%); "
                    f"easiest: {tb.index[-1]} ({tb.iloc[-1]['median_abs_error_pct']:.0f}%).")


@callback(Output("T-workers", "value"), Output("T-estabs", "value"), Output("T-note", "children"),
          Input("T-county", "value"), Input("T-sector", "value"))
def _fill(county, sector):
    row = Q[(Q["area_fips"] == county) & (Q["industry_label"] == sector)]
    label = TOT.loc[TOT["area_fips"] == county, "county_label"].iloc[0]
    if len(row):
        r = row.iloc[0]
        return (int(round(r["annual_avg_emplvl"])), int(round(r["annual_avg_estabs"])),
                f"Filled with {label}'s actual 2024 values for {C.SECTOR_NAMES[sector]} "
                f"(actual average weekly wage ${r['annual_avg_wkly_wage']:,.0f}).")
    s = Q[Q["industry_label"] == sector]
    return (int(s["annual_avg_emplvl"].median()), int(max(1, s["annual_avg_estabs"].median())),
            f"BLS publishes no {C.SECTOR_NAMES[sector]} data for {label} (suppressed or absent): filled with the "
            f"sector's median county instead. The prediction is what a typical such establishment would pay there.")


@callback(Output("T-hero", "children"), Output("T-bench", "figure"), Output("T-whatif", "figure"),
          Input("T-county", "value"), Input("T-sector", "value"), Input("T-workers", "value"),
          Input("T-estabs", "value"), Input("T-vary", "value"))
def _predict(county, sector, workers, estabs, vary):
    c = TOT[TOT["area_fips"] == county].iloc[0]
    workers = max(float(workers or 1), 1.0)
    estabs_in = estabs
    estabs = min(max(float(estabs or 1), 1.0), workers)
    base = dict(industry_label=sector, state=c["state"], workers=workers, estabs=estabs,
                county_total_emp=float(c["annual_avg_emplvl"]), land_sq_mi=float(c["land_sq_mi"]))
    pred = modeling.predict_one(MODEL, CARD, industry_label=sector, state=c["state"], workers=workers, estabs=estabs,
                                county_total_emp=base["county_total_emp"], land_sq_mi=base["land_sq_mi"])
    g = GAP.set_index("industry_label").loc[sector]
    st = Q[(Q["industry_label"] == sector) & (Q["state"] == c["state"])]["annual_avg_wkly_wage"]
    bench = []
    act = Q[(Q["area_fips"] == county) & (Q["industry_label"] == sector)]
    actual = float(act["annual_avg_wkly_wage"].iloc[0]) if len(act) else None
    if actual:
        bench.append(("Actual 2024 wage", actual, "actual"))
    if len(st):
        bench.append((f"Typical {c['state']} county", float(st.median()), "ref"))
    bench += [("Typical U.S. county", float(g["unweighted_median"]), "ref"),
              ("Typical U.S. worker", float(g["weighted_avg"]), "ref")]
    capped = float(estabs_in or 1) > workers
    hero = [html.Div("Predicted average weekly wage", className="stat-label"),
            html.Div(f"${pred['pred']:,.0f}", className="tool-value"),
            html.Div(f"80% interval ${pred['lo']:,.0f}–${pred['hi']:,.0f} · about ${52 * pred['pred']:,.0f} a year · "
                     f"{workers / estabs:,.1f} workers per establishment", className="stat-note")]
    if capped:
        hero.append(html.Div("More establishments than workers is impossible, so establishments were capped at the "
                             "number of workers for this prediction.", className="stat-note"))
    if actual:
        err = f"{100 * (pred['pred'] / actual - 1):+.0f}".replace("-", "−")
        hero.append(html.Div(f"Actual: ${actual:,.0f} ({err}% error"
                             f"{', inside' if pred['lo'] <= actual <= pred['hi'] else ', outside'} the interval). "
                             "In-sample: the final model was refit on every county, including this one; the honest "
                             "held-out accuracy is reported above.", className="stat-note"))
    return hero, MV.benchmark_chart(pred, bench), MV.whatif_curve(MODEL, CARD, base, vary)
