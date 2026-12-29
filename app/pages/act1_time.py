"""Act 1 · Time (bls_timeseries.csv): charts A1–A5."""
import dash
from dash import Input, Output, callback, dcc, html

from blsstory import data
from blsstory import story as S
from blsstory.viz import time as V
from components import minus, next_act, act_header, chart_card, control, sector_legend, table_payload

dash.register_page(__name__, path="/time", name="1 · Time", order=1, title=f"Act 1 · Time · {S.TITLE}")

W = data.ts()
MONTHS = W.loc["2015-01-01":].index
MARKS = {i: str(d.year) for i, d in enumerate(MONTHS) if d.month == 1 and d.year % 2}  # odd years: fits phones
BASE_I = int((MONTHS == "2019-01-01").argmax())
YEARS = [{"label": str(y), "value": y} for y in range(2015, 2026)]

layout = html.Div([
    act_header("time"),
    sector_legend(),
    html.P("Monthly earnings come from CES supersectors, which are broader than the focus sectors: each color marks "
           "the supersector that contains its focus sector (Information ⊃ Tech, Financial Activities ⊃ Finance, "
           "Mining & Logging ⊃ Mining, Leisure & Hospitality ⊃ Hospitality & Food).", className="explore-note"),
    chart_card("A1", [
        control("Compare wages with", dcc.Dropdown(
            id="A1-cat", value="CPI_Shelter", clearable=False, searchable=False,
            options=[{"label": f"{v} prices", "value": k} for k, v in V.CPI_CATEGORIES.items()]), "230px"),
        html.Div(control("Window (both lines rebased to 100 at its first month)", dcc.RangeSlider(
            id="A1-window", min=0, max=len(MONTHS) - 1, step=1, value=[BASE_I, len(MONTHS) - 1],
            marks=MARKS, allowCross=False, pushable=12, updatemode="mouseup",
            allow_direct_input=False, tooltip={"placement": "bottom", "transform": "monthLabel"})), className="control-wide"),
    ]),
    chart_card("A2", [
        control("From year", dcc.Dropdown(id="A2-from", options=YEARS, value=2019, clearable=False), "120px"),
        control("To year", dcc.Dropdown(id="A2-to", options=YEARS, value=2025, clearable=False), "120px"),
    ]),
    chart_card("A6"),
    chart_card("A3", [
        control("Metric", dcc.RadioItems(id="A3-metric", value="Unemployment_Rate_Pct", inline=True,
                                         options=[{"label": c["label"], "value": k}
                                                  for k, c in V.HEATMAP_METRICS.items()])),
    ]),
    chart_card("A4", [
        control("Show", dcc.RadioItems(id="A4-mode", value="level", inline=True, options=[
            {"label": "Levels (millions)", "value": "level"},
            {"label": "Year-over-year change (%)", "value": "yoy"}])),
    ]),
    chart_card("A5", [
        control("Highlight", dcc.RadioItems(id="A5-hl", value="JOLTS_Quits_k", inline=True,
                                            options=[{"label": v, "value": k} for k, v in V.FLOWS.items()])),
    ]),
    next_act("time"),
])


def _out(chart, reading):
    data_, cols = table_payload(chart.table)
    return chart.fig, minus(reading), data_, cols


@callback(Output("A1-graph", "figure"), Output("A1-reading", "children"),
          Output("A1-table", "data"), Output("A1-table", "columns"),
          Input("A1-cat", "value"), Input("A1-window", "value"))
def _a1(cat, window):
    start, end = MONTHS[window[0]], MONTHS[window[1]]
    ch = V.wages_vs_prices(W, cat, start, end)
    sub = W.loc[start:end]
    first = lambda c: sub[c].dropna().iloc[0]
    last = lambda c: sub[c].dropna().iloc[-1]
    e = last("Avg_Hourly_Earnings_Private") / first("Avg_Hourly_Earnings_Private") - 1
    p = last("CPI_All_Items") / first("CPI_All_Items") - 1
    c = last(cat) / first(cat) - 1
    reading = (f"{start:%b %Y} → {end:%b %Y}: hourly earnings {100 * e:+.1f}%, all-items prices "
               f"{100 * p:+.1f}%, {V.CPI_CATEGORIES[cat].lower()} prices {100 * c:+.1f}%. Real pay vs all "
               f"items: {100 * ((1 + e) / (1 + p) - 1):+.1f}%; vs {V.CPI_CATEGORIES[cat].lower()}: "
               f"{100 * ((1 + e) / (1 + c) - 1):+.1f}%.")
    return _out(ch, reading)


@callback(Output("A2-graph", "figure"), Output("A2-reading", "children"),
          Output("A2-table", "data"), Output("A2-table", "columns"),
          Input("A2-from", "value"), Input("A2-to", "value"))
def _a2(y0, y1):
    if y0 == y1:
        y1 = 2025 if y0 != 2025 else 2019
    y0, y1 = min(y0, y1), max(y0, y1)
    ch = V.real_wage_change(W, y0, y1)
    t = ch.table.set_index("Series")["Change (%)"]
    reading = (f"{y0} → {y1}: largest real gain {t.idxmax()} ({t.max():+.1f}%), largest loss or smallest gain "
               f"{t.idxmin()} ({t.min():+.1f}%). All private workers: {t['All private workers']:+.1f}%.")
    return _out(ch, reading)


@callback(Output("A3-graph", "figure"), Output("A3-reading", "children"),
          Output("A3-table", "data"), Output("A3-table", "columns"),
          Input("A3-metric", "value"))
def _a3(metric):
    ch = V.calendar_heatmap(W, metric)
    s = W.loc["2015-01-01":, metric]
    cfg = V.HEATMAP_METRICS[metric]
    u = cfg["unit"]
    reading = (f"{cfg['label']}: highest {s.max():{cfg['fmt']}}{u} ({s.idxmax():%b %Y}), lowest "
               f"{s.min():{cfg['fmt']}}{u} ({s.idxmin():%b %Y}); {int(s.isna().sum())} month(s) not available.")
    return _out(ch, reading)


@callback(Output("A4-graph", "figure"), Output("A4-reading", "children"),
          Output("A4-table", "data"), Output("A4-table", "columns"),
          Input("A4-mode", "value"))
def _a4(mode):
    ch = V.jolts_small_multiples(W, mode)
    q = W.loc["2015-01-01":, "JOLTS_Quits_k"] / 1000
    reading = (f"Quits peaked at {q.max():.1f}M ({q.idxmax():%b %Y}) and were {q.iloc[-1]:.1f}M in "
               f"{q.index[-1]:%b %Y}, vs a 2019 average of {q.loc['2019'].mean():.1f}M.")
    return _out(ch, reading)


@callback(Output("A5-graph", "figure"), Output("A5-reading", "children"),
          Output("A5-table", "data"), Output("A5-table", "columns"),
          Input("A5-hl", "value"))
def _a5(hl):
    ch = V.jolts_annual_bars(W, hl)
    t = ch.table.set_index("Year")[V.FLOWS[hl]]
    reading = (f"{V.FLOWS[hl]}: peak {t.max():.1f}M in {t.idxmax()}, low {t.min():.1f}M in {t.idxmin()}, "
               f"{t.iloc[-1]:.1f}M in {t.index[-1]}.")
    return _out(ch, reading)


@callback(Output("A6-graph", "figure"), Output("A6-reading", "children"),
          Output("A6-table", "data"), Output("A6-table", "columns"), Input("A6-graph", "id"))
def _a6(_):
    ch = V.real_pay_race(W)
    fin = ch.table.attrs["final"].sort_values(ascending=False)
    reading = (f"{ch.table.attrs['last']:%b %Y} vs Jan 2019: " + " · ".join(
        f"{k} {v:+.1f}%".replace("-", "−") for k, v in fin.items()) + ".")
    return _out(ch, reading)
