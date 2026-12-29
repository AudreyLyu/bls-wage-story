"""Reusable layout pieces: chart cards, controls, stat tiles, data tables."""
from __future__ import annotations

import re

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
from dash import MATCH, Input, Output, State, callback, dash_table, dcc, html

from blsstory import config as C
from blsstory import story as S
from blsstory.viz import theme as T

GRAPH_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}

# Focus sectors first (in story order), then the other 14 alphabetically
def _dot_label(text: str, color: str) -> html.Span:
    return html.Span([html.Span(className="opt-dot", style={"backgroundColor": color}), text], className="opt")


SECTOR_OPTIONS = [{"label": _dot_label(m["short"], T.SECTOR_COLORS[k]), "value": k, "search": m["short"]}
                  for k, m in C.FOCUS_SECTORS.items()] + [
    {"label": _dot_label(v, T.MUTED_LIGHT), "value": k, "search": v}
    for k, v in sorted(C.SECTOR_NAMES.items(), key=lambda kv: kv[1])
    if k not in C.FOCUS_SECTORS and k != "Total_All_Industries"]
STATE_OPTIONS = [{"label": name, "value": fips} for fips, name in sorted(C.STATE_NAME.items(), key=lambda kv: kv[1])]


def minus(text):
    """Typographic minus for negative numbers in reading lines ("-5.1%" -> "−5.1%"; hyphenated words untouched)."""
    return re.sub(r"(?<![\w])-(?=[\d$])", "\u2212", text) if isinstance(text, str) else text


def control(label: str, component, width: str | None = None) -> html.Div:
    if isinstance(component, dcc.RadioItems):  # render radio groups as segmented pills (CSS: .seg)
        component.labelClassName = "seg"
        component.className = ((getattr(component, "className", None) or "") + " seg-group").strip()
    return html.Div([html.Label(label, htmlFor=component.id, className="control-label"), component],
                    className="control", style={"minWidth": width} if width else None)


# Charts whose trace count is stable across control changes: Dash then updates them with Plotly.animate, so marks
# glide to their new positions (Dash falls back to Plotly.react whenever the number of traces changes).
ANIMATED = {"A5", "P3", "P5", "P6", "O1", "O2", "M2"}  # verified to tween; others redraw cleanly
ANIMATION = {"frame": {"redraw": True}, "transition": {"duration": 650, "easing": "cubic-in-out"}}

LOADING = dict(type="dot", color=T.ACCENT, delay_show=350,  # keep the old chart visible, softly blurred
               overlay_style={"visibility": "visible", "opacity": 0.55, "filter": "blur(1.5px)"})


def chart_card(cid: str, controls: list | None = None) -> html.Section:
    meta = S.CHARTS[cid]
    return html.Section(id=f"card-{cid}", className="chart-card", children=[
        html.Div(className="chart-meta", children=[
            html.Span(meta["type"], className="chart-type"),
            html.Span(meta["rq"], className="chart-rq"),
        ]),
        html.H3(meta["headline"], className="chart-headline"),
        html.P(meta["subtitle"], className="chart-subtitle"),
        html.Div(controls, className="controls") if controls else None,
        html.Div(role="figure", **{"aria-label": f"{meta['type']}: {meta['headline']}. {meta['subtitle']}"},
                 children=dcc.Loading(dcc.Graph(id=f"{cid}-graph", config=GRAPH_CONFIG, className="chart-graph",
                                                animate=cid in ANIMATED, animation_options=ANIMATION),
                                      **LOADING)),
        html.P(id=f"{cid}-reading", className="chart-reading"),
        html.P(T.source_caption(meta["source"]), className="chart-source"),
        html.Div(className="chart-insight", children=[
            html.H4("What this shows", className="insight-title"),
            dcc.Markdown(meta["insight"]),
        ]),
        html.Button("Show data table", id={"type": "data-toggle", "cid": cid}, n_clicks=0,
                    className="data-toggle", **{"aria-expanded": "false"}),
        dbc.Collapse(id={"type": "data-collapse", "cid": cid}, is_open=False, children=[
            data_table(f"{cid}-table"),
        ]),
    ])


def data_table(tid: str, page_size: int = 12) -> dash_table.DataTable:
    return dash_table.DataTable(
        id=tid, page_size=page_size, sort_action="native", filter_action="native",
        filter_options={"case": "insensitive", "placeholder_text": "Filter…"},
        style_table={"overflowX": "auto"}, style_as_list_view=True,
        style_header={"fontWeight": 650, "backgroundColor": "#f4f3fb", "color": T.INK,
                      "borderBottom": f"1px solid {T.AXIS}", "whiteSpace": "normal", "height": "auto"},
        style_cell={"fontFamily": T.FONT_FAMILY, "fontSize": 13, "padding": "6px 10px", "color": T.INK,
                    "textAlign": "left", "whiteSpace": "normal", "height": "auto", "maxWidth": 360,
                    "fontVariantNumeric": "tabular-nums"},
        style_cell_conditional=[{"if": {"column_type": "numeric"}, "textAlign": "right"}],
    )


def table_payload(df: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """DataFrame -> (records, column specs) with dates as YYYY-MM and readable numbers."""
    from dash.dash_table.Format import Format, Group, Scheme
    df = df.copy()
    cols = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            df[c] = s.dt.strftime("%Y-%m")
            cols.append({"name": str(c), "id": str(c)})
        elif pd.api.types.is_bool_dtype(s):
            df[c] = s.map({True: "yes", False: "no"})
            cols.append({"name": str(c), "id": str(c)})
        elif pd.api.types.is_numeric_dtype(s):
            ints = np.allclose(s.dropna() % 1, 0) if s.notna().any() else True
            big = s.abs().median() >= 100 if s.notna().any() else False
            prec = 0 if ints or big else (1 if any(t in str(c) for t in ("%", "pct", "share", "Change", "gap")) else 2)
            fmt = Format(group=Group.yes, precision=prec, scheme=Scheme.fixed)
            cols.append({"name": str(c), "id": str(c), "type": "numeric", "format": fmt})
        else:
            cols.append({"name": str(c), "id": str(c)})
    df.columns = [str(c) for c in df.columns]
    return df.replace({np.nan: None}).to_dict("records"), cols


def stat_tile(value: str, label: str, note: str) -> html.Div:
    return html.Div(className="stat-tile", children=[
        html.Div(value, className="stat-value" + (" long" if len(value) > 9 else "")),
        html.Div(label, className="stat-label"),
        html.Div(note, className="stat-note"),
    ])


STEPS = [("time", "/time", "Time"), ("place", "/place", "Place"), ("position", "/position", "Position"),
         ("model", "/model", "Prediction")]


def act_header(key: str) -> html.Header:
    """Chapter header: stepper across the four acts, a large numeral, title and lede."""
    a = S.ACTS[key]
    cur = [k for k, _, _ in STEPS].index(key)
    stepper = html.Nav(className="act-stepper", **{"aria-label": "Story chapters"}, children=[
        dcc.Link(href=href, className="step " + ("current" if i == cur else "done" if i < cur else ""),
                 title=f"Act {i + 1}: {label}" + (" (you are here)" if i == cur else ""),
                 children=[html.Span(str(i + 1), className="n"), label])
        for i, (_, href, label) in enumerate(STEPS)])
    return html.Header(className="act-header", children=[
        stepper,
        html.Div(className="act-row", children=[
            html.Div(f"{cur + 1:02d}", className="act-numeral", **{"aria-hidden": "true"}),
            html.H1((lambda t: t[:1].upper() + t[1:])(a["title"].split(": ", 1)[-1]), className="act-title"),
        ]),
        dcc.Markdown(a["lede"], className="act-lede"),
    ])


def next_act(key: str) -> html.Nav:
    """Narrative bridge at the end of a page: what we learned, and why the next act follows."""
    href, label, text = S.BRIDGES[key]
    return html.Nav(className="next-act", **{"aria-label": "Next section"}, children=[
        dcc.Markdown(text, className="next-act-text"),
        dcc.Link(f"Next: {label} →", href=href, className="next-act-link"),
    ])


def sector_legend() -> html.Div:
    chips = [html.Span(className="sector-chip", children=[
        html.Span(className="swatch", style={"backgroundColor": T.SECTOR_COLORS[k]}), m["short"]])
        for k, m in C.FOCUS_SECTORS.items()]
    chips.append(html.Span(className="sector-chip", children=[
        html.Span(className="swatch", style={"backgroundColor": T.MUTED}), "Other sectors"]))
    return html.Div(chips, className="sector-legend", **{"aria-label": "Sector color key"})


@callback(
    Output({"type": "data-collapse", "cid": MATCH}, "is_open"),
    Output({"type": "data-toggle", "cid": MATCH}, "children"),
    Output({"type": "data-toggle", "cid": MATCH}, "aria-expanded"),
    Input({"type": "data-toggle", "cid": MATCH}, "n_clicks"),
    State({"type": "data-collapse", "cid": MATCH}, "is_open"),
    prevent_initial_call=True,
)
def _toggle_table(_, is_open):
    now = not is_open
    return now, ("Hide data table" if now else "Show data table"), ("true" if now else "false")
