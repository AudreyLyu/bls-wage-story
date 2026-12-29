"""Overview: animated hero (thesis + a live chart of the core finding), headline numbers, research questions."""
import dash
from dash import Input, Output, callback, dcc, html

from blsstory import config as C
from blsstory import data
from blsstory import story as S
from blsstory.viz import place as P
from blsstory.viz import theme as T
from components import GRAPH_CONFIG, sector_legend, stat_tile

dash.register_page(__name__, path="/", name="Overview", order=0, title=f"{S.TITLE} · Overview")

Q, GAP = data.table("qcew_county"), data.table("task3_gap")

ACT_LINKS = [("/time", "01", "Time", "2015–2025 monthly: wages vs prices, who gained, the quitting wave"),
             ("/place", "02", "Place", "3,143 counties: the typical county vs the typical worker"),
             ("/position", "03", "Position", "826 occupations, 387 metros: pay ladders and clustering premiums"),
             ("/model", "04", "Prediction", "Five models tested on 626 unseen counties; predict any county live")]

HERO_SECTORS = dcc.RadioItems(
    id="hero-sector", value="Information_Tech_Media", inline=True, className="seg-group", labelClassName="seg",
    options=[{"label": html.Span([html.Span(className="dot", style={"backgroundColor": T.SECTOR_COLORS[k]}), m["short"]]),
              "value": k} for k, m in C.FOCUS_SECTORS.items()])

title_words = S.TITLE.rsplit(" ", 1)  # "Behind the" + "Average" (gradient)

layout = html.Div([
    html.Header(className="hero", children=[
        html.Div(className="aurora", **{"aria-hidden": "true"},
                 children=[html.Span(className=c) for c in ("a1", "a2", "a3", "a4")]),
        html.Div(className="hero-grid", children=[
            html.Div([
                html.Span([html.Span(className="pulse"), "A BLS data story · 2014–2025"], className="hero-kicker"),
                html.H1([title_words[0] + " ", html.Span(title_words[1], className="grad-text")], className="hero-title"),
                html.P(S.SUBTITLE, className="hero-sub"),
                dcc.Markdown(S.THESIS, className="hero-thesis"),
                html.Div(className="hero-cta", children=[
                    dcc.Link(["Start the story ", html.Span("→", className="arr")], href="/time",
                             className="btn-primary-g"),
                    dcc.Link(["Try the prediction tool ", html.Span("→", className="arr")], href="/model",
                             className="btn-ghost"),
                ]),
                html.P(S.BYLINE, className="hero-byline"),
            ]),
            html.Div(className="hero-figure", children=[
                html.Div("One county, one vote vs one worker, one vote", className="hero-figure-title"),
                html.P(id="H0-reading", className="hero-figure-note"),
                HERO_SECTORS,
                html.Div(role="figure", **{"aria-label": "Strip chart: every county's average weekly wage in the "
                                                         "selected sector, with the typical county and typical "
                                                         "worker marked."},
                         children=dcc.Graph(id="H0-graph", config={**GRAPH_CONFIG, "displayModeBar": False},
                                            className="chart-graph", animate=True,  # Plotly.animate: dots glide
                                            animation_options={"frame": {"redraw": True},
                                                               "transition": {"duration": 750,
                                                                              "easing": "cubic-in-out"}})),
            ]),
        ]),
        html.Div(className="scroll-cue", children=[html.Span(className="chev"), "Four numbers behind the average"]),
    ]),
    html.Section(className="stat-row", children=[stat_tile(*s) for s in S.HERO_STATS],
                 **{"aria-label": "Headline numbers"}),
    html.Section(className="act-links", children=[
        dcc.Link(href=href, className="act-link", children=[
            html.Div(num, className="act-link-num"), html.Span("→", className="act-link-go"),
            html.Div(f"Act {int(num)} · {title}", className="act-link-title"),
            html.Div(desc, className="act-link-desc")])
        for href, num, title, desc in ACT_LINKS
    ]),
    html.Section(className="prose-card", children=[
        dcc.Markdown(S.FOCUS_NOTE),
        sector_legend(),
    ]),
    html.Section(className="prose-card", children=[
        html.H2("Research questions", className="section-title"),
        html.Div(className="rq-list", children=[
            html.Div(className="rq", children=[
                html.Div([html.Span(rid, className="rq-id"), html.Span(scale, className="rq-scale")],
                         className="rq-head"),
                dcc.Markdown(q, className="rq-q"),
                html.Div(f"Data: {ds}", className="rq-data"),
            ]) for rid, scale, q, ds in S.RESEARCH_QUESTIONS
        ]),
    ]),
    html.Section(className="prose-card how-to", children=[
        html.H2("How to read this app", className="section-title"),
        dcc.Markdown(
            "* Every chart's **headline states its finding**; the line under it says exactly what is plotted, in which units.\n"
            "* **Controls** sit above the chart they change. The **live reading** under each chart updates with your "
            "selection, and charts animate between states so you can follow what moved.\n"
            "* **What this shows** explains the default view; **Show data table** opens the numbers behind every chart.\n"
            "* Colors follow the sector, never its rank, and were validated for color-vision deficiency. "
            "Gray means context.\n"
            "* Cleaning decisions, the Oct-2025 data gap and the check against official BLS totals are documented "
            "under **Data & Methods**."),
    ]),
])


@callback(Output("H0-graph", "figure"), Output("H0-reading", "children"), Input("hero-sector", "value"))
def _h0(sector):
    ch = P.hero_strip(Q, GAP, sector or "Information_Tech_Media")
    a = ch.table.attrs
    reading = (f"Each dot is one of {a['n']:,} counties with published {C.FOCUS_SECTORS[sector]['short']} data "
               f"(dot area = workers). Its typical county pays ${a['median']:,.0f} a week; its typical worker "
               f"earns ${a['weighted']:,.0f} ({a['gap']:+.0f}%).")
    return ch.fig, reading
