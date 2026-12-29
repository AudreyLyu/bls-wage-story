"""Conclusions: what the three scales add up to, and the limits of the data."""
import dash
from dash import dcc, html

from blsstory import story as S

dash.register_page(__name__, path="/conclusions", name="Conclusions", order=6, title=f"Conclusions · {S.TITLE}")

LIMITS = """\
* **Disclosed data only.** Suppressed QCEW cells (small counties, few employers) are absent, so unweighted
  statistics describe *disclosed* counties; the verification table quantifies how much is missing.
* **Averages within counties.** A county's weekly wage is itself an average; QCEW cannot show inequality
  *within* a county, which is why Act 3 turns to OEWS percentiles.
* **Different reference periods.** QCEW is the 2024 annual average and OEWS is May 2024: close, but not identical.
* **Correlation, not causation.** The clustering premium (Act 3) and the model (Act 4) describe associations;
  high-cost metros pay more partly because living there costs more.
"""

layout = html.Div([
    html.Header(className="act-header", children=[
        html.Div("Conclusions", className="act-number"),
        html.H1(["The average paycheck describes ", html.Span("almost no one", className="grad-text")],
                className="act-title"),
        dcc.Markdown("Three scales, one pattern: whenever we looked behind an average, the answer depended on "
                     "**who** was being averaged.", className="act-lede"),
    ]),
    html.Section(className="conclusion-grid", children=[
        html.Div(className="conclusion", children=[html.Div(f"{i:02d}", className="conclusion-num"),
                                                   html.H3(t, className="conclusion-title"), dcc.Markdown(txt)])
        for i, (t, txt) in enumerate(S.CONCLUSIONS, start=1)
    ]),
    html.Section(className="prose-card", children=[
        html.H2("Limitations", className="section-title"), dcc.Markdown(LIMITS)]),
    html.Nav(className="next-act finale", **{"aria-label": "Where next"}, children=[
        dcc.Markdown("**Explore it yourself.** Every chart has its data table, and the model predicts any county you "
                     "pick.", className="next-act-text"),
        html.Div(className="hero-cta", children=[
            dcc.Link(["Start again ", html.Span("→", className="arr")], href="/", className="btn-primary-g"),
            dcc.Link(["Prediction tool ", html.Span("→", className="arr")], href="/model", className="btn-ghost"),
            dcc.Link(["Data & Methods ", html.Span("→", className="arr")], href="/data", className="btn-ghost"),
        ]),
    ]),
])
