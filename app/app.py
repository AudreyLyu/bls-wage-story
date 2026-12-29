"""
Behind the Average: a BLS labor-market data story in Plotly Dash.

    python app/app.py            (or: make app)  ->  http://127.0.0.1:8050
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    import blsstory  # noqa: F401  (installed with `pip install -e .` in development)
except ModuleNotFoundError:  # deployed from the repo without installing the package
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import dash
import dash_bootstrap_components as dbc
from dash import dcc, html

import components  # noqa: F401  (registers shared callbacks, e.g. the data-table toggles)
from blsstory import config as C
from blsstory import story as S

FONTS = ("https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500..800"
         "&family=Inter:wght@400..800&display=swap")  # falls back to system fonts when offline

app = dash.Dash(
    __name__,
    use_pages=True,
    external_stylesheets=[dbc.themes.BOOTSTRAP, FONTS],
    title=f"{S.TITLE} · BLS data story",
    suppress_callback_exceptions=True,
    compress=True,  # gzip responses (flask-compress): the county map drops from ~1.25 MB to a fraction on the wire
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"},
               {"name": "description", "content": "A data story about U.S. pay built on BLS data: why the average "
                                                  "wage describes almost no one."},
               {"name": "theme-color", "content": "#6a4ce2"}],
)
server = app.server  # for gunicorn when deployed
app.index_string = app.index_string.replace("<html>", '<html lang="en">')

NAV = [("Overview", "/"), ("1 · Time", "/time"), ("2 · Place", "/place"), ("3 · Position", "/position"),
       ("4 · Model", "/model"), ("Data & Methods", "/data"), ("Conclusions", "/conclusions")]

navbar = html.Nav(className="topnav", **{"aria-label": "Main"}, children=[
    html.Div(className="topnav-inner", children=[
        dcc.Link(className="brand", href="/", children=[
            html.Img(src=app.get_asset_url("logo.svg"), className="brand-mark", alt=""),
            html.Span(className="brand-text", children=[
                html.Span(S.TITLE, className="brand-title"),
                html.Span(S.SUBTITLE, className="brand-sub"),
            ]),
        ]),
        dbc.Nav([dbc.NavLink(label, href=href, active="exact", className="navlink") for label, href in NAV],
                className="navlinks"),
    ]),
    html.Div(className="scroll-progress", **{"aria-hidden": "true"}),
])

footer = html.Footer(className="footer", children=[
    html.Div(className="footer-rule"),
    html.Div(className="footer-inner", children=[
        html.Div([html.Div(S.TITLE, className="footer-title"), html.P(S.SUBTITLE), html.P(S.BYLINE)]),
        html.Div([html.H4("Data"), html.P([C.SOURCE_CAPTION, " (CPI, CES, CPS, JOLTS, QCEW, OEWS). "
                                           "County boundaries: U.S. Census Bureau, 2024."])]),
        html.Div([html.H4("Built with"), html.P("Python · pandas · scikit-learn · Plotly Dash. Every chart has a "
                                               "data table; colors are validated for color-vision deficiency.")]),
    ]),
])

app.layout = html.Div([
    html.A("Skip to content", href="#main", className="skip-link"),
    navbar, html.Main(dash.page_container, className="page", id="main"), footer,
    html.Button(className="to-top", title="Back to top", **{"aria-label": "Back to top"}),
])

if __name__ == "__main__":
    # debug UI locally by default; set DASH_DEBUG=0 to preview production behavior
    app.run(debug=os.environ.get("DASH_DEBUG", "1") == "1", host="127.0.0.1", port=int(os.environ.get("PORT", 8050)))
