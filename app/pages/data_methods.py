"""Data & Methods: sources, the cleaning log, key decisions."""
import dash
from dash import Input, Output, callback, dcc, html

from blsstory import data
from blsstory import story as S
from components import data_table, next_act, table_payload

dash.register_page(__name__, path="/data", name="Data & Methods", order=5, title=f"Data & Methods · {S.TITLE}")

SOURCES = """\
| Dataset | What it measures | Grain | Used in |
|---|---|---|---|
| `bls_timeseries.csv` | CPI-U (all items, core, food, shelter, energy), CES hourly earnings (all private, nonsupervisory, 5 supersectors), payrolls, unemployment rate, JOLTS openings/hires/quits/layoffs | monthly, 2014–2025, 18 series | Act 1 |
| `bls_qcew_county.csv` | establishments, employment, total payroll, average weekly wage | county × 19 private sectors (+ all industries), 2024 annual | Act 2, model |
| `bls_qcew_official_totals.csv` | BLS's own national (`US000`) and statewide (`XX000`) rows | national / state × sector | check of the county sums (Act 2) |
| `bls_oews_national.csv` | employment and annual/hourly wage percentiles (10th–90th) | U.S. × occupation, May 2024 | Act 3 |
| `bls_oews_msa.csv` | the same plus location quotient | 393 metros × occupation, May 2024 | Act 3 |
| Census `cb_2024_us_county_20m` | county boundaries (incl. Connecticut planning regions) | 3,143 counties | county map |
"""

DECISIONS = """\
**Three decisions worth knowing before you trust any chart**

1. **The first file in the OEWS metro archive is the wrong one.** The archive contains two workbooks, and since
   BLS re-published it in February 2026 the *nonmetropolitan* one comes first. Reading it would give "metro" data for
   137 rural areas. We select the workbook by name and verify `area_type == 4` (step S3).
2. **October 2025 is missing on purpose.** CPI and the household survey were not collected during the funding
   lapse. Nothing is filled: every percent change uses `fill_method=None`, and charts mark the gap (step S1).
3. **Missing OEWS wages have three meanings.** A *suppressed* row is unknown; a *top-coded* percentile is "at
   least $239,200"; a *pay-basis* gap (teachers have no hourly wage, actors no annual wage) is structural. Each
   is handled differently (step S7).

**Engineered features** (step S9): `Real_Wage` and six sector real wages (CPI-deflated, Jan-2019 dollars),
`quits_to_layoffs`, YoY and MoM % changes, `workers_per_estab`, `sector_emp_share`, `spread_ratio` (90/10),
`dollar_gap`, `pay_skew`, and the `Metro Pay Premium` (metro median vs U.S. median for the same occupation).

**Reproduce everything:** `make fetch && make data && make model && make experiments && make test` (31 automated checks), then `make app`.
Notebooks 01–03 show the audit evidence behind every step.
"""

layout = html.Div([
    html.Header(className="act-header", children=[
        html.Div("Methods", className="act-number"),
        html.H1("Data & Methods: what we cleaned, and why", className="act-title"),
        dcc.Markdown("Every cleaning step below was triggered by a problem we **measured** in the raw files "
                     "(notebook 01). The table is written by the pipeline itself as it runs, so it always "
                     "matches the code.", className="act-lede"),
    ]),
    html.Section(className="prose-card", children=[
        html.H2("Sources", className="section-title"), dcc.Markdown(SOURCES)]),
    html.Section(className="prose-card", children=[dcc.Markdown(DECISIONS)]),
    html.Section(className="prose-card", children=[
        html.H2("The cleaning log: 9 documented steps", className="section-title"),
        data_table("log-table", page_size=12),
    ]),
    next_act("data"),
])


@callback(Output("log-table", "data"), Output("log-table", "columns"), Input("log-table", "id"))
def _log(_):
    log = data.cleaning_log()[["step", "title", "dataset", "finding", "action", "rows_before",
                               "rows_after", "affected"]]
    log.columns = ["Step", "Problem", "Dataset", "What we found", "What we did", "Rows before", "Rows after",
                   "Rows/cells affected"]
    return table_payload(log)
