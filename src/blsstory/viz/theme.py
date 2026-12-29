"""
One visual system for every chart (app, notebooks, report figures).

Edit the STYLE SETTINGS block to restyle everything. The categorical colors are not
hand-picked: they were validated with the dataviz skill's validator
(scripts/validate_palette.py, OKLab ΔE, Machado-2009 CVD simulation):

  SECTOR palette  #257de0 #008a17 #ec4647 #00b894 #f2a600, light mode, --pairs all
      lightness band PASS · chroma PASS · CVD worst ΔE 8.3 (target ≥ 8) PASS ·
      normal-vision worst ΔE 17.2 (floor ≥ 15) PASS · contrast: aqua 2.54, yellow 2.05
      < 3:1 → relief required, so every chart ships direct labels or a data-table view.
  It FAILS in dark mode, so the app is light-only by design.
  The three leftover hues (violet/orange/magenta) fail the normal-vision floor as a set
  (14.0), so non-sector charts use EMPHASIS (ink + gray + one violet accent) instead.
"""
from __future__ import annotations

from datetime import date

import plotly.graph_objects as go
import plotly.io as pio

from .. import config as C

# =============================================================================
# STYLE SETTINGS: edit this block to restyle every chart
# =============================================================================
# Sector identity (fixed mapping: color follows the entity on every chart, never its rank)
SECTOR_COLORS = {
    "Information_Tech_Media": "#257de0",       # blue
    "Finance_Insurance": "#008a17",            # green
    "Mining_Oil_Gas": "#ec4647",               # red
    "Manufacturing": "#00b894",                # aqua
    "Accommodation_Food_Services": "#f2a600",  # yellow
}
# Emphasis system for non-sector charts
INK = "#191919"          # primary ink: the series the story is about / text
INK_2 = "#666666"        # secondary ink: axis titles, legends, subtitles, context series
MUTED = "#a3a3a3"        # de-emphasised series (other sectors, comparison groups)
MUTED_LIGHT = "#d4d4d4"  # second de-emphasis step
ACCENT = "#6a4ce2"       # violet: the highlighted non-sector series
SURFACE = "#ffffff"      # chart surface
PLANE = "#f9f9f9"        # page plane behind cards
GRID = "#e7e7e7"         # hairline gridlines
AXIS = "#c2c2c2"         # baseline / axis rules
GAP_BAND = "rgba(25,25,25,0.06)"  # wash for "data not collected" / regime shading

# Sequential (magnitude): one hue, light -> dark (dataviz reference blue ramp)
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# Diverging (polarity): blue <-> red with a neutral gray midpoint, equal steps per arm
DIVERGING = ["#1757ac", "#338ced", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#b3262a"]

FONT_FAMILY = 'Inter, system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
TRANSITION_MS = 600      # animated updates: Plotly.react tweens scatter/bar traces when a control changes
BODY_SIZE = 13
TICK_SIZE = 12
LINE_WIDTH = 2
MARKER_SIZE = 8
CHART_HEIGHT = 440
# =============================================================================
# Helpers: do not edit below this line
# =============================================================================

TODAY = date.today().isoformat()


def sector_color(label: str) -> str:
    """Identity color for a focus sector; every other sector is muted gray."""
    return SECTOR_COLORS.get(label, MUTED)


def soc_color(soc_major: str) -> str:
    """OEWS occupation families inherit the color of the focus sector they staff."""
    for label, meta in C.FOCUS_SECTORS.items():
        if meta["soc_major"] == soc_major:
            return SECTOR_COLORS[label]
    return INK_2


def hex_to_rgba(hex_colour: str, alpha: float) -> str:
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def scale(colors: list[str]) -> list[list]:
    """Evenly spaced Plotly colorscale from a list of hex steps."""
    n = len(colors) - 1
    return [[i / n, c] for i, c in enumerate(colors)]


def _template() -> go.layout.Template:
    axis = dict(
        showgrid=True, gridcolor=GRID, gridwidth=1, zeroline=False,
        showline=True, linecolor=AXIS, linewidth=1, ticks="outside", ticklen=4,
        tickcolor=AXIS, tickfont=dict(size=TICK_SIZE, color=INK_2),
        title=dict(font=dict(size=BODY_SIZE, color=INK_2), standoff=10), automargin=True,
    )
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=FONT_FAMILY, size=BODY_SIZE, color=INK),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        colorway=list(SECTOR_COLORS.values()),
        xaxis={**axis, "showgrid": False},
        yaxis=axis,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=12, color=INK_2), bgcolor="rgba(255,255,255,0)",
                    itemclick="toggleothers", itemdoubleclick="toggle"),
        margin=dict(l=8, r=16, t=40, b=8, pad=2),
        hoverlabel=dict(font=dict(family=FONT_FAMILY, size=12, color=INK), bgcolor=SURFACE,
                        bordercolor=AXIS, align="left"),
        hovermode="closest",
        height=CHART_HEIGHT,
        geo=dict(bgcolor=SURFACE, lakecolor=SURFACE, landcolor="#f2f2f2",
                 subunitcolor=SURFACE, showlakes=False),
        coloraxis=dict(colorbar=dict(outlinewidth=0, thickness=12, len=0.8,
                                     tickfont=dict(size=TICK_SIZE, color=INK_2),
                                     title=dict(font=dict(size=12, color=INK_2)))),
    )
    t.data.scatter = [go.Scatter(line=dict(width=LINE_WIDTH), marker=dict(
        size=MARKER_SIZE, line=dict(width=2, color=SURFACE)))]
    t.data.bar = [go.Bar(marker=dict(line=dict(width=0)))]
    return t


pio.templates["blsstory"] = _template()
pio.templates.default = "blsstory"


def source_caption(detail: str = "") -> str:
    """Text of the required source caption (+ the chart-created date stamp)."""
    extra = f" · {detail}" if detail else ""
    return f"{C.SOURCE_CAPTION}{extra} · Chart created {TODAY}"


def add_source(fig: go.Figure, detail: str = "") -> go.Figure:
    """
    Static-export version of the caption (report and notebook images). In the app the
    caption is HTML under each chart instead, where it can never collide with axis labels.

    The caption sits below the tick labels AND the x-axis title (if any), and the bottom margin
    is fixed large enough that automargin never moves the plot under it.
    """
    has_xtitle = any(fig.layout[k].title.text for k in fig.layout if k.startswith("xaxis"))
    is_geo = any(tr.type == "choropleth" for tr in fig.data)
    offset = 16 if is_geo else (74 if has_xtitle else 44)
    text = source_caption(detail)
    max_chars = int((fig.layout.width or 900) / 8.5)  # conservative: the caption starts at the plot edge, not the figure edge
    lines = 1
    if len(text) > max_chars:  # wrap before the date stamp, then at the last ' · ' that fits
        head, _, stamp = text.rpartition(" · Chart created ")
        if len(head) > max_chars:
            cut = head.rfind(" · ", 0, max_chars)
            cut = cut if cut > 0 else head.rfind(" ", 0, max_chars)
            head = head[:cut] + "<br>" + head[cut + 3 if head[cut:cut + 3] == " · " else cut + 1:]
            lines += 1
        text = head + "<br>Chart created " + stamp
        lines += 1
    fig.update_layout(margin=dict(b=offset + 10 + 14 * lines))
    fig.add_annotation(text=text, xref="paper", yref="paper", x=0, y=0,
                       xanchor="left", yanchor="top", yshift=-offset, showarrow=False,
                       font=dict(size=11, color=INK_2), align="left")
    return fig


def dollars(v: float, decimals: int = 0) -> str:
    return f"${v:,.{decimals}f}"


def add_gap_band(fig: go.Figure, x0, x1, text: str | None = None, row=None, col=None,
                 text_y: float = 1.0) -> go.Figure:
    """Gray wash marking months where data were not collected (e.g. the Oct-2025 shutdown)."""
    kw = {} if row is None else dict(row=row, col=col)
    fig.add_vrect(x0=x0, x1=x1, fillcolor=GAP_BAND, line_width=0, layer="below", **kw)
    if text:
        fig.add_annotation(x=x0, y=text_y, yref="paper" if row is None else "y domain",
                           text=text, showarrow=False, xanchor="right", yanchor="top",
                           font=dict(size=11, color=INK_2), align="right", **kw)
    return fig


def end_label(fig: go.Figure, x, y, text: str, color: str = INK, xshift: int = 6,
              row=None, col=None) -> None:
    """Direct label at the end of a line: a colored key mark + text in ink (never series color)."""
    kw = {} if row is None else dict(row=row, col=col)
    fig.add_annotation(x=x, y=y, text=f"<span style='color:{color}'>■</span> {text}",
                       showarrow=False, xanchor="left", xshift=xshift,
                       font=dict(size=12, color=INK), **kw)
