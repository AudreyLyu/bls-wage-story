"""Act 1 · Time: wages, prices and labor-market churn, 2015–2025 (bls_timeseries.csv)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .. import config as C
from ..features import index_to_window_start
from . import theme as T
from .common import Chart, direct_labels

CPI_CATEGORIES = {
    "CPI_Shelter": "Shelter",
    "CPI_Food": "Food",
    "CPI_Energy": "Energy",
    "CPI_Core_Ex_Food_Energy": "Core (ex food & energy)",
}
GAP_X0, GAP_X1 = "2025-09-16", "2025-10-16"  # half a month either side of Oct 2025
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _gap_in_window(start, end) -> bool:
    return pd.Timestamp(start) <= pd.Timestamp(C.SHUTDOWN_GAP_MONTH) <= pd.Timestamp(end)


# ----------------------------------------------------------------------------- A1
def wages_vs_prices(w: pd.DataFrame, category: str = "CPI_Shelter",
                    start: str = C.BASE_MONTH, end: str = "2025-12-01") -> Chart:
    """Indexed multi-series line: average hourly earnings vs CPI, rebased at the window start."""
    series = {"Avg_Hourly_Earnings_Private": ("Average hourly earnings", T.INK, 2.5),
              "CPI_All_Items": ("All-items prices", T.MUTED, 2)}
    if category in CPI_CATEGORIES:
        series[category] = (f"{CPI_CATEGORIES[category]} prices", T.ACCENT, 2)
    sub = w.loc[start:end, list(series)]
    idx = index_to_window_start(sub)

    fig = go.Figure()
    for col, (name, color, width) in series.items():
        fig.add_trace(go.Scatter(
            x=idx.index, y=idx[col], name=name, mode="lines", connectgaps=False,
            line=dict(color=color, width=width),
            hovertemplate=name + ": %{y:.1f}<extra></extra>",
        ))
    lo, hi = float(np.nanmin(idx.values)), float(np.nanmax(idx.values))
    pad = (hi - lo) * 0.08
    y_range = (lo - pad, hi + pad)

    ends = []
    for col, (name, color, _) in series.items():
        s = idx[col].dropna()
        ends.append({"x": s.index[-1], "y": s.iloc[-1], "color": color,
                     "text": f"{name.replace(' prices', '').replace('Average hourly earnings', 'Earnings')} {s.iloc[-1] - 100:+.0f}%"})
    direct_labels(fig, ends, y_range, plot_px=T.CHART_HEIGHT - 110)

    if _gap_in_window(start, end):
        T.add_gap_band(fig, GAP_X0, GAP_X1)
        fig.add_annotation(x=GAP_X0, y=y_range[0], text="Oct 2025: CPI not collected",
                           showarrow=False, xanchor="right", yanchor="bottom",
                           font=dict(size=11, color=T.INK_2))
    apr20 = pd.Timestamp("2020-04-01")
    if pd.Timestamp(start) < apr20 <= pd.Timestamp(end):
        fig.add_annotation(
            x=apr20, y=idx.loc[apr20, "Avg_Hourly_Earnings_Private"],
            text="Apr 2020: average pay jumps<br>as 22 million jobs vanish",
            showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=T.AXIS, ax=6, ay=-58,
            xanchor="left", yanchor="bottom", font=dict(size=11, color=T.INK_2), align="left",
            bgcolor="rgba(255,255,255,0.9)")  # starts at the spike, so it never clips at narrow widths
    fig.add_hline(y=100, line=dict(color=T.AXIS, width=1))
    fig.update_layout(
        hovermode="x unified", showlegend=True, margin=dict(r=130),
        yaxis=dict(title=f"Index ({pd.Timestamp(start):%b %Y} = 100)", range=y_range),
        xaxis=dict(title="Month", range=[pd.Timestamp(start) - pd.Timedelta(days=20),
                                         pd.Timestamp(end) + pd.Timedelta(days=20)]),
    )
    table = sub.join(idx.add_suffix(" (index)")).reset_index()
    table.columns = ["Month"] + [series[c][0] for c in series] + [series[c][0] + " (index)" for c in series]
    return Chart(fig, table)


# ----------------------------------------------------------------------------- A2
CES_NAMES = {  # CES supersectors are broader than the QCEW focus sectors, so they keep their own names
    "AHE_Information": "Information", "AHE_Financial_Activities": "Financial Activities",
    "AHE_Mining_Logging": "Mining & Logging", "AHE_Manufacturing": "Manufacturing",
    "AHE_Leisure_Hospitality": "Leisure & Hospitality",
}
REAL_SERIES = {  # real (CPI-deflated) hourly earnings -> (display name, color of the focus sector it contains)
    **{f"Real_{m['ces_metric']}": (CES_NAMES[m["ces_metric"]], T.SECTOR_COLORS[label])
       for label, m in C.FOCUS_SECTORS.items()},
    "Real_AHE_Nonsupervisory_Private": ("Nonsupervisory workers", T.INK_2),
    "Real_Avg_Hourly_Earnings_Private": ("All private workers", T.INK),
}


def real_wage_change(w: pd.DataFrame, year_from: int = 2019, year_to: int = 2025) -> Chart:
    """Ranked horizontal bars: % change in real hourly earnings between two annual averages."""
    annual = w[list(REAL_SERIES)].groupby(w.index.year).mean()  # NaN months skipped
    months_used = w[list(REAL_SERIES)].groupby(w.index.year).count().iloc[:, 0]
    chg = (100 * (annual.loc[year_to] / annual.loc[year_from] - 1)).sort_values()
    names = [REAL_SERIES[c][0] for c in chg.index]
    colors = [REAL_SERIES[c][1] for c in chg.index]

    fig = go.Figure(go.Bar(
        x=chg.values, y=names, orientation="h", marker=dict(color=colors),
        width=0.6, text=[f"{v:+.1f}%".replace("-", "−") for v in chg.values], textposition="outside",
        textfont=dict(color=T.INK, size=12), cliponaxis=False,
        customdata=np.c_[annual.loc[year_from, chg.index], annual.loc[year_to, chg.index]],
        hovertemplate=("<b>%{y}</b><br>" + str(year_from) + ": $%{customdata[0]:.2f}/hr<br>"
                       + str(year_to) + ": $%{customdata[1]:.2f}/hr<br>Change: %{x:+.1f}%<extra></extra>"),
    ))
    span = max(abs(chg.min()), abs(chg.max()))
    fig.add_vline(x=0, line=dict(color=T.INK_2, width=1))
    fig.update_layout(
        barcornerradius=4, showlegend=False, height=380,
        xaxis=dict(title=f"Real pay change, {year_from}→{year_to} (%)",
                   showgrid=True, range=[min(0, chg.min()) - span * (0.5 if chg.min() < 0 else 0.25),
                                         max(0, chg.max()) + span * 0.3],  # room for outside labels
                   ticksuffix="%"),
        yaxis=dict(title=None, showgrid=False),
    )
    table = pd.DataFrame({
        "Series": names,
        f"{year_from} avg ($ of Jan 2019/hr)": annual.loc[year_from, chg.index].round(2).values,
        f"{year_to} avg ($ of Jan 2019/hr)": annual.loc[year_to, chg.index].round(2).values,
        "Change (%)": chg.round(1).values,
        f"Months in {year_to} avg": months_used.loc[year_to],
    }).iloc[::-1]
    return Chart(fig, table)


# ----------------------------------------------------------------------------- A3
HEATMAP_METRICS = {
    "Unemployment_Rate_Pct": dict(label="Unemployment rate", unit="%", fmt=".1f", kind="seq"),
    "CPI_All_Items_mom": dict(label="Monthly inflation (CPI, month-over-month)", unit="%", fmt=".2f", kind="div"),
    "quits_to_layoffs": dict(label="Quits per layoff (JOLTS)", unit="×", fmt=".2f", kind="seq"),
}


def calendar_heatmap(w: pd.DataFrame, metric: str = "Unemployment_Rate_Pct") -> Chart:
    """Year × month grid (months in numeric order 1..12), missing cells labeled, not hidden."""
    cfg = HEATMAP_METRICS[metric]
    s = w.loc["2015-01-01":, metric]
    grid = (s.to_frame("v").assign(year=s.index.year, month=s.index.month)
            .pivot(index="year", columns="month", values="v").reindex(columns=range(1, 13)))
    years = grid.index.astype(int).tolist()  # numeric: numeric-looking category labels break annotations

    heat = dict(colorscale=T.scale(T.SEQUENTIAL))
    if cfg["kind"] == "div":
        lim = float(np.nanmax(np.abs(grid.values)))
        heat = dict(colorscale=T.scale(T.DIVERGING), zmid=0, zmin=-lim, zmax=lim)
    fig = go.Figure(go.Heatmap(
        z=grid.values, x=MONTHS, y=years, xgap=2, ygap=2, hoverongaps=False, **heat,
        colorbar=dict(title=dict(text=cfg["unit"], side="top"), ticksuffix=cfg["unit"] if cfg["unit"] == "%" else ""),
        hovertemplate="%{x} %{y}<br>" + cfg["label"] + ": %{z:" + cfg["fmt"] + "}" + cfg["unit"] + "<extra></extra>",
    ))
    # missing cells inside the data period get an explicit "n/a" with the reason on hover
    miss = [(MONTHS[m - 1], int(y)) for y in grid.index for m in grid.columns
            if np.isnan(grid.loc[y, m]) and pd.Timestamp(f"{y}-{m:02d}-01") <= w.index.max()]
    if miss:
        reason = {"2025-10": "Not collected: 2025 lapse in appropriations",
                  "2025-11": "Needs Oct 2025 as its base month, which was not collected"}
        fig.add_trace(go.Scatter(
            x=[m for m, _ in miss], y=[y for _, y in miss], mode="text", text=["n/a"] * len(miss),
            textfont=dict(size=11, color=T.INK_2), showlegend=False,
            hovertext=[reason.get(f"{y}-{MONTHS.index(m) + 1:02d}", "Not available") for m, y in miss],
            hovertemplate="%{x} %{y}: %{hovertext}<extra></extra>"))
    # label only the extreme cell (selective labeling)
    flat = grid.stack()
    y_max, m_max = flat.idxmax()
    fig.add_annotation(x=MONTHS[m_max - 1], y=int(y_max), text=f"{flat.max():{cfg['fmt']}}{cfg['unit']}",
                       showarrow=False, font=dict(size=11, color="#ffffff"))
    fig.update_layout(
        height=430, xaxis=dict(title="Month", showgrid=False, showline=False, ticks=""),
        yaxis=dict(title="Year", autorange="reversed", showgrid=False, showline=False, ticks="",
                   dtick=1, tickformat="d"),
    )
    table = grid.copy()
    table.columns = MONTHS
    return Chart(fig, table.round(2).reset_index().rename(columns={"year": "Year"}))


# ----------------------------------------------------------------------------- A4
JOLTS = {
    "JOLTS_Job_Openings_k": "Job openings",
    "JOLTS_Hires_k": "Hires",
    "JOLTS_Quits_k": "Quits",
    "JOLTS_Layoffs_Discharges_k": "Layoffs & discharges",
}


def jolts_small_multiples(w: pd.DataFrame, mode: str = "level") -> Chart:
    """2×2 small multiples with independent y-axes (mixed scales never share an axis)."""
    sub = w.loc["2015-01-01":]
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, subplot_titles=list(JOLTS.values()),
                        vertical_spacing=0.14, horizontal_spacing=0.09)
    out = {}
    for i, (col, name) in enumerate(JOLTS.items()):
        r, c = divmod(i, 2)
        y = sub[col] / 1000 if mode == "level" else sub[f"{col}_yoy"]
        out[name] = y
        fig.add_trace(go.Scatter(
            x=y.index, y=y, mode="lines", name=name, line=dict(color=T.INK, width=1.8),
            showlegend=False,
            hovertemplate=name + ": %{y:.2f}" + ("M" if mode == "level" else "%") + "<extra></extra>",
        ), row=r + 1, col=c + 1)
        peak = y.idxmax()
        fig.add_trace(go.Scatter(x=[peak], y=[y.max()], mode="markers", showlegend=False,
                                 marker=dict(color=T.ACCENT, size=8, line=dict(width=2, color=T.SURFACE)),
                                 hoverinfo="skip"), row=r + 1, col=c + 1)
        label = f"Peak {y.max():.1f}{'M' if mode == 'level' else '%'}, {peak:%b %Y}"
        fig.add_annotation(x=peak, y=y.max(), text=label, showarrow=False, yanchor="bottom",
                           yshift=4, xanchor="left" if peak.year < 2020 else "center",
                           font=dict(size=11, color=T.INK_2), row=r + 1, col=c + 1)
        for _name, x0, x1 in C.REGIMES[1:3]:
            fig.add_vrect(x0=x0, x1=pd.Timestamp(x1) + pd.offsets.MonthEnd(0), fillcolor=T.GAP_BAND,
                          line_width=0, layer="below", row=r + 1, col=c + 1)
        if mode == "yoy":
            fig.add_hline(y=0, line=dict(color=T.AXIS, width=1), row=r + 1, col=c + 1)
        pad = (y.max() - y.min()) * 0.22
        fig.update_yaxes(range=[y.min() - pad * 0.3, y.max() + pad], row=r + 1, col=c + 1,
                         ticksuffix="M" if mode == "level" else "%")
    # the gray bands (2020 shock, 2021-23 surge) are explained in the subtitle/caption, not labeled in-plot
    for a in fig.layout.annotations:
        if a.text in JOLTS.values():
            a.font = dict(size=13, color=T.INK)
            a.x = 0 if a.x < 0.5 else 0.545
            a.xanchor = "left"
    unit = "Millions of workers (seasonally adjusted)" if mode == "level" else "Change vs same month a year earlier (%)"
    fig.update_layout(height=520, hovermode="x unified", margin=dict(t=46))
    fig.add_annotation(text=unit, x=0, y=1.08, xref="paper", yref="paper", showarrow=False,
                       xanchor="left", font=dict(size=12, color=T.INK_2))
    table = pd.DataFrame(out).round(3).reset_index().rename(columns={"date": "Month"})
    return Chart(fig, table)


# ----------------------------------------------------------------------------- A5
FLOWS = {"JOLTS_Hires_k": "Hires", "JOLTS_Quits_k": "Quits", "JOLTS_Layoffs_Discharges_k": "Layoffs & discharges"}


def jolts_annual_bars(w: pd.DataFrame, highlight: str = "JOLTS_Quits_k") -> Chart:
    """Grouped bars of annual turnover flows; one highlighted measure, the others in gray."""
    sub = w.loc["2015-01-01":, list(FLOWS)]
    annual = sub.groupby(sub.index.year).sum(min_count=12) / 1000  # millions per year
    grays = iter([T.MUTED, T.MUTED_LIGHT])
    fig = go.Figure()
    for col, name in FLOWS.items():
        color = T.ACCENT if col == highlight else next(grays)
        fig.add_trace(go.Bar(
            x=annual.index, y=annual[col], name=name, marker=dict(color=color),
            hovertemplate=name + " in %{x}: %{y:.1f} million<extra></extra>",
        ))
    hs = annual[highlight]
    for yr in {hs.idxmax(), hs.index[-1]}:
        fig.add_annotation(x=int(yr), y=hs.loc[yr], text=f"{hs.loc[yr]:.1f}M", showarrow=False,
                           yanchor="bottom", yshift=2,
                           xshift={c: s for c, s in zip(FLOWS, (-14, 0, 14), strict=True)}[highlight],
                           font=dict(size=11, color=T.INK))
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.06, barcornerradius=3,
                      hovermode="x unified", height=400,
                      yaxis=dict(title="Millions per year", ticksuffix="M"),
                      xaxis=dict(title="Year", dtick=1, tickformat="d", showgrid=False))
    table = annual.rename(columns=FLOWS).round(2).reset_index().rename(columns={"date": "Year"})
    return Chart(fig, table)


# ----------------------------------------------------------------------------- A6
def real_pay_race(w: pd.DataFrame, start: str = "2019-01-01") -> Chart:
    """Animated bar race: cumulative real-pay change since `start`, one frame per month (Play / slider)."""
    cols = list(REAL_SERIES)
    sub = w.loc[start:, cols].dropna()  # Oct 2025 has no CPI -> no real pay -> no frame
    chg = 100 * (sub / sub.iloc[0] - 1)
    names = {c: REAL_SERIES[c][0] for c in cols}
    colors = {c: REAL_SERIES[c][1] for c in cols}
    lo = min(0.0, float(chg.min().min()))
    hi = float(chg.max().max())
    x_range = [lo - 1.5, hi + 15]  # labels always sit right of zero, so only the right side needs room
    short = {"Leisure & Hospitality": "Leisure & Hosp.", "Nonsupervisory workers": "Nonsupervisory",
             "All private workers": "All private", "Financial Activities": "Financial Act."}

    def bars(row: pd.Series) -> list:
        rank = row.rank(method="first")  # 1 = lowest -> bottom of the chart
        out = [go.Bar(
            x=[row[c]], y=[rank[c]], orientation="h", name=names[c], width=0.72,
            marker=dict(color=colors[c], line=dict(width=0)),
            hovertemplate=f"<b>{names[c]}</b><br>%{{x:+.1f}}% since {pd.Timestamp(start):%b %Y}<extra></extra>",
            showlegend=False) for c in cols]
        out += [go.Scatter(  # label right of the bar end (or of zero for a negative bar): never clipped on the left
            x=[max(row[c], 0) + 0.4], y=[rank[c]], mode="text", textposition="middle right", hoverinfo="skip",
            text=[f"{short.get(names[c], names[c])}  {row[c]:+.1f}%".replace("-", "−")],
            textfont=dict(size=12, color=T.INK), showlegend=False, cliponaxis=False) for c in cols]
        return out

    def stamp(d: pd.Timestamp) -> go.Scatter:  # a text trace (not an annotation) so it updates inside frames
        return go.Scatter(x=[x_range[1]], y=[1.0], mode="text", text=[f"{d:%b %Y}"], textposition="top left",
                          textfont=dict(size=40, color="rgba(25,25,25,0.12)"), hoverinfo="skip", showlegend=False)

    frames = [go.Frame(name=f"{d:%Y-%m}", data=bars(row) + [stamp(d)]) for d, row in chg.iterrows()]
    last = chg.index[-1]
    fig = go.Figure(data=bars(chg.iloc[-1]) + [stamp(last)], frames=frames)
    play = dict(frame=dict(duration=130, redraw=False), transition=dict(duration=120, easing="linear"),
                fromcurrent=False, mode="immediate")
    fig.update_layout(
        height=430, margin=dict(t=56, b=8),
        xaxis=dict(title=f"Real hourly pay change since {pd.Timestamp(start):%b %Y} (%)", range=x_range,
                   ticksuffix="%", showgrid=True, zeroline=True, zerolinecolor=T.INK_2, zerolinewidth=1),
        yaxis=dict(visible=False, range=[0.4, len(cols) + 0.6]),
        updatemenus=[dict(type="buttons", direction="left", x=0, y=1.13, xanchor="left", yanchor="bottom",
                          showactive=False, pad=dict(r=6, t=0), bgcolor=T.SURFACE, bordercolor=T.AXIS,
                          font=dict(size=12, color=T.INK), buttons=[
                              dict(label="▶  Play from 2019", method="animate", args=[None, play]),
                              dict(label="❚❚  Pause", method="animate",
                                   args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate",
                                                      transition=dict(duration=0))])])],
        sliders=[dict(active=len(frames) - 1, x=0, len=1, y=-0.02, yanchor="top", pad=dict(t=34, b=0),
                      currentvalue=dict(visible=False), tickcolor=T.AXIS, font=dict(size=10, color=T.INK_2),
                      bgcolor=T.GRID, activebgcolor=T.ACCENT, bordercolor=T.GRID,
                      steps=[dict(method="animate", label=(f"{d:%Y}" if d.month == 1 and d.year % 2 else ""),
                                  args=[[f"{d:%Y-%m}"], dict(frame=dict(duration=0, redraw=False),
                                                              transition=dict(duration=250), mode="immediate")])
                             for d in chg.index])],
    )
    table = chg.round(2).rename(columns=names).reset_index().rename(columns={"date": "Month"})
    table.attrs.update(last=last, final=chg.iloc[-1].rename(index=names))
    return Chart(fig, table)
