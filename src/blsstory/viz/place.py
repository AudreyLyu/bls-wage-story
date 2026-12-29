"""Act 2 · Place: the typical county vs the typical worker (bls_qcew_county.csv)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .. import concentration as K
from .. import config as C
from . import theme as T
from .common import Chart

WAGE_TICKS = [200, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 2500, 3000, 4000, 5000, 7000, 10000]


def _short(label: str) -> str:
    return C.FOCUS_SECTORS[label]["short"] if label in C.FOCUS_SECTORS else C.SECTOR_NAMES[label]


def _money_ticks(lo: float, hi: float, log10: bool = True, max_ticks: int = 7) -> dict:
    ticks = [t for t in WAGE_TICKS if lo <= t <= hi]
    while len(ticks) > max_ticks:  # thin evenly, always keeping both ends
        ticks = ticks[::2] if len(ticks) % 2 else ticks[:-1:2] + [ticks[-1]]
    vals = np.log10(ticks) if log10 else ticks
    return dict(tickvals=list(vals), ticktext=[f"${t:,}" for t in ticks])


# ----------------------------------------------------------------------------- P1
def county_map(q: pd.DataFrame, geojson: dict, industry: str = "Information_Tech_Media",
               state: str | None = None) -> Chart:
    """County choropleth of weekly wage (log color scale). Suppressed counties show as plain land."""
    d = q[q["industry_label"] == industry]
    if state:
        d = d[d["state_fips"] == state]
    keep = set(d["area_fips"])
    gj = {"type": "FeatureCollection", "features": [f for f in geojson["features"] if f["id"] in keep]}
    z = np.log10(d["annual_avg_wkly_wage"])
    zmin, zmax = np.log10(d["annual_avg_wkly_wage"].quantile([0.02, 0.98]))
    ticks = _money_ticks(10 ** zmin, 10 ** zmax)
    fig = go.Figure(go.Choropleth(
        geojson=gj, locations=d["area_fips"], z=z, zmin=zmin, zmax=zmax,
        colorscale=T.scale(T.SEQUENTIAL), marker=dict(line=dict(width=0.3, color=T.SURFACE)),
        colorbar=dict(title=dict(text="Average weekly wage", side="top"), **ticks, orientation="h", x=0.5,
                      xanchor="center", y=-0.02, yanchor="top", len=0.7, thickness=10),
        customdata=np.c_[d["county_label"], d["annual_avg_wkly_wage"], d["annual_avg_emplvl"],
                         d["annual_avg_estabs"], d["workers_per_estab"]],
        hovertemplate=("<b>%{customdata[0]}</b><br>Avg weekly wage: $%{customdata[1]:,.0f}"
                       "<br>Workers: %{customdata[2]:,.0f} in %{customdata[3]:,.0f} establishments"
                       "<br>Workers per establishment: %{customdata[4]:.1f}<extra></extra>"),
    ))
    geo = dict(scope="usa", showland=True, landcolor="#ececec", showlakes=False,
               showsubunits=True, subunitcolor=T.SURFACE, subunitwidth=1, bgcolor=T.SURFACE)
    if state:
        geo.update(fitbounds="locations", visible=False, showland=False)
        geo.pop("scope")
    fig.update_layout(geo=geo, height=520, margin=dict(l=0, r=0, t=10, b=0))
    table = (d[["county_label", "annual_avg_wkly_wage", "annual_avg_emplvl", "annual_avg_estabs"]]
             .sort_values("annual_avg_wkly_wage", ascending=False)
             .rename(columns={"county_label": "County", "annual_avg_wkly_wage": "Avg weekly wage ($)",
                              "annual_avg_emplvl": "Workers", "annual_avg_estabs": "Establishments"}))
    return Chart(fig, table)


# ----------------------------------------------------------------------------- P2
def violin_weighted(q: pd.DataFrame, gap: pd.DataFrame,
                    industries: list[str] | None = None) -> Chart:
    """County wage distributions (violin + box) with the worker-weighted average overlaid."""
    industries = industries or list(C.FOCUS_SECTORS)
    g = gap.set_index("industry_label").loc[industries].sort_values("weighted_avg", ascending=False)
    fig = go.Figure()
    for label, _row in g.iterrows():
        d = q[q["industry_label"] == label]
        color = T.sector_color(label) if label in C.FOCUS_SECTORS else T.INK_2
        fig.add_trace(go.Violin(
            x=[_short(label)] * len(d), y=d["annual_avg_wkly_wage"], name=_short(label),
            line=dict(color=color, width=1.5), fillcolor=T.hex_to_rgba(color, 0.16),
            box=dict(visible=True, width=0.22, fillcolor=T.SURFACE, line=dict(color=T.INK, width=1)),
            meanline=dict(visible=False), points="outliers", spanmode="hard", width=0.8,
            marker=dict(size=4, color=color, opacity=0.6, line=dict(width=0)),
            text=d["county_label"], hoveron="points+kde",
            hovertemplate="%{text}: $%{y:,.0f}/week<extra></extra>", showlegend=False,
        ))
    fig.add_trace(go.Scatter(
        x=[_short(l) for l in g.index], y=g["weighted_avg"], mode="markers+text",
        name="Typical worker (employment-weighted average)",
        marker=dict(symbol="diamond", size=14, color=T.INK, line=dict(width=2, color=T.SURFACE)),
        text=[f"${v:,.0f}" for v in g["weighted_avg"]], textposition="middle right",
        textfont=dict(size=12, color=T.INK),
        customdata=np.c_[g["unweighted_median"], g["gap_pct"]],
        hovertemplate=("<b>%{x}</b><br>Typical worker: $%{y:,.0f}/week<br>Typical county "
                       "(median): $%{customdata[0]:,.0f}<br>Gap: %{customdata[1]:+.0f}%<extra></extra>"),
    ))
    fig.add_trace(go.Scatter(  # legend key for the box's median line
        x=[None], y=[None], mode="lines", name="Typical county (median, line inside the box)",
        line=dict(color=T.INK, width=2)))
    lo, hi = q.loc[q["industry_label"].isin(industries), "annual_avg_wkly_wage"].quantile([0, 1])
    fig.update_layout(
        height=520, violingap=0.25, hovermode="closest",
        yaxis=dict(title="Average weekly wage per county ($, log scale)", type="log",
                   tickvals=[t for t in WAGE_TICKS if lo * 0.8 <= t <= hi * 1.2],
                   ticktext=[f"${t:,}" for t in WAGE_TICKS if lo * 0.8 <= t <= hi * 1.2]),
        xaxis=dict(title=None),
    )
    table = g[["sector", "n_counties", "unweighted_median", "q25", "q75", "weighted_avg", "gap_pct"]].round(1)
    return Chart(fig, table.rename(columns={"sector": "Sector", "n_counties": "Counties",
                                            "unweighted_median": "County median ($/wk)",
                                            "q25": "County 25th pct", "q75": "County 75th pct",
                                            "weighted_avg": "Worker-weighted avg ($/wk)",
                                            "gap_pct": "Gap (%)"}))


# ----------------------------------------------------------------------------- P3
SORTS = {"gap_pct": "gap (%)", "weighted_avg": "typical worker's pay", "unweighted_median": "typical county's pay"}


def dumbbell_gap(gap: pd.DataFrame, sort_by: str = "gap_pct") -> Chart:
    """Dumbbell per sector: typical county (open dot) → typical worker (filled dot)."""
    g = gap.sort_values(sort_by, ascending=True).reset_index(drop=True)
    names = [_short(l) if l in C.FOCUS_SECTORS else C.SECTOR_NAMES[l] for l in g["industry_label"]]
    colors = [T.sector_color(l) if l in C.FOCUS_SECTORS else (T.INK if l == "Total_All_Industries" else T.MUTED)
              for l in g["industry_label"]]
    fig = go.Figure()
    xs, ys = [], []
    for n, a, b in zip(names, g["unweighted_median"], g["weighted_avg"], strict=True):
        xs += [a, b, None]
        ys += [n, n, None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=T.AXIS, width=2),
                             hoverinfo="skip", showlegend=False))
    custom = np.c_[g["unweighted_median"], g["weighted_avg"], g["gap_pct"], g["n_counties"]]
    hover = ("<b>%{y}</b><br>Typical county (median of %{customdata[3]:,} counties): "
             "$%{customdata[0]:,.0f}<br>Typical worker (weighted): $%{customdata[1]:,.0f}"
             "<br>Gap: %{customdata[2]:+.0f}%<extra></extra>")
    fig.add_trace(go.Scatter(
        x=g["unweighted_median"], y=names, mode="markers", name="Typical county (unweighted median)",
        marker=dict(symbol="circle-open", size=11, color=colors, line=dict(width=2.5)),
        customdata=custom, hovertemplate=hover))
    fig.add_trace(go.Scatter(
        x=g["weighted_avg"], y=names, mode="markers", name="Typical worker (employment-weighted)",
        marker=dict(size=11, color=colors, line=dict(width=2, color=T.SURFACE)),
        customdata=custom, hovertemplate=hover))
    show = g["is_focus"] | (g["industry_label"] == "Total_All_Industries")
    for i in np.where(show)[0]:
        fig.add_annotation(x=max(g.loc[i, "weighted_avg"], g.loc[i, "unweighted_median"]), y=names[i],
                           text=f"{g.loc[i, 'gap_pct']:+.0f}%", showarrow=False, xanchor="left",
                           xshift=10, font=dict(size=12, color=T.INK))
    fig.update_layout(
        height=640, hovermode="closest",
        xaxis=dict(title="Average weekly wage", showgrid=True, tickprefix="$", tickformat="~s",
                   range=[0, g[["weighted_avg", "unweighted_median"]].max().max() * 1.32]),  # room for gap labels
        yaxis=dict(title=None, showgrid=False, tickfont=dict(size=12, color=T.INK)),
        legend=dict(itemclick=False, itemdoubleclick=False),
    )
    table = g.assign(Sector=names)[["Sector", "n_counties", "unweighted_median", "weighted_avg",
                                    "gap_dollars", "gap_pct"]].iloc[::-1].round(1)
    return Chart(fig, table)


# ----------------------------------------------------------------------------- P4
def concentration_curve(q: pd.DataFrame, county_total: pd.DataFrame,
                        industries: list[str] | None = None) -> Chart:
    """Lorenz-style concentration curve: share of a sector's payroll paid by its top-N counties."""
    industries = industries or list(C.FOCUS_SECTORS)
    curves = [("Total_All_Industries", county_total)] + [
        (l, q[q["industry_label"] == l]) for l in industries]
    fig = go.Figure()
    fig.add_hline(y=50, line=dict(color=T.AXIS, width=1))
    rows = []
    for label, d in curves:
        pay = d.sort_values("total_annual_wages", ascending=False)
        share = 100 * pay["total_annual_wages"].cumsum() / pay["total_annual_wages"].sum()
        rank = np.arange(1, len(pay) + 1)
        is_total = label == "Total_All_Industries"
        color = T.MUTED if is_total else T.sector_color(label)
        n_half = int((share < 50).sum() + 1)
        base = "All industries (baseline)" if is_total else _short(label)
        name = f"{base} · {n_half}"  # counties for half the payroll, in the legend: readable at any width
        fig.add_trace(go.Scatter(
            x=rank, y=share, mode="lines", name=name,
            line=dict(color=color, width=2.5 if not is_total else 2),
            customdata=np.c_[pay["county_label"]],
            hovertemplate=("<b>" + name + "</b><br>Top %{x:,} counties pay %{y:.1f}% of payroll"
                           "<br>#%{x}: %{customdata[0]}<extra></extra>"),
        ))
        rows.append({"Sector": base, "Counties paying half of payroll": n_half,
                     "Top-10 share (%)": round(share.iloc[min(9, len(share) - 1)], 1),
                     "Largest county": pay["county_label"].iloc[0],
                     "Largest county share (%)": round(share.iloc[0], 1)})
        fig.add_trace(go.Scatter(x=[n_half], y=[share.iloc[n_half - 1]], mode="markers",
                                 marker=dict(color=color, size=9, line=dict(width=2, color=T.SURFACE)),
                                 showlegend=False, hoverinfo="skip"))
    tab = pd.DataFrame(rows).sort_values("Counties paying half of payroll")
    fig.add_annotation(x=np.log10(3000), y=50, text="half of payroll", showarrow=False,  # right end: curves are
                       yanchor="bottom", xanchor="right", font=dict(size=11, color=T.INK_2))  # all above 50% there
    fig.update_layout(
        height=480, hovermode="closest",
        xaxis=dict(title="Counties, ranked by payroll (log scale)", type="log",
                   showgrid=True, tickvals=[1, 3, 10, 30, 100, 300, 1000, 3000],
                   ticktext=["1", "3", "10", "30", "100", "300", "1,000", "3,000"]),
        yaxis=dict(title="Cumulative share of the sector's payroll (%)", range=[0, 102], ticksuffix="%"),
    )
    return Chart(fig, tab)


# ----------------------------------------------------------------------------- P5
def state_histogram(q: pd.DataFrame, industry: str = "Information_Tech_Media", state: str = C.DEFAULT_STATE) -> Chart:
    """Histogram of county weekly wages (log bins): one state vs the rest of the U.S., + marginal boxes."""
    d = q[q["industry_label"] == industry]
    st, us = d[d["state_fips"] == state], d[d["state_fips"] != state]
    st_name, color = C.STATE_NAME[state], T.sector_color(industry)
    if industry not in C.FOCUS_SECTORS:
        color = T.INK_2
    lw = np.log10(d["annual_avg_wkly_wage"])
    edges = np.linspace(lw.quantile(0.005), lw.quantile(0.995), 36)
    h_st = np.histogram(np.log10(st["annual_avg_wkly_wage"]).clip(edges[0], edges[-1]), edges)[0]
    h_us = np.histogram(np.log10(us["annual_avg_wkly_wage"]).clip(edges[0], edges[-1]), edges)[0]
    p_st = 100 * h_st / max(h_st.sum(), 1)
    p_us = 100 * h_us / max(h_us.sum(), 1)
    mids = (edges[:-1] + edges[1:]) / 2
    rng_lbl = [f"${10 ** a:,.0f}–${10 ** b:,.0f}" for a, b in zip(edges[:-1], edges[1:], strict=True)]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.2, 0.8], vertical_spacing=0.03)
    for name, vals, c in [("Rest of U.S.", us, T.MUTED), (st_name, st, color)]:
        fig.add_trace(go.Box(x=np.log10(vals["annual_avg_wkly_wage"]), name=name, orientation="h",
                             marker=dict(color=c, size=4), line=dict(color=c, width=1.5),
                             fillcolor=T.hex_to_rgba(c, 0.18), boxpoints=False, showlegend=False,
                             customdata=vals["annual_avg_wkly_wage"],
                             hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Bar(x=mids, y=p_st, width=(edges[1] - edges[0]) * 0.92, name=f"{st_name} ({len(st)} counties)",
                         marker=dict(color=color), customdata=np.c_[rng_lbl, h_st],
                         hovertemplate="%{customdata[0]}/week<br>" + st_name +
                         ": %{y:.1f}% of counties (%{customdata[1]})<extra></extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=edges, y=np.r_[p_us, p_us[-1]], mode="lines", line_shape="hv",
                             name=f"Rest of U.S. ({len(us):,} counties)", line=dict(color=T.INK_2, width=2),
                             customdata=np.c_[rng_lbl + [""], np.r_[h_us, 0]],
                             hovertemplate="%{customdata[0]}/week<br>Rest of U.S.: %{y:.1f}% of counties"
                                           "<extra></extra>"), row=2, col=1)
    ticks = _money_ticks(10 ** edges[0], 10 ** edges[-1])
    fig.update_xaxes(**ticks, row=2, col=1, title="County weekly wage ($, log scale)")
    fig.update_xaxes(range=[edges[0], edges[-1]], row=2, col=1)
    fig.update_xaxes(showticklabels=False, showline=False, ticks="", range=[edges[0], edges[-1]], row=1, col=1)
    fig.update_yaxes(showticklabels=True, showgrid=False, showline=False, ticks="", row=1, col=1,
                     tickfont=dict(size=11, color=T.INK_2))
    fig.update_yaxes(title="Share of counties (%)", ticksuffix="%", row=2, col=1)
    fig.update_layout(height=460, bargap=0, hovermode="closest")
    table = pd.DataFrame({"Weekly wage range": rng_lbl, f"{st_name} counties": h_st,
                          f"{st_name} (%)": p_st.round(1), "Rest of U.S. counties": h_us,
                          "Rest of U.S. (%)": p_us.round(1)})
    return Chart(fig, table)


# ----------------------------------------------------------------------------- P6
def state_scatter(q: pd.DataFrame, industry: str = "Information_Tech_Media",
                  highlight: str = C.DEFAULT_STATE, n_labels: int = 4) -> Chart:
    """50 states + DC: typical county (x) vs typical worker (y) against the y = x 'no gap' line."""
    st = K.state_weighted_vs_unweighted(q, industry)
    color = T.sector_color(industry) if industry in C.FOCUS_SECTORS else T.INK_2
    lo = min(st["unweighted_median"].min(), st["weighted_avg"].min()) * 0.9
    hi = max(st["unweighted_median"].max(), st["weighted_avg"].max()) * 1.06
    size = 8 + 22 * np.sqrt(st["employment"] / st["employment"].max())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=T.AXIS, width=1.5),
                             name="y = x (no gap)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=st["unweighted_median"], y=st["weighted_avg"], mode="markers", name="State",
        marker=dict(size=size, color=T.hex_to_rgba(color, 0.75), line=dict(width=1.5, color=T.SURFACE)),
        customdata=np.c_[st["state_name"], st["n_counties"], st["employment"], st["gap_pct"]],
        hovertemplate=("<b>%{customdata[0]}</b> (%{customdata[1]} counties, %{customdata[2]:,.0f} workers)"
                       "<br>Typical county: $%{x:,.0f}<br>Typical worker: $%{y:,.0f}"
                       "<br>Gap: %{customdata[3]:+.0f}%<extra></extra>"),
        showlegend=False))
    lab = set(st.nlargest(n_labels, "gap_pct")["state_fips"]) | {highlight}
    for _, r in st[st["state_fips"].isin(lab)].iterrows():
        is_h = r["state_fips"] == highlight
        if is_h:
            fig.add_trace(go.Scatter(x=[r["unweighted_median"]], y=[r["weighted_avg"]], mode="markers",
                                     marker=dict(size=size[r.name] + 6, color="rgba(0,0,0,0)",
                                                 line=dict(width=2.5, color=T.INK)),
                                     hoverinfo="skip", showlegend=False))
        fig.add_annotation(x=r["unweighted_median"], y=r["weighted_avg"],
                           text=f"<b>{r['state']}</b> {r['gap_pct']:+.0f}%" if is_h else f"{r['state']} {r['gap_pct']:+.0f}%",
                           showarrow=False, xanchor="left", xshift=size[r.name] / 2 + 4,
                           font=dict(size=12, color=T.INK), bgcolor="rgba(255,255,255,0.85)")
    fig.add_annotation(x=hi, y=hi, text="no gap (y = x)", showarrow=False, xanchor="right",
                       yanchor="top", yshift=-4, font=dict(size=11, color=T.INK_2), textangle=0)
    fig.update_layout(
        height=520, hovermode="closest",
        xaxis=dict(title="Typical county ($ per week)", range=[lo, hi],
                   tickprefix="$", tickformat=",", showgrid=True),
        yaxis=dict(title="Typical worker ($ per week)", range=[lo, hi],
                   tickprefix="$", tickformat=",", showgrid=True),
    )
    table = st[["state", "state_name", "n_counties", "employment", "unweighted_median", "weighted_avg",
                "gap_pct"]].sort_values("gap_pct", ascending=False).round(1)
    return Chart(fig, table)


# ----------------------------------------------------------------------------- table
def verification_table(rec: pd.DataFrame) -> pd.DataFrame:
    out = rec[["sector", "our_weighted_avg", "official_us000_wkly", "diff_pct", "coverage_emp_pct",
               "unknown_county_emp", "suppressed_emp"]].copy()
    out.columns = ["Sector", "Our county-built avg ($/wk)", "Official US000 ($/wk)", "Difference (%)",
                   "Employment coverage (%)", "Unknown-county workers", "Suppressed-county workers"]
    return out.round(1)


# ----------------------------------------------------------------------------- H0 (overview hero)
def hero_strip(q: pd.DataFrame, gap: pd.DataFrame, industry: str = "Information_Tech_Media") -> Chart:
    """
    Strip plot of every disclosed county for one sector (dot area = employment) with the two averages:
    the typical county (median of county wages) and the typical worker (employment-weighted average).
    Points carry `ids` = county FIPS, so switching sectors animates each county to its new wage.
    """
    d = q[q["industry_label"] == industry].copy()
    g = gap.set_index("industry_label").loc[industry]
    rng = np.random.default_rng(7)
    d["jit"] = rng.uniform(-1, 1, len(d))
    color = T.sector_color(industry)
    size = 4 + 30 * np.sqrt(d["annual_avg_emplvl"] / d["annual_avg_emplvl"].max())
    fig = go.Figure(go.Scatter(
        x=d["annual_avg_wkly_wage"], y=d["jit"], ids=d["area_fips"], mode="markers",
        marker=dict(size=size, color=T.hex_to_rgba(color, 0.42), line=dict(width=0.8, color=T.SURFACE)),
        customdata=np.c_[d["county_label"], d["annual_avg_emplvl"]],
        hovertemplate="<b>%{customdata[0]}</b><br>$%{x:,.0f} a week · %{customdata[1]:,.0f} workers<extra></extra>",
        showlegend=False))
    med, wavg = float(g["unweighted_median"]), float(g["weighted_avg"])
    # every element is a trace with a stable id, so switching sectors tweens it instead of snapping
    for tid, x, dash, label, pos in [("med", med, "dot", f"Typical county<br><b>${med:,.0f}</b>", "top left"),
                                     ("wavg", wavg, "solid", f"Typical worker<br><b>${wavg:,.0f}</b>", "top right")]:
        fig.add_trace(go.Scatter(x=[x, x], y=[-1.25, 1.25], ids=[tid + "0", tid + "1"], mode="lines",
                                 line=dict(color=T.INK, width=2, dash=dash), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[x], y=[1.3], ids=[tid + "t"], mode="text", text=[label], textposition=pos,
                                 textfont=dict(size=13, color=T.INK), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[med, wavg], y=[-1.42, -1.42], ids=["a0", "a1"], mode="lines+markers",
                             line=dict(color=T.ACCENT, width=1.8),
                             marker=dict(symbol=["line-ns", "triangle-right"], size=[1, 10], color=T.ACCENT,
                                         line=dict(width=0)), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[np.sqrt(med * wavg)], y=[-1.5], ids=["gap"], mode="text",
                             text=[f"<b>{g['gap_pct']:+.0f}%</b>"], textposition="bottom center",
                             textfont=dict(size=15, color=T.ACCENT), hoverinfo="skip", showlegend=False))
    lo, hi = float(d["annual_avg_wkly_wage"].quantile(0.002)), float(d["annual_avg_wkly_wage"].max())
    fig.update_layout(
        height=330, margin=dict(l=8, r=8, t=8, b=8), hovermode="closest",
        xaxis=dict(type="log", title="Weekly wage by county, 2024 (log scale)",
                   range=[np.log10(lo * 0.9), np.log10(hi * 1.1)], **_money_ticks(lo * 0.9, hi * 1.1, log10=False),
                   showgrid=True),
        yaxis=dict(visible=False, range=[-1.75, 1.85]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    table = d.sort_values("annual_avg_wkly_wage", ascending=False)[
        ["county_label", "annual_avg_wkly_wage", "annual_avg_emplvl"]]
    table.columns = ["County", "Avg weekly wage ($)", "Workers"]
    table.attrs.update(n=len(d), median=med, weighted=wavg, gap=float(g["gap_pct"]))
    return Chart(fig, table)
