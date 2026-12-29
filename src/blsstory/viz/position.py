"""Act 3 · Position: the pay ladder inside an occupation, and what clustering pays (OEWS May 2024)."""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..features import OEWS_TOPCODE_ANNUAL
from . import theme as T
from .common import Chart

RANGE_SORTS = {
    "a_median": ("highest median pay", False),
    "spread_ratio_lower_bound": ("widest 90/10 spread", False),
    "tot_emp": ("most workers", False),
    "a_median_low": ("lowest median pay", True),
}


def _wrap(title: str, width: int = 38) -> str:
    return "<br>".join(textwrap.wrap(title, width)) if len(title) > width else title


# ----------------------------------------------------------------------------- O1
def pay_ladder(nat: pd.DataFrame, soc_major: str = "15", sort: str = "a_median", n: int = 15) -> Chart:
    """
    Range plot per occupation: 10th–90th percentile line, 25th–75th bar, median dot.
    Top-coded percentiles are drawn at the $239,200 ceiling with an open-ended arrow.
    """
    d = nat[(nat["a_pct10"].notna()) & (~nat["hourly_only"])]
    if soc_major != "all":
        d = d[d["soc_major"] == soc_major]
    key, asc = (sort, RANGE_SORTS[sort][1]) if sort != "a_median_low" else ("a_median_display", True)
    if key == "a_median":
        key = "a_median_display"
    d = d.sort_values(key, ascending=asc).head(n).iloc[::-1]  # top row = first in sort order
    color = T.soc_color(soc_major) if soc_major != "all" else T.INK_2
    labels = [_wrap(t) for t in d["occ_title_clean"]]
    p75 = d["a_pct75"].fillna(OEWS_TOPCODE_ANNUAL).where(~d["p75_topcoded"], OEWS_TOPCODE_ANNUAL)

    fig = go.Figure()
    xs, ys = [], []
    for lbl, lo, hi in zip(labels, d["a_pct10"], d["a_pct90_display"], strict=True):
        xs += [lo, hi, None]
        ys += [lbl, lbl, None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=T.MUTED, width=2),
                             name="10th–90th percentile", hoverinfo="skip"))
    fig.add_trace(go.Bar(  # 25th–75th as a floating bar
        x=p75 - d["a_pct25"], base=d["a_pct25"], y=labels, orientation="h", width=0.5,
        marker=dict(color=T.hex_to_rgba(color, 0.85)), name="25th–75th percentile", hoverinfo="skip"))
    custom = np.c_[d["occ_title_clean"], d["a_pct10"], d["a_pct25"].fillna(-1), d["a_median"].fillna(-1),
                   d["a_pct75"].fillna(-1), d["a_pct90"].fillna(-1), d["spread_ratio_lower_bound"],
                   d["tot_emp"], d["p90_topcoded"]]
    fig.add_trace(go.Scatter(
        x=d["a_median_display"], y=labels, mode="markers", name="Median",
        marker=dict(color=T.SURFACE, size=10, line=dict(color=T.INK, width=2.5)), customdata=custom,
        hovertemplate=("<b>%{customdata[0]}</b><br>10th pct: $%{customdata[1]:,.0f}"
                       "<br>Median: $%{x:,.0f}<br>90th pct: %{customdata[5]:$,.0f}"
                       "<br>90/10 ratio: %{customdata[6]:.1f}×<br>Workers: %{customdata[7]:,.0f}"
                       "<extra></extra>"),
    ))
    top = d[d["p90_topcoded"]]
    if len(top):
        fig.add_trace(go.Scatter(
            x=[OEWS_TOPCODE_ANNUAL] * len(top), y=[_wrap(t) for t in top["occ_title_clean"]],
            mode="markers", name=f"≥ ${OEWS_TOPCODE_ANNUAL:,} (top-coded by BLS)",
            marker=dict(symbol="triangle-right", size=11, color=T.INK_2),
            hovertemplate="%{y}: 90th percentile ≥ $239,200 (not published)<extra></extra>"))
    fig.update_layout(
        height=max(380, 34 * len(d) + 120), barmode="overlay", hovermode="closest",
        xaxis=dict(title="Annual wage, May 2024", tickprefix="$", tickformat="~s", showgrid=True,
                   range=[0, max(d["a_pct90_display"].max(), 60_000) * 1.06]),
        yaxis=dict(title=None, showgrid=False, tickfont=dict(size=11, color=T.INK), automargin=True),
        legend=dict(itemclick=False, itemdoubleclick=False),
    )
    fig.for_each_trace(lambda tr: tr.update(hovertemplate=tr.hovertemplate.replace(
        "%{customdata[5]:$,.0f}", "$%{customdata[5]:,.0f}")) if tr.hovertemplate else None)
    table = d[["occ_title_clean", "tot_emp", "a_pct10", "a_pct25", "a_median", "a_pct75", "a_pct90",
               "spread_ratio", "pay_skew", "p90_topcoded"]].iloc[::-1].round(2)
    table.columns = ["Occupation", "Workers", "10th pct", "25th pct", "Median", "75th pct", "90th pct",
                     "90/10 ratio", "Pay skew", "90th top-coded"]
    return Chart(fig, table)


# ----------------------------------------------------------------------------- O2
def cluster_premium(msa: pd.DataFrame, occ_code: str = "15-1252", min_emp: int = 1000,
                    highlight_state: str = "MI", n_labels: int = 5) -> Chart:
    """Bubble chart: location quotient (log x) vs metro pay premium; bubble = employment."""
    d = msa[(msa["occ_code"] == occ_code) & (msa["tot_emp"] >= min_emp)
            & msa["loc_quotient"].notna() & msa["metro_pay_premium_pct"].notna()].copy()
    title = d["occ_title_clean"].iloc[0] if len(d) else occ_code
    color = T.soc_color(occ_code[:2])
    fig = go.Figure()
    if len(d) < 3:
        fig.add_annotation(text=f"Fewer than 3 metros with ≥ {min_emp:,} workers. Lower the floor.",
                           x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
        return Chart(fig, d)

    lx = np.log10(d["loc_quotient"])
    slope, icpt = np.polyfit(lx, d["metro_pay_premium_pct"], 1)
    r = float(np.corrcoef(lx, d["metro_pay_premium_pct"])[0, 1])
    xs = np.linspace(lx.min(), lx.max(), 20)
    size = 6 + 34 * np.sqrt(d["tot_emp"] / d["tot_emp"].max())
    fig.add_vline(x=1, line=dict(color=T.AXIS, width=1))
    fig.add_hline(y=0, line=dict(color=T.AXIS, width=1))
    fig.add_trace(go.Scatter(
        x=d["loc_quotient"], y=d["metro_pay_premium_pct"], mode="markers", name="Metro area",
        marker=dict(size=size, color=T.hex_to_rgba(color, 0.6), line=dict(width=1.5, color=T.SURFACE)),
        customdata=np.c_[d["area_title"], d["tot_emp"], d["a_median"], d["a_median_nat"]],
        hovertemplate=("<b>%{customdata[0]}</b><br>Workers: %{customdata[1]:,.0f}"
                       "<br>Location quotient: %{x:.2f}<br>Median pay: $%{customdata[2]:,.0f} "
                       "(U.S. $%{customdata[3]:,.0f})<br>Metro pay premium: %{y:+.1f}%<extra></extra>"),
        showlegend=False))
    fig.add_trace(go.Scatter(x=10 ** xs, y=slope * xs + icpt, mode="lines", name=f"Linear fit on log LQ (r = {r:.2f})",
                             line=dict(color=T.INK, width=2), hoverinfo="skip"))
    lab = d.nlargest(n_labels, "tot_emp")
    lab = pd.concat([lab, d.nlargest(2, "metro_pay_premium_pct"), d[d["prim_state"] == highlight_state]]).drop_duplicates("area")
    for _, row in lab.iterrows():
        is_h = row["prim_state"] == highlight_state
        if is_h:
            fig.add_trace(go.Scatter(x=[row["loc_quotient"]], y=[row["metro_pay_premium_pct"]], mode="markers",
                                     marker=dict(size=size[row.name] + 6, color="rgba(0,0,0,0)",
                                                 line=dict(width=2.5, color=T.INK)),
                                     hoverinfo="skip", showlegend=False))
        fig.add_annotation(x=np.log10(row["loc_quotient"]), y=row["metro_pay_premium_pct"],
                           text=("<b>" + row["msa_short"] + "</b>") if is_h else row["msa_short"],
                           showarrow=False, xanchor="left", xshift=size[row.name] / 2 + 3,
                           font=dict(size=11, color=T.INK), bgcolor="rgba(255,255,255,0.85)")
    ticks = [t for t in [0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32]  # sparse: stays horizontal on phones
             if d["loc_quotient"].min() * 0.8 <= t <= d["loc_quotient"].max() * 1.25]
    fig.update_layout(
        height=520, hovermode="closest",
        xaxis=dict(title="Location quotient (log scale)", type="log",
                   tickvals=ticks, ticktext=[f"{t:g}×" for t in ticks], showgrid=True),
        yaxis=dict(title="Metro pay premium vs U.S. median (%)", ticksuffix="%"),
    )
    table = d[["area_title", "tot_emp", "loc_quotient", "a_median", "a_median_nat", "metro_pay_premium_pct"]]
    table = table.sort_values("metro_pay_premium_pct", ascending=False).round(2)
    table.columns = ["Metro area", "Workers", "Location quotient", "Median pay ($)", "U.S. median ($)",
                     "Metro pay premium (%)"]
    table.attrs.update(r=r, slope_per_doubling=slope * np.log10(2), n=len(d), title=title)
    return Chart(fig, table)
