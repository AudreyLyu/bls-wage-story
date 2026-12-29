"""Act 4 · Prediction: model comparison, diagnostics and the live-prediction charts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .. import config as C
from ..modeling import MODEL_NAMES, make_features
from . import theme as T
from .common import Chart

METRICS = {
    "rmse_log": ("RMSE on log wage (lower is better)", ".3f", True),
    "mae_usd": ("Mean absolute error, $ per week (lower is better)", ",.0f", True),
    "r2_log": ("R² on log wage (higher is better)", ".3f", False),
    "median_ape_pct": ("Median absolute % error (lower is better)", ".1f", True),
    "within_20pct": ("Share of test rows predicted within ±20% (higher is better)", ".1f", False),
}


def _short_sector(label: str) -> str:
    return C.FOCUS_SECTORS[label]["short"] if label in C.FOCUS_SECTORS else C.SECTOR_NAMES[label]


# ----------------------------------------------------------------------------- M1
def model_comparison(cv: pd.DataFrame, test: pd.DataFrame, best_key: str, metric: str = "rmse_log") -> Chart:
    """Held-out test metric per model (bars) with the grouped-CV estimate overlaid for RMSE."""
    label, fmt, lower = METRICS[metric]
    t = test.sort_values(metric, ascending=not lower).iloc[::-1]  # best ends up on top
    colors = [T.INK if k == best_key else (T.MUTED if k in MODEL_NAMES else T.MUTED_LIGHT) for k in t["key"]]
    unit = "%" if metric in ("median_ape_pct", "within_20pct") else ""
    pre = "$" if metric == "mae_usd" else ""
    fig = go.Figure(go.Bar(
        x=t[metric], y=t["model"], orientation="h", marker=dict(color=colors), width=0.6, name="Held-out test counties",
        text=[f"{pre}{v:{fmt}}{unit}" for v in t[metric]], textposition="outside", cliponaxis=False,
        textfont=dict(color=T.INK, size=12),
        hovertemplate="<b>%{y}</b><br>" + label.split(" (")[0] + ": " + pre + "%{x:" + fmt + "}" + unit + "<extra></extra>"))
    if metric == "rmse_log":
        c = cv.set_index("key").loc[t["key"]]
        fig.add_trace(go.Scatter(
            x=c["cv_rmse_log"], y=t["model"], mode="markers", name="Grouped 5-fold CV (mean ± SD)",
            marker=dict(symbol="diamond", size=11, color=T.ACCENT, line=dict(width=2, color=T.SURFACE)),
            error_x=dict(type="data", array=c["cv_rmse_log_sd"], color=T.ACCENT, thickness=1.5, width=5),
            hovertemplate="<b>%{y}</b><br>CV RMSE: %{x:.4f}<extra></extra>"))
    hi = t[metric].max()
    fig.update_layout(height=360, barcornerradius=4, hovermode="closest", showlegend=metric == "rmse_log",
                      xaxis=dict(title=label, showgrid=True, range=[0, hi * 1.18]),
                      yaxis=dict(title=None, showgrid=False, tickfont=dict(size=12, color=T.INK)))
    table = test.drop(columns=["key"]).round(3)
    return Chart(fig, table)


# ----------------------------------------------------------------------------- M2
def predicted_vs_actual(te: pd.DataFrame, model_key: str = "hgb", sector: str = "all") -> Chart:
    d = te if sector == "all" else te[te["industry_label"] == sector]
    pred = np.exp(d[model_key])
    err = 100 * (pred / d["actual_wkly"] - 1)
    lo = max(min(d["actual_wkly"].min(), pred.min()) * 0.9, 50)
    hi = max(d["actual_wkly"].max(), pred.max()) * 1.1
    fig = go.Figure()
    x_lab = (lo * hi) ** 0.5 * 2.2  # a point well inside the plot for the band labels
    for k, lbl, anchor in [(1.0, None, None), (1.2, "+20%", "bottom"), (1 / 1.2, "−20%", "top")]:
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo * k, hi * k], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=T.INK_2 if k == 1 else T.AXIS, width=1.5 if k == 1 else 1)))
        if lbl:
            fig.add_annotation(x=np.log10(x_lab), y=np.log10(x_lab * k), text=lbl, showarrow=False,
                               xanchor="right" if k > 1 else "left", yanchor=anchor,
                               font=dict(size=11, color=T.INK_2))
    groups = [(l, T.SECTOR_COLORS[l], _short_sector(l)) for l in C.FOCUS_SECTORS]
    other = ~d["industry_label"].isin(C.FOCUS_SECTORS)
    traces = [(other, T.MUTED, "Other sectors", 0.25)] + [(d["industry_label"] == l, c, n, 0.55) for l, c, n in groups]
    for mask, color, name, op in traces:
        if not mask.any():
            continue
        dd = d[mask]
        fig.add_trace(go.Scatter(  # SVG, not WebGL: works in every browser and in static export
            x=dd["actual_wkly"], y=np.exp(dd[model_key]), mode="markers", name=name,
            marker=dict(size=5, color=color, opacity=op, line=dict(width=0)),
            customdata=np.c_[dd["county_label"], dd["industry_label"].map(_short_sector), err[mask]],
            hovertemplate=("<b>%{customdata[0]}</b> · %{customdata[1]}<br>Actual: $%{x:,.0f}/wk<br>"
                           "Predicted: $%{y:,.0f}/wk<br>Error: %{customdata[2]:+.0f}%<extra></extra>")))
    ticks = [t for t in [100, 200, 500, 1000, 2000, 5000, 10000] if lo <= t <= hi]  # sparse: no tilted labels
    axis = dict(type="log", tickvals=ticks, ticktext=[f"${t / 1000:g}k" if t >= 1000 else f"${t}" for t in ticks],
                range=[np.log10(lo), np.log10(hi)],
                showgrid=True)
    fig.update_layout(height=540, hovermode="closest",
                      xaxis=dict(title="Actual weekly wage ($, log scale)", **axis),
                      yaxis=dict(title=f"Predicted by {MODEL_NAMES.get(model_key, model_key)} ($, log scale)", **axis))
    summ = (pd.DataFrame({"Sector": d["industry_label"].map(lambda l: C.SECTOR_NAMES[l]), "ape": err.abs(),
                          "err": err})
            .groupby("Sector").agg(rows=("ape", "size"), median_abs_err_pct=("ape", "median"),
                                   within_20pct=("ape", lambda s: 100 * (s <= 20).mean()),
                                   median_bias_pct=("err", "median"))
            .sort_values("median_abs_err_pct").round(1).reset_index())
    return Chart(fig, summ)


# ----------------------------------------------------------------------------- M3
SHORT_FEATURE = {"Workplace size (workers per establishment)": "Workplace size",
                 "Job density (jobs per sq. mile)": "Job density", "County size (total jobs)": "County size",
                 "Sector's share of county jobs": "Sector's job share", "Sector employment in the county": "Sector employment"}


def importance(imp: pd.DataFrame) -> Chart:
    d = imp.iloc[::-1].assign(label=lambda x: x["label"].replace(SHORT_FEATURE))  # short labels fit phones
    fig = go.Figure(go.Bar(
        x=d["importance"], y=d["label"], orientation="h", width=0.6, marker=dict(color=T.INK),
        error_x=dict(type="data", array=d["sd"], color=T.INK_2, thickness=1.2, width=4),
        text=[f"+{v:.3f}" for v in d["importance"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=T.INK, size=12),
        hovertemplate="<b>%{y}</b><br>RMSE increase when shuffled: %{x:.4f} log points<extra></extra>"))
    fig.update_layout(height=360, barcornerradius=4, showlegend=False,
                      xaxis=dict(title="RMSE increase when shuffled (log scale)",
                                 type="log", showgrid=True, tickvals=[0.01, 0.03, 0.1, 0.3],
                                 ticktext=["0.01", "0.03", "0.1", "0.3"],
                                 range=[np.log10(d["importance"].min() * 0.6), np.log10(d["importance"].max() * 6)]),
                      yaxis=dict(title=None, showgrid=False, tickfont=dict(size=12, color=T.INK)))
    return Chart(fig, imp[["label", "importance", "sd"]].round(4).rename(
        columns={"label": "Feature", "importance": "RMSE increase (log pts)", "sd": "SD (10 repeats)"}))


# ----------------------------------------------------------------------------- M4
def error_by_sector(te: pd.DataFrame, model_key: str = "hgb") -> Chart:
    d = te.assign(err=100 * (np.exp(te[model_key]) / te["actual_wkly"] - 1))
    order = d.groupby("industry_label")["err"].apply(lambda s: s.abs().median()).sort_values(ascending=False).index
    fig = go.Figure()
    for lbl in order[::-1]:  # Plotly stacks the first trace at the bottom: hardest ends on top
        s = d.loc[d["industry_label"] == lbl, "err"]
        c = T.sector_color(lbl) if lbl in C.FOCUS_SECTORS else T.MUTED
        q10, q25, q50, q75, q90 = s.quantile([.1, .25, .5, .75, .9])
        name = _short_sector(lbl)
        fig.add_trace(go.Box(  # precomputed stats: whiskers = 10th-90th pct (not min/max)
            y=[name], q1=[q25], median=[q50], q3=[q75], lowerfence=[q10], upperfence=[q90], orientation="h",
            name=name, width=0.6, line=dict(color=c, width=1.5), fillcolor=T.hex_to_rgba(c, 0.18),
            showlegend=False, hovertemplate=(f"<b>{name}</b><br>median error {q50:+.1f}%<br>middle 50%: "
                                             f"{q25:+.0f}% to {q75:+.0f}%<br>10th–90th pct: {q10:+.0f}% to {q90:+.0f}%"
                                             "<extra></extra>")))
    fig.add_vline(x=0, line=dict(color=T.INK_2, width=1))
    fig.update_layout(height=620, hovermode="closest",
                      xaxis=dict(title="Prediction error on held-out counties (% of actual wage)", ticksuffix="%",
                                 showgrid=True, range=[-45, 65], zeroline=False),
                      yaxis=dict(title=None, showgrid=False, tickfont=dict(size=12, color=T.INK)))
    tab = (d.groupby("industry_label")["err"]
           .agg(rows="size", median_error_pct="median", median_abs_error_pct=lambda s: s.abs().median(),
                p10=lambda s: s.quantile(.1), p90=lambda s: s.quantile(.9))
           .loc[order].round(1).reset_index())
    tab["industry_label"] = tab["industry_label"].map(C.SECTOR_NAMES)
    return Chart(fig, tab.rename(columns={"industry_label": "Sector"}))


# ----------------------------------------------------------------------------- M5 / M6 (live tool)
def benchmark_chart(pred: dict, benchmarks: list[tuple[str, float, str]]) -> go.Figure:
    """Prediction with its 80% interval vs reference wages (actual, typical county, typical worker...)."""
    rows = [("Prediction (80% interval)", pred["pred"], "pred")] + benchmarks
    names = [r[0] for r in rows][::-1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[pred["lo"], pred["hi"]], y=[rows[0][0]] * 2, mode="lines",
                             line=dict(color=T.hex_to_rgba(T.ACCENT, 0.35), width=14), hoverinfo="skip",
                             showlegend=False))
    for name, val, kind in rows:
        color = T.ACCENT if kind == "pred" else (T.INK if kind == "actual" else T.MUTED)
        if kind == "pred":  # label past the end of the interval band, never on top of it
            fig.add_annotation(x=pred["hi"], y=name, text=f"<b>${val:,.0f}</b>",
                               showarrow=False, xanchor="left", xshift=6, font=dict(size=12, color=T.INK))
        fig.add_trace(go.Scatter(
            x=[val], y=[name], mode="markers+text", text=["" if kind == "pred" else f"${val:,.0f}"],
            textposition="middle right",
            textfont=dict(color=T.INK, size=12), showlegend=False,
            marker=dict(size=13 if kind in ("pred", "actual") else 10, color=color, line=dict(width=2, color=T.SURFACE),
                        symbol="diamond" if kind == "actual" else "circle"),
            hovertemplate=name + ": $%{x:,.0f}/week<extra></extra>"))
    hi = max([pred["hi"] * 1.25] + [v * 1.22 for _, v, _ in rows])
    fig.update_layout(height=60 + 46 * len(rows), margin=dict(t=10, b=40, l=8, r=16), hovermode="closest",
                      xaxis=dict(title="Average weekly wage", tickprefix="$", tickformat="~s", range=[0, hi],
                                 showgrid=True),
                      yaxis=dict(title=None, showgrid=False, categoryorder="array", categoryarray=names,
                                 tickfont=dict(size=12, color=T.INK)))
    return fig


def whatif_curve(model, card: dict, base: dict, vary: str = "wpe") -> go.Figure:
    """Predicted wage as one input changes, all else held at the form's values (partial dependence for one row)."""
    w, e = base["workers"], base["estabs"]
    if vary == "wpe":
        grid = np.geomspace(1, max(500, 3 * w / e), 60)
        rows = [{**base, "estabs": max(w / g, 1e-6)} for g in grid]
        xlab, cur = "Workers per establishment (log scale)", w / e
    else:  # county size
        grid = np.geomspace(max(w, 500), 5_000_000, 60)
        rows = [{**base, "county_total_emp": g} for g in grid]
        xlab, cur = "County total jobs (log scale)", base["county_total_emp"]
    df = pd.DataFrame([{"industry_label": r["industry_label"], "state": r["state"], "annual_avg_emplvl": r["workers"],
                        "annual_avg_estabs": r["estabs"], "county_total_emp": max(r["county_total_emp"], r["workers"]),
                        "land_sq_mi": r["land_sq_mi"]} for r in rows])
    p = model.predict(make_features(df))
    qq = card["interval"]["quantiles"][base["industry_label"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.exp(np.r_[p + qq["q90"], (p + qq["q10"])[::-1]]),
                             fill="toself", fillcolor=T.hex_to_rgba(T.ACCENT, 0.10), line=dict(width=0),
                             hoverinfo="skip", name="80% interval"))
    fig.add_trace(go.Scatter(x=grid, y=np.exp(p), mode="lines", line=dict(color=T.ACCENT, width=2.5),
                             name="Predicted weekly wage", hovertemplate="%{x:,.1f} → $%{y:,.0f}/week<extra></extra>"))
    fig.add_vline(x=cur, line=dict(color=T.INK_2, width=1))
    fig.add_annotation(x=np.log10(cur), y=0, yref="paper", text="your input", showarrow=False, yanchor="bottom",
                       xanchor="left", xshift=4, font=dict(size=11, color=T.INK_2), bgcolor="rgba(255,255,255,0.8)")
    ticks = [t for t in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1_000, 10_000, 100_000, 1_000_000, 5_000_000]
             if grid[0] <= t <= grid[-1]]
    fig.update_layout(height=330, hovermode="x unified", margin=dict(t=30),
                      xaxis=dict(title=xlab, type="log", showgrid=True, tickvals=ticks,
                                 ticktext=[f"{t:,.0f}" if t < 1e6 else f"{t / 1e6:g}M" for t in ticks]),
                      yaxis=dict(title="Predicted weekly wage ($)", tickprefix="$", tickformat=","))
    return fig
