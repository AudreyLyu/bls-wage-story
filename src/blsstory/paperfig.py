"""
Publication figures for the research paper (matplotlib, vector PDF + 300-dpi PNG).

    python -m blsstory.paperfig        (or: make figures)

Every panel is its own function (teaser_a, time_b, ...); the fig_* functions compose them into figures.

House style: sans-serif type, top/right spines off, frameless legends, few series per axis, explicit limits, consistent color roles,
TrueType-embedded vector output. Figures are drawn at their printed size (ACM two-column: 3.33 in per
column, 7.0 in full width) so 7–8 pt figure text matches the 9 pt body text.

Color roles
  * sectors keep the app's validated sector palette (color follows the entity across app and paper);
  * model comparisons use a semantic palette: blue = our selected model, lighter
    blues/teal = other learners, red/neutral = baselines;
  * everything else is ink/gray with one violet accent (same emphasis system as the app).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from . import config as C  # noqa: E402
from . import data  # noqa: E402

OUT = C.PROJECT_ROOT / "reports" / "figures" / "paper"
EXP = C.MODELS_DIR / "experiments"

# =============================================================================
# STYLE SETTINGS
# =============================================================================
PALETTE = {  # semantic palette
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA", "teal": "#42949E", "violet": "#9A4D8E",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "green_3": "#8BCF8B", "neutral": "#CFCECE", "gray_dark": "#4D4D4D",
}
SECTOR = {  # validated app palette (blsstory.viz.theme.SECTOR_COLORS)
    "Information_Tech_Media": "#257de0", "Finance_Insurance": "#008a17", "Mining_Oil_Gas": "#ec4647",
    "Manufacturing": "#00b894", "Accommodation_Food_Services": "#f2a600",
}
INK, INK_2, MUTED, LIGHT, ACCENT = "#191919", "#666666", "#a3a3a3", "#d9d9d9", "#6a4ce2"
MODEL_COLORS = {"hgb": PALETTE["blue_main"], "rf": PALETTE["blue_secondary"], "ridge": PALETTE["teal"],
                "base_sector_state": PALETTE["red_strong"], "base_sector": PALETTE["red_2"]}
MODEL_SHORT = {"hgb": "Gradient boosting", "rf": "Random forest", "ridge": "Ridge",
               "base_sector_state": "Sector×state median", "base_sector": "Sector median"}
COL, FULL = 3.33, 7.0  # inches: one column, full width
HS = 1.0                # height multiplier
SCALE = 1.0             # font multiplier for explicit text sizes


def fs(size: float) -> float:
    return size * SCALE

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 6,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.8,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.handlelength": 1.6, "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "savefig.dpi": 300, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}
# =============================================================================


def _short(label: str) -> str:
    return C.FOCUS_SECTORS[label]["short"] if label in C.FOCUS_SECTORS else C.SECTOR_NAMES[label]


def _panel(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter})  {title}", loc="left", fontsize=fs(8), fontweight="bold", color=INK)


def _money(v, _=None) -> str:
    return f"${v / 1000:g}k" if v >= 1000 else f"${v:g}"


def _save(fig, name: str) -> list:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = OUT / f"{name}.{ext}"
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


def _pct(v: float, d: int = 1) -> str:
    """Signed percent with a typographic minus."""
    return f"{v:+.{d}f}%".replace("-", "\u2212")


def _repel(ys: list[float], gap: float) -> list[float]:
    """1-D label repel: spread sorted positions until neighbours are at least `gap` apart."""
    order = np.argsort(ys)
    pos = np.array(ys, dtype=float)[order]
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap:
                push = (gap - (pos[i] - pos[i - 1])) / 2
                pos[i - 1] -= push
                pos[i] += push
                moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out.tolist()


def _dumbbell_key(ax, x_county: float, x_worker: float, y: float) -> None:
    """Direct labels above the top row instead of a legend box (never collides with data)."""
    ax.text(x_county, y + 0.42, "county", ha="center", va="bottom", fontsize=fs(6.0), color=INK_2)
    ax.text(x_worker, y + 0.42, "worker", ha="center", va="bottom", fontsize=fs(6.0), color=INK_2)


def _hgrid(ax, axis="y"):
    ax.grid(axis=axis, color="#ececec", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


# ============================================================================ Figure 1 (teaser)
def teaser_a(ax):
    """Time: the average rises as jobs vanish (composition)."""
    w = data.ts()
    s = w.loc["2019-07-01":"2021-06-01", ["Avg_Hourly_Earnings_Private", "Total_Nonfarm_Payrolls_k"]]
    idx = 100 * s / s.loc["2020-02-01"]
    ax.axvspan(pd.Timestamp("2020-03-16"), pd.Timestamp("2020-04-16"), color="#f1f1f1", zorder=0)
    ax.plot(idx.index, idx["Avg_Hourly_Earnings_Private"], color=INK, lw=1.8)
    ax.plot(idx.index, idx["Total_Nonfarm_Payrolls_k"], color=PALETTE["red_strong"], lw=1.8)
    ax.axhline(100, color=MUTED, lw=0.7, zorder=1)
    a = idx.loc["2020-04-01"]
    ax.annotate(f"Avg. hourly earnings\n{_pct(a.iloc[0] - 100)} vs Feb", (pd.Timestamp("2020-04-01"), a.iloc[0]),
                xytext=(pd.Timestamp("2020-06-20"), 108.3), fontsize=fs(6.8), color=INK,
                arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.6))
    ax.annotate(f"Payroll jobs\n{_pct(a.iloc[1] - 100)}", (pd.Timestamp("2020-04-01"), a.iloc[1]),
                xytext=(pd.Timestamp("2020-07-15"), 87.0), fontsize=fs(6.8), color=PALETTE["red_strong"],
                arrowprops=dict(arrowstyle="-", color=PALETTE["red_strong"], lw=0.6))
    ax.set_ylim(83, 112)
    ax.set_ylabel("Index (Feb 2020 = 100)")
    ax.xaxis.set_major_locator(FixedLocator([pd.Timestamp(f"{y}-01-01").toordinal() for y in (2020, 2021)]))
    ax.set_xticks([pd.Timestamp("2020-01-01"), pd.Timestamp("2021-01-01")], ["2020", "2021"])
    _panel(ax, "a", "Time: the average rises as jobs vanish")


def teaser_b(ax):
    """Place: typical county vs typical worker for the focus sectors and all industries."""
    g = data.table("task3_gap")
    order = ["Total_All_Industries", "Manufacturing", "Mining_Oil_Gas", "Accommodation_Food_Services",
             "Finance_Insurance", "Information_Tech_Media"]
    gg = g.set_index("industry_label").loc[order]
    gg = gg.sort_values("gap_pct")
    for i, (lab, r) in enumerate(gg.iterrows()):
        col = SECTOR.get(lab, INK_2)
        ax.plot([r["unweighted_median"], r["weighted_avg"]], [i, i], color=LIGHT, lw=3.2, solid_capstyle="round",
                zorder=1)
        ax.scatter(r["unweighted_median"], i, s=26, facecolor="white", edgecolor=col, lw=1.4, zorder=3)
        ax.scatter(r["weighted_avg"], i, s=30, color=col, edgecolor="white", lw=0.6, zorder=3)
        ax.text(r["weighted_avg"] * 1.11, i, f"{r['gap_pct']:+.0f}%", va="center", fontsize=fs(6.8),
                color=INK, fontweight="bold" if lab == "Information_Tech_Media" else "normal")
    ax.set_yticks(range(len(gg)), [_short(l) if l != "Total_All_Industries" else "All industries*" for l in gg.index])
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([500, 1000, 2000, 4000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(_money))
    ax.set_xlim(330, 6200)
    ax.set_ylim(-0.6, len(gg) - 0.1)
    ax.set_xlabel("Average weekly wage, 2024 (log scale)")
    _hgrid(ax, "x")
    top = gg.iloc[-1]
    _dumbbell_key(ax, top["unweighted_median"], top["weighted_avg"], len(gg) - 1)
    _panel(ax, "b", "Place: county vs worker averages")


def teaser_c(ax):
    """Rank reversal across all 19 private sectors."""
    g = data.table("task3_gap")
    sec = g[g["industry_label"] != "Total_All_Industries"].set_index("industry_label")
    rc = sec["unweighted_median"].rank(ascending=False)
    rw = sec["weighted_avg"].rank(ascending=False)
    foc = [lab for lab in sec.index if lab in SECTOR]
    # labels never touch: spread the left-hand label positions (ranks 6 and 7 are neighbours)
    ly = dict(zip(foc, _repel([rc[lab] for lab in foc], 1.1), strict=True))
    for lab in sec.index:
        is_foc = lab in SECTOR
        ax.plot([0, 1], [rc[lab], rw[lab]], color=SECTOR.get(lab, LIGHT), lw=1.8 if is_foc else 0.9,
                zorder=3 if is_foc else 1, marker="o", ms=3 if is_foc else 2, mec="white", mew=0.4)
        if is_foc:
            ax.text(-0.06, ly[lab], f"{_short(lab)} {int(rc[lab])}", ha="right", va="center", fontsize=fs(6.6), color=INK)
            ax.text(1.06, rw[lab], f"{int(rw[lab])}", ha="left", va="center", fontsize=fs(6.6), color=INK)
    ax.set_ylim(19.6, 0.4)
    ax.set_xlim(-0.95, 1.25)
    ax.set_xticks([0, 1], ["Rank by\ncounty", "Rank by\nworker"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    _panel(ax, "c", "Ranking flips (19 sectors)")


def fig_teaser():
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2 * HS), gridspec_kw={"width_ratios": [1.05, 1.15, 1.0]})
    teaser_a(axes[0])
    teaser_b(axes[1])
    teaser_c(axes[2])
    fig.tight_layout(pad=0.4, w_pad=1.0)
    return _save(fig, "fig1_teaser")


# ============================================================================ Act 1: time
def time_a(ax):
    """Wages vs prices since Jan 2019."""
    w = data.ts()
    cols = {"Avg_Hourly_Earnings_Private": ("Earnings", INK, 1.8), "CPI_All_Items": ("All prices", MUTED, 1.4),
            "CPI_Shelter": ("Shelter", ACCENT, 1.4), "CPI_Food": ("Food", PALETTE["teal"], 1.4)}
    s = w.loc["2019-01-01":, list(cols)]
    idx = 100 * s / s.iloc[0]
    ends = []
    for c, (name, col, lw) in cols.items():
        v = idx[c]
        ax.plot(v.index, v, color=col, lw=lw)
        last = v.dropna()
        ends.append((last.index[-1], last.iloc[-1], name, col))
    for (x, y0, name, col), y1 in zip(ends, _repel([e[1] for e in ends], 3.4), strict=True):
        x1 = pd.Timestamp("2026-04-01")
        ax.plot([x, x1], [y0, y1], color=col, lw=0.5)
        ax.text(x1 + pd.Timedelta(days=25), y1, f"{name} {_pct(y0 - 100, 0)}", fontsize=fs(6.4), va="center", color=INK)
    ax.axvspan(pd.Timestamp("2025-09-16"), pd.Timestamp("2025-10-16"), color="#eeeeee", zorder=0)
    ax.set_ylabel("Index (Jan 2019 = 100)")
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (2019, 2022, 2025)], ["2019", "2022", "2025"])
    ax.set_xlim(pd.Timestamp("2018-11-01"), pd.Timestamp("2028-06-01"))
    import matplotlib.dates as mdates
    ax.spines["bottom"].set_bounds(mdates.date2num(pd.Timestamp("2018-11-01")), mdates.date2num(pd.Timestamp("2025-12-31")))
    _hgrid(ax)
    _panel(ax, "a", "Pay vs prices since 2019")


def time_b(ax):
    """Real pay change 2019 -> 2025 by CES series."""
    from .viz.time import REAL_SERIES
    w = data.ts()
    annual = w[list(REAL_SERIES)].groupby(w.index.year).mean()
    chg = (100 * (annual.loc[2025] / annual.loc[2019] - 1)).sort_values()
    labels = [REAL_SERIES[c][0] for c in chg.index]
    sector_by_metric = {f"Real_{m['ces_metric']}": l for l, m in C.FOCUS_SECTORS.items()}
    colors = [SECTOR.get(sector_by_metric.get(c, ""), INK_2 if "Nonsup" in c else INK) for c in chg.index]
    ax.barh(range(len(chg)), chg.values, color=colors, height=0.62, edgecolor="none", zorder=2)
    for i, v in enumerate(chg.values):
        ax.text(max(v, 0) + 0.35, i, _pct(v), va="center", ha="left", fontsize=fs(6.6), color=INK)
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.set_yticks(range(len(chg)), labels)
    ax.set_xlim(min(chg.min(), 0) - 0.8, chg.max() + 4.2)
    ax.set_xlabel("Real hourly pay, 2019→2025 (%)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _panel(ax, "b", "Lowest-paid supersector gained most")


def time_c(ax):
    """Quits vs layoffs (millions of workers per month)."""
    w = data.ts()
    j = w.loc["2015-01-01":, ["JOLTS_Quits_k", "JOLTS_Layoffs_Discharges_k"]] / 1000
    ax.plot(j.index, j["JOLTS_Quits_k"], color=ACCENT, lw=1.6)
    ax.plot(j.index, j["JOLTS_Layoffs_Discharges_k"], color=MUTED, lw=1.3)
    pk = j["JOLTS_Quits_k"].idxmax()
    ax.scatter([pk], [j.loc[pk, "JOLTS_Quits_k"]], s=14, color=ACCENT, zorder=3)
    ax.text(pk - pd.Timedelta(days=60), j.loc[pk, "JOLTS_Quits_k"] + 0.4,
            f"Quits peak {j.loc[pk, 'JOLTS_Quits_k']:.1f}M ({pk:%b %Y})", fontsize=fs(6.4), ha="left",
            va="bottom", color=INK)
    sp = j["JOLTS_Layoffs_Discharges_k"].idxmax()
    ax.text(sp + pd.Timedelta(days=60), 6.9, f"↑ Layoffs {j.loc[sp, 'JOLTS_Layoffs_Discharges_k']:.1f}M ({sp:%b %Y})",
            fontsize=fs(6.0), ha="left", va="top", color=INK_2)
    ax.text(pd.Timestamp("2016-01-01"), 1.25, "Layoffs", fontsize=fs(6.6), color=INK_2)
    ax.text(pd.Timestamp("2016-01-01"), 3.95, "Quits", fontsize=fs(6.6), color=ACCENT)
    ax.set_ylim(0, 7.0)
    ax.set_ylabel("Workers per month (millions)")
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (2016, 2020, 2024)], ["2016", "2020", "2024"])
    _hgrid(ax)
    _panel(ax, "c", "Quitting gave workers leverage")


def fig_time():
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.15 * HS), gridspec_kw={"width_ratios": [1.3, 1.0, 0.95]})
    time_a(axes[0])
    time_b(axes[1])
    time_c(axes[2])
    fig.tight_layout(pad=0.4, w_pad=2.2)
    return _save(fig, "fig_time")


# ============================================================================ Act 2: place
def place_a(ax):
    """Concentration curves: cumulative payroll share by county rank."""
    q, tot = data.table("qcew_county"), data.table("qcew_county_total")
    curves = [("Total_All_Industries", tot)] + [(l, q[q["industry_label"] == l]) for l in C.FOCUS_SECTORS]
    for lab, d in curves:
        pay = d.sort_values("total_annual_wages", ascending=False)["total_annual_wages"].to_numpy()
        share = 100 * np.cumsum(pay) / pay.sum()
        rank = np.arange(1, len(pay) + 1)
        n_half = int((share < 50).sum() + 1)
        is_tot = lab == "Total_All_Industries"
        col = MUTED if is_tot else SECTOR[lab]
        name = ("All industries*" if is_tot else _short(lab)) + f" ({n_half})"
        ax.plot(rank, share, color=col, lw=1.3 if is_tot else 1.7, label=name, ls="--" if is_tot else "-")
        ax.scatter([n_half], [share[n_half - 1]], s=14, color=col, edgecolor="white", lw=0.5, zorder=3)
    ax.axhline(50, color=INK_2, lw=0.6)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300, 1000, 3000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(0.85, 3300)
    ax.set_ylim(0, 101)
    ax.set_xlabel("Counties ranked by sector payroll (log scale)")
    ax.set_ylabel("Cumulative share of payroll (%)")
    _hgrid(ax)
    ax.legend(title="Counties paying half", title_fontsize=fs(6.8), loc="lower right", fontsize=fs(6.6))
    _panel(ax, "a", "Pay concentrates in a few counties")


def place_b(ax):
    """All 19 sectors: typical county vs typical worker, sorted by gap."""
    g = data.table("task3_gap")
    sec = g[g["industry_label"] != "Total_All_Industries"].sort_values("gap_pct")
    for i, (_, r) in enumerate(sec.iterrows()):
        lab = r["industry_label"]
        col = SECTOR.get(lab, INK_2)
        ax.plot([r["unweighted_median"], r["weighted_avg"]], [i, i], color=LIGHT, lw=2.6, zorder=1)
        ax.scatter(r["unweighted_median"], i, s=16, facecolor="white", edgecolor=col, lw=1.1, zorder=3)
        ax.scatter(r["weighted_avg"], i, s=18, color=col, zorder=3)
        ax.text(5900, i, _pct(r["gap_pct"], 0), va="center", ha="right", fontsize=fs(6.3),
                color=INK, fontweight="bold" if lab in SECTOR else "normal")
    ax.set_yticks(range(len(sec)), [_short(l) for l in sec["industry_label"]], fontsize=fs(6.6))
    for t, lab in zip(ax.get_yticklabels(), sec["industry_label"], strict=True):
        t.set_fontweight("bold" if lab in SECTOR else "normal")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([500, 1000, 2000, 4000]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(_money))
    ax.set_xlim(330, 6000)
    ax.set_ylim(-0.7, len(sec) + 0.15)
    top = sec.iloc[-1]
    _dumbbell_key(ax, top["unweighted_median"], top["weighted_avg"], len(sec) - 1)
    ax.set_xlabel("Average weekly wage, 2024 (log scale)")
    ax.text(5900, len(sec) - 0.58, "gap", ha="right", va="bottom", fontsize=fs(6.0), color=INK_2)
    ax.tick_params(axis="y", length=0)
    _hgrid(ax, "x")
    _panel(ax, "b", "The gap in every private sector")


def fig_place():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.9 * HS), gridspec_kw={"width_ratios": [1.0, 1.05]})
    place_a(axes[0])
    place_b(axes[1])
    fig.tight_layout(pad=0.4, w_pad=1.4)
    return _save(fig, "fig_place")


# ============================================================================ Act 3: position
def occupation_correlations(min_metros: int = 20) -> pd.DataFrame:
    msa = data.table("oews_msa_detailed")
    d = msa[(msa["tot_emp"] >= C.MIN_MSA_EMP) & msa["loc_quotient"].gt(0) & msa["metro_pay_premium_pct"].notna()]
    rows = []
    for occ, x in d.groupby("occ_code"):
        if len(x) >= min_metros:
            rows.append({"occ_code": occ, "title": x["occ_title_clean"].iloc[0] if "occ_title_clean" in x else occ,
                         "n": len(x), "r": float(np.corrcoef(np.log10(x["loc_quotient"]),
                                                             x["metro_pay_premium_pct"])[0, 1])})
    return pd.DataFrame(rows)


def position_a(ax):
    """Within-occupation pay ladders (P90/P10) by occupation family."""
    nat = data.table("oews_nat_detailed")
    fam = ["15", "13", "29", "47", "51", "35"]
    d = nat[nat["spread_ratio"].notna()].assign(maj=lambda x: x["occ_code"].str[:2])
    rng = np.random.default_rng(0)
    for i, m in enumerate(fam):
        v = d.loc[d["maj"] == m, "spread_ratio"].to_numpy()
        y = i + rng.uniform(-0.22, 0.22, len(v))
        ax.scatter(v, y, s=5, color=INK_2, alpha=0.45, lw=0, zorder=2)
        med = np.median(v)
        ax.plot([med, med], [i - 0.33, i + 0.33], color=ACCENT, lw=2, zorder=3)
        ax.text(4.55, i, f"{med:.1f}×", va="center", ha="right", fontsize=fs(6.6), color=INK)
    ax.set_yticks(range(len(fam)), [C.SOC_MAJOR_NAMES[m].replace(" & ", " &\n", 1)
                                    if len(C.SOC_MAJOR_NAMES[m]) > 18 else C.SOC_MAJOR_NAMES[m] for m in fam],
                  fontsize=fs(6.4))
    ax.set_xlim(1, 4.6)
    ax.set_xlabel("90th / 10th percentile pay ratio")
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    _hgrid(ax, "x")
    _panel(ax, "a", "Pay ladders inside one job")


def position_b(ax):
    """The clustering premium for software developers across metros."""
    msa = data.table("oews_msa_detailed")
    s = msa[(msa["occ_code"] == "15-1252") & (msa["tot_emp"] >= C.MIN_MSA_EMP) & msa["loc_quotient"].gt(0)
            & msa["metro_pay_premium_pct"].notna()]
    lx = np.log10(s["loc_quotient"])
    size = 4 + 60 * np.sqrt(s["tot_emp"] / s["tot_emp"].max())
    ax.scatter(s["loc_quotient"], s["metro_pay_premium_pct"], s=size, color=SECTOR["Information_Tech_Media"],
               alpha=0.45, edgecolor="white", lw=0.4, zorder=2)
    b1, b0 = np.polyfit(lx, s["metro_pay_premium_pct"], 1)
    xs = np.linspace(lx.min(), lx.max(), 30)
    r = np.corrcoef(lx, s["metro_pay_premium_pct"])[0, 1]
    ax.plot(10 ** xs, b0 + b1 * xs, color=INK, lw=1.4, zorder=3)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.set_xlabel("Location quotient (log scale)")
    ax.set_ylabel("Pay premium vs U.S. median (%)")
    top = s.loc[s["metro_pay_premium_pct"].idxmax()]
    ax.annotate("San Jose", (top["loc_quotient"], top["metro_pay_premium_pct"]), xytext=(-6, -2),
                textcoords="offset points", ha="right", va="center", fontsize=fs(6.4), color=INK)
    ax.text(0.04, 0.95, f"Software developers\n{len(s)} metros, r = {r:.2f}", transform=ax.transAxes,
            fontsize=fs(6.6), va="top", color=INK)
    _hgrid(ax)
    _panel(ax, "b", "Clustering pays for developers")


def position_c(ax):
    """... but not in general: LQ-premium correlation across occupations."""
    cr = occupation_correlations()
    ax.hist(cr["r"], bins=np.arange(-0.8, 0.85, 0.08), color=PALETTE["neutral"], edgecolor="white", lw=0.5, zorder=2)
    med = cr["r"].median()
    ax.axvline(med, color=INK, lw=1.2)
    ax.text(med + 0.03, ax.get_ylim()[1] * 1.0, f"median r = {med:+.2f}".replace("-", "\u2212"), ha="left",
            va="top", fontsize=fs(6.5), bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    dev = cr.loc[cr["occ_code"] == "15-1252", "r"]
    if len(dev):
        ax.annotate("Software\ndevelopers", (dev.iloc[0], 0.5), xytext=(dev.iloc[0], ax.get_ylim()[1] * 0.55),
                    ha="center", fontsize=fs(6.4), color=SECTOR["Information_Tech_Media"],
                    arrowprops=dict(arrowstyle="-", color=SECTOR["Information_Tech_Media"], lw=0.7))
    ax.set_xlabel(f"Correlation of log LQ and premium\n({len(cr)} occupations in ≥ 20 metros)")
    ax.set_ylabel("Occupations")
    _hgrid(ax)
    _panel(ax, "c", "…but not for most occupations")


def fig_position():
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2 * HS), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    position_a(axes[0])
    position_b(axes[1])
    position_c(axes[2])
    fig.tight_layout(pad=0.4, w_pad=1.2)
    return _save(fig, "fig_position")


# ============================================================================ model: main results
def model_a(ax):
    """Held-out RMSE with county-bootstrap 95% CI; hollow = grouped-CV estimate."""
    ci = pd.read_csv(EXP / "bootstrap_ci.csv")
    cv = pd.read_csv(C.MODELS_DIR / "cv_results.csv").set_index("key")
    order = ["base_sector", "base_sector_state", "ridge", "rf", "hgb"]
    r = ci[ci["metric"] == "rmse_log"].set_index("key").loc[order]
    for i, k in enumerate(order):
        col = MODEL_COLORS[k]
        ax.plot([r.loc[k, "ci_lo"], r.loc[k, "ci_hi"]], [i, i], color=col, lw=2.2, solid_capstyle="butt", zorder=2)
        ax.scatter(r.loc[k, "estimate"], i, s=30, color=col, edgecolor="black", lw=0.6, zorder=3)
        ax.scatter(cv.loc[k, "cv_rmse_log"], i + 0.28, s=16, facecolor="white", edgecolor=col, lw=1.0, zorder=3)
        ax.text(r.loc[k, "ci_hi"] + 0.003, i, f"{r.loc[k, 'estimate']:.3f}", va="center", fontsize=fs(6.6),
                fontweight="bold" if k == "hgb" else "normal")
    ax.set_yticks(range(len(order)), [MODEL_SHORT[k] for k in order])
    ax.set_xlabel("RMSE on 626 unseen counties (log wage)")
    ax.tick_params(axis="y", length=0)
    _hgrid(ax, "x")
    ax.set_xlim(0.215, 0.335)  # marker key lives in the caption (filled = held out + 95% CI, hollow = CV)
    _panel(ax, "a", "Main result (lower is better)")


def model_b(ax):
    """Ablation: RMSE increase when a feature group is removed."""
    ab = pd.read_csv(EXP / "ablation.csv")
    a = ab.iloc[1:].copy()
    a = a[a["dropped"] != "all 5 structural features"]  # a different experiment (kept in the table, not ranked here)
    a["name"] = a["dropped"].replace({"all 5 structural features": "All 5 structural\nfeatures",
                                      "Sector scale in county": "Sector scale",
                                      "County size and density": "County size & density"})
    a = a.sort_values("delta")
    y = np.arange(len(a))
    ax.barh(y, a["delta"], color=PALETTE["blue_secondary"], alpha=0.85, height=0.6, edgecolor="black", lw=0.6, zorder=2)
    ax.errorbar(a["delta"], y, xerr=[a["delta"] - a["ci_lo"], a["ci_hi"] - a["delta"]], fmt="none", ecolor=INK,
                elinewidth=0.8, capsize=1.8, zorder=3)
    ax.set_xscale("function", functions=(lambda v: np.sign(v) * np.sqrt(np.abs(v)),
                                         lambda v: np.sign(v) * np.square(v)))
    ax.xaxis.set_major_locator(FixedLocator([0, 0.01, 0.05, 0.1, 0.2]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:g}".lstrip("0")))
    for yi, (_, rr) in zip(y, a.iterrows(), strict=True):
        ax.text(max(rr["ci_hi"], 0) + 0.004 + 0.06 * max(rr["ci_hi"], 0), yi, f"+{rr['delta']:.3f}",
                va="center", fontsize=fs(6.4))
    ax.set_yticks(y, ["w/o " + n if not n.startswith("All") else "w/o all 5 structural" for n in a["name"]],
                  fontsize=fs(6.5))
    ax.set_xlim(-0.0025, 0.3)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_xlabel("RMSE increase when removed (√ scale)")
    ax.tick_params(axis="y", length=0)
    _hgrid(ax, "x")
    _panel(ax, "b", "Ablation by feature group")


def model_c(ax):
    """Learning curve over training counties."""
    lc = pd.read_csv(EXP / "learning_curve.csv")
    m = lc.groupby(["key", "n_counties"])["rmse_log"].agg(["mean", "min", "max"]).reset_index()
    for k in ["base_sector_state", "ridge", "hgb"]:
        d = m[m["key"] == k]
        ax.fill_between(d["n_counties"], d["min"], d["max"], color=MODEL_COLORS[k], alpha=0.15, lw=0)
        ax.plot(d["n_counties"], d["mean"], color=MODEL_COLORS[k], marker="o", ms=2.8, lw=1.5, label=MODEL_SHORT[k])
        last = d.iloc[-1]
        ax.text(last["n_counties"] * 1.12, last["mean"], {"base_sector_state": "Sector×state\nmedian", "ridge": "Ridge",
                                                         "hgb": "Gradient\nboosting"}[k],
                va="center", fontsize=fs(6.2), color=MODEL_COLORS[k], linespacing=0.95)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([125, 500, 2500]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.set_xlabel("Training counties (log scale)")
    ax.set_ylabel("Held-out RMSE")
    ax.set_xlim(100, 9000)
    ax.spines["bottom"].set_bounds(100, 2600)
    _hgrid(ax)
    _panel(ax, "c", "Learning curve")


def fig_model():
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.15 * HS), gridspec_kw={"width_ratios": [1.1, 1.05, 1.0]})
    model_a(axes[0])
    model_b(axes[1])
    model_c(axes[2])
    fig.tight_layout(pad=0.4, w_pad=1.0)
    return _save(fig, "fig_model")


# ============================================================================ model: diagnostics
def diag_a(ax):
    """Predicted vs actual weekly wage on held-out counties."""
    te = pd.read_parquet(C.MODELS_DIR / "test_predictions.parquet")
    yv, pv = np.exp(te["y_log"]), np.exp(te["hgb"])
    hb = ax.hexbin(yv, pv, xscale="log", yscale="log", gridsize=34, mincnt=1, cmap="Blues", bins="log",
                   linewidths=0.1, extent=(np.log10(150), np.log10(6000), np.log10(150), np.log10(6000)))
    hb.set_edgecolor("face")
    lim = np.array([150, 6000])
    ax.plot(lim, lim, color=INK, lw=0.8)
    ax.fill_between(lim, lim / 1.2, lim * 1.2, color=INK, alpha=0.07, lw=0)
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_locator(FixedLocator([200, 500, 1000, 2000, 5000]))
        a_.set_minor_locator(NullLocator())
        a_.set_major_formatter(FuncFormatter(_money))
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("Actual weekly wage")
    ax.set_ylabel("Predicted")
    ax.text(0.04, 0.96, "shaded: ±20%", transform=ax.transAxes, fontsize=fs(6.3), va="top", color=INK_2)
    _panel(ax, "a", "Held-out fit")


def diag_b(ax):
    """Calibration of interval coverage: per-sector vs pooled intervals."""
    cal = pd.read_csv(EXP / "calibration.csv")
    for kind, col, mk in [("per sector (ours)", PALETTE["blue_main"], "o"), ("pooled", PALETTE["red_strong"], "s")]:
        d = cal[cal["kind"] == kind]
        ax.vlines(100 * d["level"] + (0.9 if kind == "pooled" else -0.9), 100 * d["sector_cov_min"],
                  100 * d["sector_cov_max"], color=col, lw=1.0, alpha=0.6)
        ax.plot(100 * d["level"] + (0.9 if kind == "pooled" else -0.9), 100 * d["coverage"], color=col, marker=mk,
                ms=3.2, lw=1.2, label="Per-sector" if kind.startswith("per") else "Pooled")
    ax.plot([45, 100], [45, 100], color=MUTED, lw=0.7, ls="--")
    ax.set_xlim(45, 99)
    ax.set_ylim(25, 100)
    ax.set_xlabel("Nominal coverage (%)")
    ax.set_ylabel("Empirical coverage (%)")
    ax.legend(loc="lower right", fontsize=fs(6.3), title="bars: sector range", title_fontsize=fs(6.0))
    _hgrid(ax)
    _panel(ax, "b", "Interval calibration")


def fig_diagnostics():
    pdp = pd.read_csv(EXP / "partial_dependence.csv")
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.95 * HS), gridspec_kw={"width_ratios": [1.05, 1.0, 1.0, 1.0]})
    diag_a(axes[0])
    diag_b(axes[1])

    # (c, d) partial dependence
    for ax, f, letter, title, unit in [(axes[2], "log_workers_per_estab", "c", "Workplace size", "Workers per establishment"),
                                       (axes[3], "log_job_density", "d", "Job density", "Jobs per sq. mile")]:
        d = pdp[pdp["feature"] == f]
        ax.plot(d["x"], d["effect_pct"], color=PALETTE["blue_main"], lw=1.7)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50] if letter == "c" else [1, 10, 100, 1000]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
        ax.set_xlabel(f"{unit} (log)")
        ax.set_ylabel("Effect on predicted wage (%)" if letter == "c" else "")
        _hgrid(ax)
        _panel(ax, letter, "PD: " + title.lower())
    fig.tight_layout(pad=0.4, w_pad=0.9)
    return _save(fig, "fig_diagnostics")


# ============================================================================ appendix: error by sector
def fig_error_by_sector():
    te = pd.read_parquet(C.MODELS_DIR / "test_predictions.parquet")
    te["ape"] = 100 * (np.exp(te["hgb"]) / np.exp(te["y_log"]) - 1)
    st = te.groupby("industry_label")["ape"].agg(
        q10=lambda v: v.quantile(0.1), q25=lambda v: v.quantile(0.25), med="median",
        q75=lambda v: v.quantile(0.75), q90=lambda v: v.quantile(0.9),
        width=lambda v: v.quantile(0.9) - v.quantile(0.1)).sort_values("width")
    fig, ax = plt.subplots(figsize=(COL, 3.3 * HS))
    for i, (lab, r) in enumerate(st.iterrows()):
        col = SECTOR.get(lab, MUTED)
        ax.plot([r["q10"], r["q90"]], [i, i], color=col, lw=0.9)
        ax.add_patch(plt.Rectangle((r["q25"], i - 0.3), r["q75"] - r["q25"], 0.6, facecolor=col, alpha=0.55,
                                   edgecolor=col, lw=0.6))
        ax.plot([r["med"], r["med"]], [i - 0.3, i + 0.3], color=INK, lw=1.1)
    ax.axvline(0, color=INK_2, lw=0.6)
    ax.set_yticks(range(len(st)), [_short(l) for l in st.index], fontsize=fs(6.5))
    for t, lab in zip(ax.get_yticklabels(), st.index, strict=True):
        t.set_fontweight("bold" if lab in SECTOR else "normal")
    ax.set_xlabel("Prediction error on unseen counties (%)\nbox: 25–75th pct · whiskers: 10–90th")
    ax.tick_params(axis="y", length=0)
    _hgrid(ax, "x")
    fig.tight_layout(pad=0.3)
    return _save(fig, "fig_error_by_sector")


ALL = [fig_teaser, fig_time, fig_place, fig_position, fig_model, fig_diagnostics, fig_error_by_sector]


def build_all() -> list:
    plt.rcParams.update(RC)
    out = []
    for f in ALL:
        out += f()
        print("wrote", f.__name__)
    stats = {"occupation_corr": occupation_correlations()["r"].describe().round(4).to_dict()}
    (OUT / "figure_stats.json").write_text(json.dumps(stats, indent=2))
    return out


if __name__ == "__main__":
    build_all()
