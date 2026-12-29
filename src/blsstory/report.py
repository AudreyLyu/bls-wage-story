"""
Generate the LaTeX tables and number macros used by the report, straight from
data/processed and models/, so no number in the PDF is typed by hand.

    python -m blsstory.report        (or: make report-tables; `make report` also compiles)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config as C
from . import data

OUT = C.PROJECT_ROOT / "reports" / "generated"


def tex(s) -> str:
    """Escape a value for LaTeX text mode."""
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}"),
                 ("×", r"$\times$"), ("−", "--"), ("–", "--"), ("→", r"$\rightarrow$"), ("≥", r"$\geq$")]:
        s = s.replace(a, b)
    return s


def signed(v: float, d: int = 1, pct: bool = True) -> str:
    """+3.5\\% / $-$5.7\\% with a real minus sign in LaTeX."""
    t = f"{v:+.{d}f}" + (r"\%" if pct else "")
    return t.replace("-", "$-$", 1) if v < 0 else t


def money(v, d=0) -> str:
    return r"\$" + f"{v:,.{d}f}"


def _write(name: str, body: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(body)
    return p


def _table(colspec: str, header: list[str], rows: list[list[str]], midrules: set[int] | None = None) -> str:
    lines = [r"\begin{tabular}{" + colspec + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        if midrules and i in midrules:
            lines.append(r"\midrule")
        lines.append(" & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- tables
CLEAN_SHORT = {  # concise treatment per step for the printed table (full text lives in cleaning_log.csv)
    "S1": "Keep NaN, flag, \\texttt{fill\\_method=None}, annotate charts",
    "S2": "Unit metadata, long$\\rightarrow$wide on a complete monthly index, rescale before comparing",
    "S3": "Select workbook by name; assert \\texttt{area\\_type == 4}; keep nonmetro separately",
    "S4": "String FIPS; drop \\texttt{(000|999)\\$} rows and territories; guard non-positive values",
    "S5": "Join Census 2024 boundaries (Connecticut planning regions) and names",
    "S6": "One \\texttt{o\\_group} level per table (detailed or major)",
    "S7": "Flag top-coding and pay basis; draw at ceiling; ratios as lower bounds",
    "S8a": "Flag robust wage outliers and small cells; keep them (they are real places)",
    "S8b": "Drop territory metros; employment floor + log axis for LQ",
    "S9": "Display names, regex MSA names, numeric months, 12 engineered features",
}


def cleaning_table() -> str:
    log = data.cleaning_log()
    rows = []
    for _, r in log.iterrows():
        treat = CLEAN_SHORT[r["step"]]
        rows.append([r["step"], tex(r["title"]), r"\texttt{" + tex(r["dataset"]).replace("bls\\_", "") + "}",
                     f"{r['rows_before']:,}", f"{r['rows_after']:,}", f"{r['affected']:,}", treat])
    R = r">{\raggedright\arraybackslash}"
    return _table(r"@{}l " + R + "p{2.9cm} " + R + r"p{2.3cm} r r r " + R + "p{5.3cm}@{}",
                  ["Step", "Problem found", "Dataset", "Rows in", "Rows out", "Affected", "Treatment"], rows)


def gap_table() -> str:
    g = data.table("task3_gap").copy()
    rb = pd.read_csv(EXP / "robust_task3.csv").set_index("industry_label")
    sec = g[g["industry_label"] != "Total_All_Industries"].copy()
    rc = sec.set_index("industry_label")["unweighted_median"].rank(ascending=False).astype(int)
    rw = sec.set_index("industry_label")["weighted_avg"].rank(ascending=False).astype(int)
    rows = []
    for _, r in g.iterrows():
        name = tex(r["sector"])
        if r["is_focus"]:
            name = r"\textbf{" + name + "}"
        lab = r["industry_label"]
        if lab == "Total_All_Industries":
            name += "$^{*}$"
        x = rb.loc[lab]
        rows.append([name, f"{r['n_counties']:,}", money(r["unweighted_median"]), money(r["unweighted_mean"]),
                     money(r["weighted_avg"]), money(x["worker_median"]), signed(r["gap_pct"], 0),
                     signed(x["weighting_pct"], 0), str(rc.get(lab, "--")), str(rw.get(lab, "--"))])
    return _table(r"@{}l r r r r r r r r r@{}",
                  ["Sector", "Counties", "County median", "County mean", "Worker mean", "Worker median", "Gap $g_s$",
                   "Weighting only", "Rank (county)", "Rank (worker)"], rows)


def reconcile_table() -> str:
    r = data.table("task3_reconcile_national").sort_values("diff_pct")
    rows = [[tex(x["sector"]), money(x["our_weighted_avg"]), money(x["official_us000_wkly"]),
             signed(x["diff_pct"]), f"{x['coverage_emp_pct']:.1f}\\%", f"{x['unknown_county_emp'] / 1e3:,.0f}k",
             f"{max(x['suppressed_emp'], 0) / 1e3:,.0f}k",
             money(x["suppressed_wkly"]) if x["suppressed_emp"] > 1000 else "--"] for _, x in r.iterrows()]
    return _table(r"@{}l r r r r r r r@{}",
                  ["Sector", "Ours", r"Official \texttt{US000}", "Diff.", "Coverage", "Unknown county",
                   "Suppressed (residual)", "Residual wage/wk"], rows)


def concentration_table() -> str:
    c = data.table("concentration").set_index("industry_label")
    order = ["Total_All_Industries"] + list(C.FOCUS_SECTORS)
    rows = [[tex(C.SECTOR_NAMES[k]), f"{c.loc[k, 'counties_for_half']:,}", f"{c.loc[k, 'top10_share_pct']:.0f}\\%",
             tex(c.loc[k, "top_county"]), f"{c.loc[k, 'top_county_share_pct']:.0f}\\%"] for k in order]
    return _table(r"@{}l r r l r@{}", ["Sector", "Counties for 50\\%", "Top-10 share", "Largest county", "Its share"],
                  rows, midrules={1})


def model_table() -> str:
    cv = pd.read_csv(C.MODELS_DIR / "cv_results.csv").set_index("key")
    t = pd.read_csv(C.MODELS_DIR / "test_metrics.csv")
    best = json.loads((C.MODELS_DIR / "model_card.json").read_text())["best_key"]
    rows = []
    for _, r in t.iterrows():
        name = tex(r["model"])
        if r["key"] == best:
            name = r"\textbf{" + name + " (selected)}"
        c = cv.loc[r["key"]]
        rows.append([name, f"{c['cv_rmse_log']:.3f} $\\pm$ {c['cv_rmse_log_sd']:.3f}", f"{r['rmse_log']:.3f}",
                     money(r["mae_usd"]), f"{r['r2_log']:.2f}", f"{r['median_ape_pct']:.1f}\\%",
                     f"{r['within_20pct']:.0f}\\%"])
    return _table(r"@{}l r r r r r r@{}",
                  ["Model", "CV RMSE (log)", "Test RMSE", "Test MAE/wk", r"Test $R^2$", "Median APE",
                   r"Within $\pm$20\%"], rows)


EXP = C.MODELS_DIR / "experiments"


def _ci(lo: float, hi: float, d: int = 3) -> str:
    return f"[{lo:.{d}f}, {hi:.{d}f}]".replace("-", "$-$")


def results_table() -> str:
    """Main result: held-out metrics with county-cluster bootstrap 95% CIs (one row per model)."""
    ci = pd.read_csv(EXP / "bootstrap_ci.csv").set_index(["key", "metric"])
    cv = pd.read_csv(C.MODELS_DIR / "cv_results.csv").set_index("key")
    names = {"base_sector": "Sector median", "base_sector_state": r"Sector $\times$ state median",
             "ridge": "Ridge regression", "rf": "Random forest", "hgb": "Gradient boosting (ours)"}
    def val(k: str, m: str, c: str = "estimate") -> float:
        return float(ci.loc[(k, m), c])

    def cell(k: str, m: str, d: int, bold: bool) -> str:
        v = f"{val(k, m):.{d}f}"
        return (r"\textbf{" + v + "}" if bold else v) + r" {\scriptsize " + _ci(val(k, m, "ci_lo"), val(k, m, "ci_hi"), d) + "}"

    rows = []
    for k in ["base_sector", "base_sector_state", "ridge", "rf", "hgb"]:
        b = k == "hgb"
        name = r"\textbf{" + names[k] + "}" if b else names[k]
        mae = money(val(k, "mae_usd"))
        rows.append([name, f"{cv.loc[k, 'cv_rmse_log']:.3f}", cell(k, "rmse_log", 3, b), cell(k, "r2_log", 2, b),
                     (r"\textbf{" + mae + "}" if b else mae) + r" {\scriptsize [" + money(val(k, "mae_usd", "ci_lo"))
                     + ", " + money(val(k, "mae_usd", "ci_hi")) + "]}", f"{val(k, 'within_20pct'):.0f}\\%"])
    return _table(r"@{}l r r r r r@{}", ["Model", "CV RMSE", r"RMSE {\scriptsize [95\% CI]}",
                                         r"$R^2$ {\scriptsize [95\% CI]}", r"MAE/wk {\scriptsize [95\% CI]}",
                                         r"$\pm$20\%"], rows, midrules={2})


def ablation_table() -> str:
    a = pd.read_csv(EXP / "ablation.csv")
    rows = []
    for _, r in a.iterrows():
        if r["dropped"] == "" or pd.isna(r["dropped"]):
            rows.append([r"Full model (7 features)", f"{r['rmse_log']:.4f}", "--", "--"])
        else:
            nm = "Sector and state only" if r["dropped"].startswith("all") else r"without " + tex(r["dropped"]).lower()
            rows.append([nm, f"{r['rmse_log']:.4f}", f"{r['delta']:+.4f}", _ci(r["ci_lo"], r["ci_hi"], 4)])
    return _table(r"@{}l r r r@{}", ["Variant (refit on training counties)", "RMSE", r"$\Delta$", "95\\% CI"], rows,
                  midrules={1, len(rows) - 1})


def protocol_table() -> str:
    p = pd.read_csv(EXP / "protocol.csv")
    p = p[~p["protocol"].str.contains("leaky")]
    rep = pd.read_csv(EXP / "robust_protocol_repeated.csv").groupby("protocol")["optimism_pct"].agg(["mean", "std"])
    keyrep = {"Random rows (5-fold)": "Random rows", "Grouped by county (5-fold, ours)": "Grouped by county"}
    rows = []
    for _, r in p.iterrows():
        k = keyrep.get(r["protocol"])
        five = (signed(rep.loc[k, "mean"]) + r" $\pm$ " + f"{rep.loc[k, 'std']:.1f}") if k else "--"
        rows.append([tex(r["protocol"]), f"{r['cv_rmse']:.4f} $\\pm$ {r['cv_sd']:.4f}", f"{r['heldout_rmse']:.4f}",
                     signed(r["optimism_pct"]), five])
    return _table(r"@{}l r r r r@{}", ["Validation scheme", r"CV RMSE ($\pm$ fold SD)", "Held-out RMSE",
                                       "CV optimism", r"Optimism, 5 splits"], rows)


def votes_table() -> str:
    """The thesis applied to the model: one vote per county-sector cell vs one vote per worker."""
    ww = pd.read_csv(EXP / "robust_worker_weighted.csv").set_index("key")
    names = {"base_sector": "Sector median", "base_sector_state": r"Sector $\times$ state median",
             "ridge": "Ridge regression", "rf": "Random forest", "hgb": r"\textbf{Gradient boosting}"}
    rows = [[names[k], f"{ww.loc[k, 'rmse_cell']:.3f}",
             f"{ww.loc[k, 'rmse_worker']:.3f} " + r"{\scriptsize " + _ci(ww.loc[k, "rmse_worker_lo"], ww.loc[k, "rmse_worker_hi"]) + "}",
             f"{ww.loc[k, 'mape_cell']:.1f}\\%", f"{ww.loc[k, 'mape_worker']:.1f}\\%"]
            for k in ["base_sector", "base_sector_state", "ridge", "rf", "hgb"]]
    return _table(r"@{}l r r r r@{}", ["Model", "RMSE (cell)", r"RMSE (worker) {\scriptsize [95\% CI]}",
                                       "MAPE (cell)", "MAPE (worker)"], rows, midrules={2})


# ----------------------------------------------------------------------------- macros
def macros() -> str:
    g = data.table("task3_gap").set_index("industry_label")
    con = data.table("concentration").set_index("industry_label")
    rec = data.table("task3_reconcile_national")
    card = json.loads((C.MODELS_DIR / "model_card.json").read_text())
    t = pd.read_csv(C.MODELS_DIR / "test_metrics.csv").set_index("key")
    cv = pd.read_csv(C.MODELS_DIR / "cv_results.csv").set_index("key")
    log = data.cleaning_log()
    w = data.ts()
    b, e = w.loc["2019-01-01"], w.loc["2025-12-01"]
    pct = lambda col: f"{100 * (e[col] / b[col] - 1):.0f}"
    tech = g.loc["Information_Tech_Media"]
    m = {
        "NCleanSteps": str(log["step"].str[:2].nunique()),
        "NCounties": f"{data.table('qcew_county_total')['area_fips'].nunique():,}",
        "NCountySectorRows": f"{len(data.table('qcew_county')):,}",
        "NMetros": f"{data.table('oews_msa_detailed')['area'].nunique():,}",
        "TechCounty": money(tech["unweighted_median"]), "TechWorker": money(tech["weighted_avg"]),
        "TechGap": f"{tech['gap_pct']:.0f}", "FinGap": f"{g.loc['Finance_Insurance', 'gap_pct']:.0f}",
        "MiningGap": f"{g.loc['Mining_Oil_Gas', 'gap_pct']:.0f}", "MfgGap": f"{g.loc['Manufacturing', 'gap_pct']:.0f}",
        "AllGap": f"{g.loc['Total_All_Industries', 'gap_pct']:.0f}",
        "TechHalf": str(con.loc["Information_Tech_Media", "counties_for_half"]),
        "AllHalf": str(con.loc["Total_All_Industries", "counties_for_half"]),
        "MfgHalf": str(con.loc["Manufacturing", "counties_for_half"]),
        "FinHalf": str(con.loc["Finance_Insurance", "counties_for_half"]),
        "MiningHalf": str(con.loc["Mining_Oil_Gas", "counties_for_half"]),
        "HospHalf": str(con.loc["Accommodation_Food_Services", "counties_for_half"]),
        "RecMin": signed(rec["diff_pct"].min(), 1, False), "RecMax": signed(rec["diff_pct"].max(), 1, False),
        "WagesSince": pct("Avg_Hourly_Earnings_Private"), "PricesSince": pct("CPI_All_Items"),
        "ShelterSince": pct("CPI_Shelter"),
        "BestModel": card["best_model"].replace(" (HistGB)", ""),
        "TestRtwo": f"{t.loc[card['best_key'], 'r2_log']:.2f}", "TestMAE": money(t.loc[card["best_key"], "mae_usd"]),
        "TestRMSE": f"{t.loc[card['best_key'], 'rmse_log']:.3f}",
        "CVRMSE": f"{cv.loc[card['best_key'], 'cv_rmse_log']:.3f}",
        "WithinTwenty": f"{t.loc[card['best_key'], 'within_20pct']:.0f}",
        "MedianAPE": f"{t.loc[card['best_key'], 'median_ape_pct']:.1f}",
        "BaseRtwo": f"{t.loc['base_sector_state', 'r2_log']:.2f}",
        "RMSEcut": f"{100 * (1 - t.loc[card['best_key'], 'rmse_log'] / t.loc['base_sector_state', 'rmse_log']):.0f}",
        "Coverage": f"{100 * card['interval']['test_coverage']:.1f}",
        "NTestCounties": str(card["n_test_counties"]), "NTrainCounties": f"{card['n_train_counties']:,}",
    }
    # ---- April 2020 composition effect (CES, Feb -> Apr 2020)
    f20, a20 = w.loc["2020-02-01"], w.loc["2020-04-01"]
    m.update({
        "AprPay": f"{100 * (a20['Avg_Hourly_Earnings_Private'] / f20['Avg_Hourly_Earnings_Private'] - 1):.1f}",
        "AprJobs": f"{100 * (1 - a20['Total_Nonfarm_Payrolls_k'] / f20['Total_Nonfarm_Payrolls_k']):.1f}",
        "AprJobsM": f"{(f20['Total_Nonfarm_Payrolls_k'] - a20['Total_Nonfarm_Payrolls_k']) / 1000:.1f}",
    })
    # ---- research experiments (blsstory.experiments)
    sm = json.loads((EXP / "summary.json").read_text())
    ab = pd.read_csv(EXP / "ablation.csv").set_index("dropped")
    lc = pd.read_csv(EXP / "learning_curve.csv")
    lcm = lc.groupby(["key", "frac"])["rmse_log"].mean()
    cal = pd.read_csv(EXP / "calibration.csv").set_index(["kind", "level"])
    pr = pd.read_csv(EXP / "protocol.csv").set_index("protocol")
    m.update({
        "Boot": f"{sm['B']:,}",
        "RMSECI": _ci(*sm["hgb_rmse_ci"]), "RtwoCI": _ci(*sm["hgb_r2_ci"], 2),
        "MAECI": f"[{money(sm['hgb_mae_ci'][0])}, {money(sm['hgb_mae_ci'][1])}]",
        "DeltaRF": f"{sm['delta_rf_rmse'][0]:.3f}", "DeltaRFCI": _ci(*sm["delta_rf_rmse"][1:]),
        "DeltaBase": f"{sm['delta_base_rmse'][0]:.3f}", "DeltaBaseCI": _ci(*sm["delta_base_rmse"][1:]),
        "DeltaBaseMAE": money(sm["delta_base_mae"][0]),
        "AblSector": f"{ab.loc['Sector', 'delta']:.3f}", "AblState": f"{ab.loc['State', 'delta']:.3f}",
        "AblStruct": f"{ab.loc['all 5 structural features', 'delta']:.3f}",
        "AblDensity": f"{ab.loc['County size and density', 'delta']:.4f}",
        "AblDensityCI": _ci(ab.loc["County size and density", "ci_lo"], ab.loc["County size and density", "ci_hi"], 4),
        "AblWorkplace": f"{ab.loc['Workplace size', 'delta']:.4f}",
        "LCsmall": f"{lcm[('hgb', 0.05)]:.3f}", "LCfull": f"{lcm[('hgb', 1.0)]:.3f}",
        "LCbaseSmall": f"{lcm[('base_sector_state', 0.05)]:.3f}", "LCbaseFull": f"{lcm[('base_sector_state', 1.0)]:.3f}",
        "LCridgeFull": f"{lcm[('ridge', 1.0)]:.3f}", "LCridgeSmall": f"{lcm[('ridge', 0.05)]:.3f}",
        "LCsmallN": f"{int(lc.loc[lc['frac'] == 0.05, 'n_counties'].iloc[0])}",
        "CalSectorMAD": f"{100 * cal.loc[('per sector (ours)', 0.8), 'sector_cov_mad']:.1f}",
        "CalPooledMAD": f"{100 * cal.loc[('pooled', 0.8), 'sector_cov_mad']:.1f}",
        "CalPooledMin": f"{100 * cal.loc[('pooled', 0.8), 'sector_cov_min']:.0f}",
        "CalPooledMax": f"{100 * cal.loc[('pooled', 0.8), 'sector_cov_max']:.0f}",
        "CalSectorMin": f"{100 * cal.loc[('per sector (ours)', 0.8), 'sector_cov_min']:.0f}",
        "CalSectorMax": f"{100 * cal.loc[('per sector (ours)', 0.8), 'sector_cov_max']:.0f}",
        "ProtoRandom": f"{pr.loc['Random rows (5-fold)', 'cv_rmse']:.3f}",
        "ProtoCounty": f"{pr.loc['Grouped by county (5-fold, ours)', 'cv_rmse']:.3f}",
        "ProtoState": f"{pr.loc['Grouped by state (5-fold)', 'cv_rmse']:.3f}",
        "ProtoRandomOpt": f"{pr.loc['Random rows (5-fold)', 'optimism_pct']:.1f}",
        "ProtoCountyOpt": f"{pr.loc['Grouped by county (5-fold, ours)', 'optimism_pct']:.1f}",
        "LeakCV": f"{pr.loc['Grouped by county + leaky county wage', 'cv_rmse']:.3f}",
        "LeakGain": f"{100 * (1 - pr.loc['Grouped by county + leaky county wage', 'cv_rmse'] / pr.loc['Grouped by county (5-fold, ours)', 'cv_rmse']):.0f}",
        "HeldoutRMSE": f"{sm['heldout_rmse']:.3f}",
    })
    # ---- robustness checks (blsstory.robustness)
    rb = json.loads((EXP / "robustness.json").read_text())
    t3 = pd.read_csv(EXP / "robust_task3.csv").set_index("industry_label")
    tech, occ, evc = rb["tech"], rb["occupations"], rb["error_vs_concentration"]
    ww = pd.read_csv(EXP / "robust_worker_weighted.csv").set_index("key")
    fam = pd.read_csv(EXP / "robust_occ_families.csv").set_index("family")["median_r"]
    pr = rb["protocol_repeated"]
    m.update({
        "TechSkew": f"{tech['skew_pct']:.0f}", "TechWeighting": f"{tech['weighting_pct']:.0f}",
        "TechWorkerMedian": money(tech["worker_median"]), "TechWorkerMedianGap": f"{tech['worker_median_gap_pct']:.0f}",
        "TechNfiftyUS": f"{tech['n50_us000']:.0f}", "TechTopSevenUS": f"{100 * tech['top7_share_us000']:.0f}",
        "TechDisclosed": f"{100 * tech['disclosed_share_of_us000']:.0f}",
        "SantaClaraUS": f"{100 * tech['top1_share_us000']:.0f}",
        "AgWeighting": signed(t3.loc["Agriculture_Forestry_Fishing", "weighting_pct"], 1, False),
        "AllNfiftyUS": f"{t3.loc['Total_All_Industries', 'n50_us000']:.0f}" if "Total_All_Industries" in t3.index else "--",
        "OccSigPos": str(occ["sig_pos"]), "OccSigNeg": str(occ["sig_neg"]), "OccN": str(occ["n"]),
        "OccSD": f"{occ['sd_r']:.2f}", "OccNoise": f"{occ['noise_sd']:.2f}", "DevRank": str(occ["dev_rank"]),
        "FamCompMath": signed(fam["Computer & Mathematical"], 2, False), "FamBusiness": signed(fam["Business & Financial"], 2, False),
        "FamHealth": signed(fam["Healthcare Practitioners"], 2, False), "FamInstall": signed(fam["Installation & Repair"], 2, False),
        "RhoGap": f"{evc['rho_gap']:.2f}", "PGap": f"{evc['p_gap']:.2f}", "RhoCell": signed(evc["rho_cell"], 2, False),
        "RhoPartial": f"{evc['rho_gap_partial']:.2f}", "PPartial": f"{evc['p_gap_partial']:.2f}",
        "WRMSEhgb": f"{ww.loc['hgb', 'rmse_worker']:.3f}", "WRMSEbase": f"{ww.loc['base_sector_state', 'rmse_worker']:.3f}",
        "WMAPEhgb": f"{ww.loc['hgb', 'mape_worker']:.1f}", "WMAPEbase": f"{ww.loc['base_sector_state', 'mape_worker']:.1f}",
        "WCut": f"{100 * (1 - ww.loc['hgb', 'rmse_worker'] / ww.loc['base_sector_state', 'rmse_worker']):.0f}",
        "CCut": f"{100 * (1 - ww.loc['hgb', 'rmse_cell'] / ww.loc['base_sector_state', 'rmse_cell']):.0f}",
        "RepRandom": signed(pr["Random rows"]["mean"], 1, False), "RepRandomSD": f"{pr['Random rows']['std']:.1f}",
        "RepCounty": signed(pr["Grouped by county"]["mean"], 1, False), "RepCountySD": f"{pr['Grouped by county']['std']:.1f}",
        "TechWeightingX": f"{1 + tech['weighting_pct'] / 100:.2f}",
        "ImpSector": f"{pd.read_csv(C.MODELS_DIR / 'importance.csv').set_index('feature').loc['industry_label', 'importance']:.2f}",
        "ImpState": f"{pd.read_csv(C.MODELS_DIR / 'importance.csv').set_index('feature').loc['state', 'importance']:.3f}",
    })
    # ---- concentration vs the change of vote, and the composition-fixed ECI check
    from scipy import stats

    from . import eci
    sec = t3.drop(index="Total_All_Industries", errors="ignore")
    r1, p1 = stats.spearmanr(sec["weighting_pct"], sec["n50_disclosed"])
    r2, p2 = stats.spearmanr(sec["weighting_pct"], sec["n50_us000"])
    ec = eci.compare(w)
    m.update({"RhoWN": signed(r1, 2, False), "RhoWNUS": signed(r2, 2, False), "PWN": f"{max(p1, p2):.3f}",
              "EciSame": f"{ec['eci']:.1f}", "AheSame": f"{ec['ahe']:.1f}", "CpiSame": f"{ec['cpi']:.1f}",
              "EciCovid": f"{ec['eci_2020q1_q2']:.1f}", "AheCovid": f"{ec['ahe_mar_jun_2020']:.1f}"})
    annual = w[["Real_AHE_Leisure_Hospitality", "Real_AHE_Information"]].groupby(w.index.year).mean()
    real = 100 * (annual.loc[2025] / annual.loc[2019] - 1)  # same rule as the A2 chart and Fig. 3b
    quits = w["JOLTS_Quits_k"].dropna()
    m.update({"LeisureRealGain": f"{real['Real_AHE_Leisure_Hospitality']:.1f}",
              "InfoRealGain": signed(real["Real_AHE_Information"], 1, False),
              "QuitsPeakM": f"{quits.max() / 1000:.1f}", "QuitsPeakDate": f"{quits.idxmax():%B %Y}"})
    return "% generated by blsstory.report: do not edit by hand\n" + "\n".join(
        rf"\newcommand{{\{k}}}{{{v}}}" for k, v in m.items()) + "\n"


def build() -> list[Path]:
    return [_write("macros.tex", macros()), _write("tab_cleaning.tex", cleaning_table()),
            _write("tab_gap.tex", gap_table()), _write("tab_reconcile.tex", reconcile_table()),
            _write("tab_concentration.tex", concentration_table()), _write("tab_models.tex", model_table()),
            _write("tab_results.tex", results_table()), _write("tab_ablation.tex", ablation_table()),
            _write("tab_protocol.tex", protocol_table()), _write("tab_votes.tex", votes_table())]


if __name__ == "__main__":
    for p in build():
        print("wrote", p.relative_to(C.PROJECT_ROOT))
