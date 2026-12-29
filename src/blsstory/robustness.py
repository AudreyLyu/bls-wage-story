"""
Robustness checks added after the first review round (run after `make experiments`):

    python -m blsstory.robustness        (part of `make experiments`)

R1  Decomposition of the county-worker gap: (1 + g) = (county mean / county median) x (worker mean / county mean),
    so the "one vote" change (weighting) is separated from the median-vs-mean change; plus the
    employment-weighted MEDIAN county wage (a "typical worker" that is not a mean).
R2  Concentration against the official national total (US000) instead of the disclosed counties only.
R3  Model scores with one vote per WORKER (employment-weighted) next to one vote per county-sector cell.
R4  Validation-protocol optimism over 5 repeated outer county splits (not one split).
R5  Clustering premium by occupation family; counts of significant positive / negative correlations.
R6  Does prediction error track concentration once cell size is considered? (Spearman across sectors)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_score

from . import config as C
from . import data
from . import modeling as M
from .experiments import B, hgb

OUT = C.MODELS_DIR / "experiments"


def _wmedian(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


# ============================================================================ R1, R2
def task3_robustness() -> pd.DataFrame:
    q, gap = data.table("qcew_county"), data.table("task3_gap").set_index("industry_label")
    off = data.table("qcew_official")
    us = off[off["area_fips"] == "US000"]
    us = us[(us["industry_label"] != "Total_All_Industries") | (us["own_code"].astype(str) == "0")]  # total = own 0
    us = us.drop_duplicates("industry_label").set_index("industry_label")["total_annual_wages"]
    tot = data.table("qcew_county_total").assign(industry_label="Total_All_Industries")
    q = pd.concat([q, tot[[c for c in q.columns if c in tot.columns]]], ignore_index=True)
    rows = []
    for lab, d in q.groupby("industry_label"):
        if lab not in gap.index:
            continue
        g = gap.loc[lab]
        pay = d["total_annual_wages"].sort_values(ascending=False).to_numpy()
        share_disc = np.cumsum(pay) / pay.sum()
        share_us = np.cumsum(pay) / us.get(lab, np.nan)
        rows.append({
            "industry_label": lab, "sector": C.SECTOR_NAMES[lab],
            "median": g["unweighted_median"], "mean": g["unweighted_mean"], "weighted": g["weighted_avg"],
            "gap_pct": g["gap_pct"],
            "skew_pct": 100 * (g["unweighted_mean"] / g["unweighted_median"] - 1),       # median -> mean
            "weighting_pct": 100 * (g["weighted_avg"] / g["unweighted_mean"] - 1),       # one county -> one worker
            "worker_median": _wmedian(d["annual_avg_wkly_wage"].to_numpy(), d["annual_avg_emplvl"].to_numpy()),
            "n50_disclosed": int((share_disc < 0.5).sum() + 1),
            "n50_us000": int((share_us < 0.5).sum() + 1) if share_us[-1] >= 0.5 else None,
            "disclosed_share_of_us000": float(pay.sum() / us.get(lab, np.nan)),
            "top7_share_us000": float(share_us[min(6, len(pay) - 1)]),
            "top1_share_us000": float(share_us[0]),
        })
    r = pd.DataFrame(rows)
    r["worker_median_gap_pct"] = 100 * (r["worker_median"] / r["median"] - 1)
    return r


# ============================================================================ R3
def worker_weighted(seed: int = M.SEED) -> pd.DataFrame:
    te = pd.read_parquet(C.MODELS_DIR / "test_predictions.parquet")
    q = data.table("qcew_county")[["area_fips", "industry_label", "annual_avg_emplvl"]]
    te = te.merge(q, on=["area_fips", "industry_label"], how="left", validate="one_to_one")
    w = te["annual_avg_emplvl"].to_numpy(float)
    codes, uniq = pd.factorize(te["area_fips"])
    G = len(uniq)
    rng = np.random.default_rng(seed)
    Wc = np.zeros((B, G))
    np.add.at(Wc, (np.repeat(np.arange(B), G), rng.integers(0, G, size=(B, G)).ravel()), 1)
    y = te["y_log"].to_numpy()
    rows = []
    for k in ["hgb", "rf", "ridge", "base_sector_state", "base_sector"]:
        p = te[k].to_numpy()
        ape = np.abs(np.exp(p) - np.exp(y)) / np.exp(y)
        sw = np.bincount(codes, weights=w, minlength=G)
        sse = np.bincount(codes, weights=w * (y - p) ** 2, minlength=G)
        sape = np.bincount(codes, weights=w * ape, minlength=G)
        rmse_b = np.sqrt((Wc @ sse) / (Wc @ sw))
        mape_b = 100 * (Wc @ sape) / (Wc @ sw)
        rows.append({"key": k, "rmse_cell": float(np.sqrt(np.mean((y - p) ** 2))),
                     "rmse_worker": float(np.sqrt(sse.sum() / sw.sum())),
                     "rmse_worker_lo": float(np.percentile(rmse_b, 2.5)), "rmse_worker_hi": float(np.percentile(rmse_b, 97.5)),
                     "mape_cell": float(100 * np.mean(ape)), "mape_worker": float(100 * sape.sum() / sw.sum()),
                     "mape_worker_lo": float(np.percentile(mape_b, 2.5)), "mape_worker_hi": float(np.percentile(mape_b, 97.5))})
    return pd.DataFrame(rows)


# ============================================================================ R4
def protocol_repeated(seeds=(0, 1, 2, 3, 4)) -> pd.DataFrame:
    card = M.load_card()
    prm = {k.split("__", 1)[1]: v for k, v in card["best_params"].items()}
    X, y, groups, _ = M.load_dataset()
    rows = []
    for s in seeds:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=100 + s).split(X, y, groups))
        Xtr, ytr, gtr = X.iloc[tr], y.iloc[tr], groups.iloc[tr]
        est = hgb(M.CAT, M.NUM, prm)
        held = float(np.sqrt(np.mean((y.iloc[te].to_numpy() - est.fit(Xtr, ytr).predict(X.iloc[te])) ** 2)))
        for label, cv, grp in [("Random rows", KFold(5, shuffle=True, random_state=s), None),
                               ("Grouped by county", GroupKFold(5, shuffle=True, random_state=s), gtr)]:
            cvs = -cross_val_score(hgb(M.CAT, M.NUM, prm), Xtr, ytr, groups=grp, cv=cv,
                                   scoring="neg_root_mean_squared_error", n_jobs=-1).mean()
            rows.append({"seed": s, "protocol": label, "cv_rmse": float(cvs), "heldout_rmse": held,
                         "optimism_pct": 100 * (held - cvs) / held})
        print(f"   outer split {s}: held-out {held:.4f}", flush=True)
    return pd.DataFrame(rows)


# ============================================================================ R5
def occupation_families(min_metros: int = 20) -> tuple[pd.DataFrame, dict]:
    msa = data.table("oews_msa_detailed")
    d = msa[(msa["tot_emp"] >= C.MIN_MSA_EMP) & msa["loc_quotient"].gt(0) & msa["metro_pay_premium_pct"].notna()]
    rows = []
    for occ, x in d.groupby("occ_code"):
        if len(x) >= min_metros:
            r = float(np.corrcoef(np.log10(x["loc_quotient"]), x["metro_pay_premium_pct"])[0, 1])
            z = np.arctanh(np.clip(r, -0.999999, 0.999999)) * np.sqrt(len(x) - 3)
            rows.append({"occ_code": occ, "family": C.SOC_MAJOR_NAMES.get(occ[:2], occ[:2]), "n": len(x), "r": r,
                         "p": float(2 * stats.norm.sf(abs(z)))})
    occ = pd.DataFrame(rows)
    fam = occ.groupby("family").agg(n_occ=("r", "size"), median_r=("r", "median")).query("n_occ >= 5")
    summ = {"n": int(len(occ)), "median_r": float(occ["r"].median()), "sd_r": float(occ["r"].std()),
            "noise_sd": float(np.mean(1 / np.sqrt(occ["n"] - 3))),
            "sig_pos": int(((occ["p"] < 0.05) & (occ["r"] > 0)).sum()),
            "sig_neg": int(((occ["p"] < 0.05) & (occ["r"] < 0)).sum()),
            "dev_rank": int((occ["r"] > occ.loc[occ["occ_code"] == "15-1252", "r"].iloc[0]).sum() + 1)}
    return fam.sort_values("median_r", ascending=False).reset_index(), summ


# ============================================================================ R6
def error_vs_concentration() -> dict:
    te = pd.read_parquet(C.MODELS_DIR / "test_predictions.parquet")
    q = data.table("qcew_county")[["area_fips", "industry_label", "annual_avg_emplvl"]]
    te = te.merge(q, on=["area_fips", "industry_label"], how="left")
    te["ape"] = 100 * np.abs(np.exp(te["hgb"]) / np.exp(te["y_log"]) - 1)
    sec = te.groupby("industry_label").agg(mdape=("ape", "median"), cell=("annual_avg_emplvl", "median"))
    gap = data.table("task3_gap").set_index("industry_label")["gap_pct"]
    sec = sec.join(gap).dropna()
    rho_gap, p_gap = stats.spearmanr(sec["gap_pct"], sec["mdape"])
    rho_cell, p_cell = stats.spearmanr(sec["cell"], sec["mdape"])
    rho_gc, _ = stats.spearmanr(sec["gap_pct"], sec["cell"])
    # partial Spearman (rank residuals) of error on gap, given median cell size
    rk = sec.rank()
    res = lambda a, b: rk[a] - np.polyval(np.polyfit(rk[b], rk[a], 1), rk[b])  # noqa: E731
    rho_partial, p_partial = stats.pearsonr(res("mdape", "cell"), res("gap_pct", "cell"))
    return {"n_sectors": int(len(sec)), "rho_gap": float(rho_gap), "p_gap": float(p_gap),
            "rho_cell": float(rho_cell), "p_cell": float(p_cell), "rho_gap_cell": float(rho_gc),
            "rho_gap_partial": float(rho_partial), "p_gap_partial": float(p_partial)}


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    print("R1/R2 decomposition ...", flush=True)
    t3 = task3_robustness()
    t3.to_csv(OUT / "robust_task3.csv", index=False)
    print("R3 worker-weighted scores ...", flush=True)
    ww = worker_weighted()
    ww.to_csv(OUT / "robust_worker_weighted.csv", index=False)
    print("R5 occupation families ...", flush=True)
    fam, occ = occupation_families()
    fam.to_csv(OUT / "robust_occ_families.csv", index=False)
    print("R6 error vs concentration ...", flush=True)
    evc = error_vs_concentration()
    print("R4 repeated outer splits ...", flush=True)
    pr = protocol_repeated()
    pr.to_csv(OUT / "robust_protocol_repeated.csv", index=False)
    agg = pr.groupby("protocol")["optimism_pct"].agg(["mean", "std", "min", "max"])
    tech = t3.set_index("industry_label").loc["Information_Tech_Media"]
    summary = {
        "tech": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                 for k, v in tech.drop(["sector"]).items()},
        "all_n50_us000": int(t3.set_index("industry_label").loc["Total_All_Industries", "n50_us000"])
        if "Total_All_Industries" in set(t3["industry_label"]) else None,
        "occupations": occ, "error_vs_concentration": evc,
        "protocol_repeated": {p: agg.loc[p].round(3).to_dict() for p in agg.index},
        "worker_weighted": ww.set_index("key").round(4).to_dict(orient="index"),
    }
    (OUT / "robustness.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=float)[:3000])
    return summary


if __name__ == "__main__":
    run()
