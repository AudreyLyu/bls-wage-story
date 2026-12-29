"""
Research experiments around the wage model (run after `make model`):

    python -m blsstory.experiments        (or: make experiments; ~2 min)

E1  Uncertainty   county-cluster bootstrap (B = 2,000) of every held-out metric, plus paired differences
                  between models (same resampled counties for both), so "A beats B" comes with a 95% CI.
E2  Ablation      drop one feature group at a time, refit gradient boosting with the tuned
                  hyper-parameters on the training counties, re-score on the same held-out counties.
E3  Protocol      how optimistic is each validation scheme? Random-row CV vs county-grouped CV vs
                  state-grouped CV, compared with the error on truly unseen counties; plus the
                  leaky-feature experiment (all-industry county wage contains the target's payroll).
E4  Data size     learning curve: held-out RMSE when training on 10%..100% of training counties.
E5  Calibration   nominal vs empirical coverage of per-sector and pooled residual-quantile intervals.
E6  Shape         partial dependence of the predicted wage on workplace size and job density.

Every output is a small CSV under models/experiments/ plus summary.json; the report reads
these files, so no number is typed by hand.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import partial_dependence
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from . import config as C
from . import modeling as M

OUT = C.MODELS_DIR / "experiments"
B = 2000
GROUPS = {  # feature groups for the ablation (E2)
    "Sector": ["industry_label"],
    "State": ["state"],
    "Workplace size": ["log_workers_per_estab"],
    "Sector scale in county": ["log_sector_emp", "sector_emp_share"],
    "County size and density": ["log_county_emp", "log_job_density"],
}
MODEL_ORDER = ["hgb", "rf", "ridge", "base_sector_state", "base_sector"]
SHORT = {"hgb": "Gradient boosting", "rf": "Random forest", "ridge": "Ridge",
         "base_sector_state": "Sector × state median", "base_sector": "Sector median"}


def _log(*a):
    print(*a, flush=True)


def hgb(cat: list[str], num: list[str], params: dict) -> Pipeline:
    """Gradient boosting on any feature subset (categorical columns first, native categorical splits)."""
    parts = []
    if cat:
        parts.append(("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat))
    if num:
        parts.append(("num", "passthrough", num))
    model = HistGradientBoostingRegressor(categorical_features=list(range(len(cat))) or None,
                                          early_stopping=False, random_state=M.SEED, **params)
    return Pipeline([("pre", ColumnTransformer(parts)), ("model", model)])


def _params(card: dict) -> dict:
    return {k.split("__", 1)[1]: v for k, v in card["best_params"].items()}


def _rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


# ============================================================================ E1 bootstrap
def _county_stats(te: pd.DataFrame, col: str, codes: np.ndarray, G: int) -> dict[str, np.ndarray]:
    y, p = te["y_log"].to_numpy(), te[col].to_numpy()
    ape = np.abs(np.exp(p) - np.exp(y)) / np.exp(y)

    def s(v):
        return np.bincount(codes, weights=v, minlength=G)

    return {"n": s(np.ones_like(y)), "sse": s((y - p) ** 2), "sy": s(y), "syy": s(y * y),
            "abs_usd": s(np.abs(np.exp(p) - np.exp(y))), "w20": s((ape <= 0.20).astype(float))}


def _metrics_from(W: np.ndarray, st: dict) -> dict[str, np.ndarray]:
    n = W @ st["n"]
    sse = W @ st["sse"]
    sst = W @ st["syy"] - (W @ st["sy"]) ** 2 / n
    return {"rmse_log": np.sqrt(sse / n), "r2_log": 1 - sse / sst,
            "mae_usd": (W @ st["abs_usd"]) / n, "within_20pct": 100 * (W @ st["w20"]) / n}


def bootstrap(te: pd.DataFrame, models: list[str], seed: int = M.SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    codes, uniq = pd.factorize(te["area_fips"])
    G = len(uniq)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    W = np.zeros((B, G))
    np.add.at(W, (np.repeat(np.arange(B), G), idx.ravel()), 1)
    point = {m: _metrics_from(np.ones((1, G)), _county_stats(te, m, codes, G)) for m in models}
    boot = {m: _metrics_from(W, _county_stats(te, m, codes, G)) for m in models}
    rows = []
    for m in models:
        for k, v in boot[m].items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            rows.append({"key": m, "model": SHORT[m], "metric": k, "estimate": float(point[m][k][0]),
                         "ci_lo": float(lo), "ci_hi": float(hi)})
    ci = pd.DataFrame(rows)
    ref = "hgb"
    drows = []
    for m in models:
        if m == ref:
            continue
        for k in ["rmse_log", "mae_usd", "r2_log"]:
            d = boot[m][k] - boot[ref][k]
            lo, hi = np.percentile(d, [2.5, 97.5])
            drows.append({"key": m, "vs": ref, "metric": k, "delta": float(point[m][k][0] - point[ref][k][0]),
                          "ci_lo": float(lo), "ci_hi": float(hi),
                          "p_ref_better": float(np.mean(d > 0) if k != "r2_log" else np.mean(d < 0))})
    return ci, pd.DataFrame(drows)


def paired_delta(te: pd.DataFrame, base: np.ndarray, alt: np.ndarray, seed: int = M.SEED) -> tuple[float, float, float]:
    """RMSE(alt) − RMSE(base) on the held-out rows with a county-cluster bootstrap 95% CI."""
    codes, uniq = pd.factorize(te["area_fips"])
    G = len(uniq)
    y = te["y_log"].to_numpy()
    n = np.bincount(codes, minlength=G)
    s_b = np.bincount(codes, weights=(y - base) ** 2, minlength=G)
    s_a = np.bincount(codes, weights=(y - alt) ** 2, minlength=G)
    rng = np.random.default_rng(seed)
    W = np.zeros((B, G))
    np.add.at(W, (np.repeat(np.arange(B), G), rng.integers(0, G, size=(B, G)).ravel()), 1)
    d = np.sqrt(W @ s_a / (W @ n)) - np.sqrt(W @ s_b / (W @ n))
    point = np.sqrt(s_a.sum() / n.sum()) - np.sqrt(s_b.sum() / n.sum())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(point), float(lo), float(hi)


# ============================================================================ main
def run() -> dict:
    t_start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    card = M.load_card()
    prm = _params(card)
    X, y, groups, q = M.load_dataset()
    tr, te_i = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=M.SEED).split(X, y, groups))
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr], X.iloc[te_i], y.iloc[tr], y.iloc[te_i], groups.iloc[tr]
    te = pd.read_parquet(C.MODELS_DIR / "test_predictions.parquet")
    assert (te["area_fips"].to_numpy() == groups.iloc[te_i].to_numpy()).all(), "test rows out of sync with model"
    summary: dict = {"B": B, "n_test_rows": int(len(te)), "n_test_counties": int(te["area_fips"].nunique())}

    # ---- E1
    _log("E1 bootstrap CIs ...")
    ci, deltas = bootstrap(te, MODEL_ORDER)
    ci.to_csv(OUT / "bootstrap_ci.csv", index=False)
    deltas.to_csv(OUT / "bootstrap_deltas.csv", index=False)

    # ---- full model refit on train (reproduces the stored held-out predictions)
    full = hgb(M.CAT, M.NUM, prm).fit(Xtr, ytr)
    p_full = full.predict(Xte)
    assert np.allclose(p_full, te["hgb"].to_numpy(), atol=1e-8), "refit differs from stored test predictions"

    # ---- E2 ablation
    _log("E2 ablation ...")
    rows = [{"variant": "Full model (all 7 features)", "dropped": "", "rmse_log": _rmse(yte, p_full),
             "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}]
    for name, cols in GROUPS.items():
        cat = [c for c in M.CAT if c not in cols]
        num = [c for c in M.NUM if c not in cols]
        p = hgb(cat, num, prm).fit(Xtr[cat + num], ytr).predict(Xte[cat + num])
        d, lo, hi = paired_delta(te, p_full, p)
        rows.append({"variant": f"without {name.lower()}", "dropped": name, "rmse_log": _rmse(yte, p),
                     "delta": d, "ci_lo": lo, "ci_hi": hi})
        _log(f"   - {name:26s} RMSE {_rmse(yte, p):.4f}  Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    p = hgb(M.CAT, [], prm).fit(Xtr[M.CAT], ytr).predict(Xte[M.CAT])
    d, lo, hi = paired_delta(te, p_full, p)
    rows.append({"variant": "sector and state only", "dropped": "all 5 structural features",
                 "rmse_log": _rmse(yte, p), "delta": d, "ci_lo": lo, "ci_hi": hi})
    ablation = pd.DataFrame(rows)
    ablation.to_csv(OUT / "ablation.csv", index=False)

    # ---- E3 validation protocol + leakage
    _log("E3 validation protocols ...")
    est = hgb(M.CAT, M.NUM, prm)
    states = Xtr["state"].to_numpy()

    def cv_rmse(cv, grp=None, Xm=Xtr, model=est):
        s = -cross_val_score(model, Xm, ytr, groups=grp, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        return float(s.mean()), float(s.std())

    truth = _rmse(yte, p_full)
    proto = []
    for label, cv, grp in [("Random rows (5-fold)", KFold(5, shuffle=True, random_state=M.SEED), None),
                           ("Grouped by county (5-fold, ours)", GroupKFold(5, shuffle=True, random_state=M.SEED), gtr),
                           ("Grouped by state (5-fold)", GroupKFold(5, shuffle=True, random_state=M.SEED), states)]:
        m, s = cv_rmse(cv, grp)
        proto.append({"protocol": label, "cv_rmse": m, "cv_sd": s, "heldout_rmse": truth,
                      "optimism_pct": 100 * (truth - m) / truth})
        _log(f"   {label:34s} {m:.4f} ± {s:.4f}")
    leak_col = "log_county_wage"
    Xtr_l = Xtr.assign(**{leak_col: np.log(q.iloc[tr]["county_total_wkly_wage"].to_numpy())})
    Xte_l = Xte.assign(**{leak_col: np.log(q.iloc[te_i]["county_total_wkly_wage"].to_numpy())})
    leaky = hgb(M.CAT, M.NUM + [leak_col], prm)
    m, s = cv_rmse(GroupKFold(5, shuffle=True, random_state=M.SEED), gtr, Xtr_l, leaky)
    p_leak = leaky.fit(Xtr_l, ytr).predict(Xte_l)
    proto.append({"protocol": "Grouped by county + leaky county wage", "cv_rmse": m, "cv_sd": s,
                  "heldout_rmse": _rmse(yte, p_leak), "optimism_pct": np.nan})
    protocol = pd.DataFrame(proto)
    protocol.to_csv(OUT / "protocol.csv", index=False)

    # ---- E4 learning curve (fractions of TRAINING counties; held-out counties fixed)
    _log("E4 learning curve ...")
    counties = np.array(sorted(gtr.unique()))
    lc = []
    for frac in [0.05, 0.1, 0.25, 0.5, 0.75, 1.0]:
        for rep in range(3 if frac < 1 else 1):
            rng = np.random.default_rng(1000 + rep)
            keep = set(rng.choice(counties, size=max(20, int(round(frac * len(counties)))), replace=False))
            mask = gtr.isin(keep).to_numpy()
            Xs, ys = Xtr[mask], ytr[mask]
            preds = {
                "hgb": hgb(M.CAT, M.NUM, prm).fit(Xs, ys).predict(Xte),
                "ridge": M._ridge().set_params(model__alpha=1).fit(Xs, ys).predict(Xte),
                "base_sector_state": M._group_median_baseline(Xs, ys, Xte, ["industry_label", "state"]),
            }
            for k, p in preds.items():
                lc.append({"frac": frac, "rep": rep, "n_counties": len(keep), "n_rows": int(mask.sum()),
                           "key": k, "model": SHORT[k], "rmse_log": _rmse(yte, p)})
    learning = pd.DataFrame(lc)
    learning.to_csv(OUT / "learning_curve.csv", index=False)

    # ---- E5 interval calibration (out-of-fold residuals on train -> coverage on held-out counties)
    _log("E5 calibration ...")
    oof = cross_val_predict(hgb(M.CAT, M.NUM, prm), Xtr, ytr, groups=gtr,
                            cv=GroupKFold(5, shuffle=True, random_state=M.SEED), n_jobs=-1)
    res = pd.DataFrame({"sector": Xtr["industry_label"].to_numpy(), "r": ytr.to_numpy() - oof})
    yv, sec = yte.to_numpy(), Xte["industry_label"].to_numpy()
    cal = []
    for level in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
        a = (1 - level) / 2
        qs = res.groupby("sector")["r"].quantile([a, 1 - a]).unstack()
        lo_s, hi_s = pd.Series(sec).map(qs[a]).to_numpy(), pd.Series(sec).map(qs[1 - a]).to_numpy()
        lo_p, hi_p = np.quantile(res["r"], [a, 1 - a])
        for kind, lo, hi in [("per sector (ours)", lo_s, hi_s), ("pooled", np.full_like(yv, lo_p), np.full_like(yv, hi_p))]:
            inside = (yv >= p_full + lo) & (yv <= p_full + hi)
            by_sec = pd.Series(inside).groupby(sec).mean()
            cal.append({"level": level, "kind": kind, "coverage": float(inside.mean()),
                        "sector_cov_min": float(by_sec.min()), "sector_cov_max": float(by_sec.max()),
                        "sector_cov_mad": float(np.mean(np.abs(by_sec - level))),
                        "median_width_usd": float(np.median(np.exp(p_full) * (np.exp(hi) - np.exp(lo))))})
    calibration = pd.DataFrame(cal)
    calibration.to_csv(OUT / "calibration.csv", index=False)

    # ---- E6 partial dependence (train-fitted model, 5th–95th percentile grid)
    _log("E6 partial dependence ...")
    pd_rows = []
    for f in ["log_workers_per_estab", "log_job_density", "log_county_emp"]:
        r = partial_dependence(full, Xtr, [f], grid_resolution=40, percentiles=(0.05, 0.95), kind="average")
        grid, avg = r["grid_values"][0], r["average"][0]
        mid = np.interp(np.median(Xtr[f]), grid, avg)
        for g, a in zip(grid, avg, strict=True):
            pd_rows.append({"feature": f, "label": M.FEATURE_LABELS[f], "x_log": float(g), "x": float(np.exp(g)),
                            "effect_pct": float(100 * (np.exp(a - mid) - 1))})
    pdp = pd.DataFrame(pd_rows)
    pdp.to_csv(OUT / "partial_dependence.csv", index=False)

    # ---- summary used by the LaTeX macros
    pick = ci.set_index(["key", "metric"])
    dl = deltas.set_index(["key", "metric"])
    ab = ablation.set_index("dropped")
    pr = protocol.set_index("protocol")
    c80 = calibration[(calibration["level"] == 0.8)].set_index("kind")
    summary.update({
        "hgb_rmse_ci": [pick.loc[("hgb", "rmse_log"), "ci_lo"], pick.loc[("hgb", "rmse_log"), "ci_hi"]],
        "hgb_r2_ci": [pick.loc[("hgb", "r2_log"), "ci_lo"], pick.loc[("hgb", "r2_log"), "ci_hi"]],
        "hgb_mae_ci": [pick.loc[("hgb", "mae_usd"), "ci_lo"], pick.loc[("hgb", "mae_usd"), "ci_hi"]],
        "delta_rf_rmse": [dl.loc[("rf", "rmse_log"), c] for c in ["delta", "ci_lo", "ci_hi"]],
        "delta_base_rmse": [dl.loc[("base_sector_state", "rmse_log"), c] for c in ["delta", "ci_lo", "ci_hi"]],
        "delta_base_mae": [dl.loc[("base_sector_state", "mae_usd"), c] for c in ["delta", "ci_lo", "ci_hi"]],
        "ablation_worst": ablation.iloc[1:].sort_values("delta").iloc[-1][["dropped", "delta"]].tolist(),
        "ablation_sector": float(ab.loc["Sector", "delta"]),
        "ablation_structure": float(ab.loc["all 5 structural features", "delta"]),
        "protocol": {k: float(v) for k, v in pr["cv_rmse"].items()},
        "heldout_rmse": truth, "leak_heldout": float(_rmse(yte, p_leak)),
        "cal80_sector": [float(c80.loc["per sector (ours)", "coverage"]), float(c80.loc["per sector (ours)", "sector_cov_mad"])],
        "cal80_pooled": [float(c80.loc["pooled", "coverage"]), float(c80.loc["pooled", "sector_cov_mad"])],
        "seconds": round(time.perf_counter() - t_start, 1),
    })
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    _log(json.dumps(summary, indent=1, default=float))
    return summary


if __name__ == "__main__":
    run()
