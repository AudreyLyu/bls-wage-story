"""
Predict a county-sector's average weekly wage (QCEW 2024) from its structure.

Problem    regression; one row = one county x one private sector (40,191 rows, 3,129 counties)
Target     log(annual_avg_wkly_wage); errors are reported in log points AND in dollars
Features   sector, state (categorical); log workers per establishment, log sector employment,
           sector share of county jobs, log county employment, log county job density
Excluded   anything computed from the target's own payroll: total_annual_wages, avg_annual_pay,
           county_total_wkly_wage (the all-industry wage contains this sector's payroll),
           wage_robust_z / is_wage_outlier (computed from the wage) -> no target leakage
Split      by COUNTY (GroupShuffleSplit 80/20, GroupKFold-5 inside train). A random row split
           would put Wayne County's manufacturing row in test and its 15 other sectors in train,
           so the model could learn each county's wage level from its other sectors. Grouping by
           county measures what we actually want: accuracy for a county the model has never seen.
Models     baselines (sector median; sector x state median) vs Ridge vs Random Forest vs
           Histogram Gradient Boosting, each tuned by grouped 5-fold CV.

    python -m blsstory.modeling        (or: make model)
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C
from . import data

SEED = 42
CAT = ["industry_label", "state"]
NUM = ["log_workers_per_estab", "log_sector_emp", "sector_emp_share", "log_county_emp", "log_job_density"]
FEATURES = CAT + NUM
TARGET = "log_wage"
FEATURE_LABELS = {
    "industry_label": "Sector",
    "state": "State",
    "log_workers_per_estab": "Workplace size (workers per establishment)",
    "log_sector_emp": "Sector employment in the county",
    "sector_emp_share": "Sector's share of county jobs",
    "log_county_emp": "County size (total jobs)",
    "log_job_density": "Job density (jobs per sq. mile)",
}
MODEL_NAMES = {"ridge": "Ridge regression", "rf": "Random forest", "hgb": "Gradient boosting (HistGB)"}


# ============================================================================ features
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model matrix from QCEW-style rows (also used by the live prediction form)."""
    out = pd.DataFrame(index=df.index)
    out["industry_label"] = df["industry_label"].astype(str)
    out["state"] = df["state"].astype(str)
    out["log_workers_per_estab"] = np.log(df["annual_avg_emplvl"] / df["annual_avg_estabs"])
    out["log_sector_emp"] = np.log(df["annual_avg_emplvl"])
    out["sector_emp_share"] = (df["annual_avg_emplvl"] / df["county_total_emp"]).clip(upper=1)
    out["log_county_emp"] = np.log(df["county_total_emp"])
    out["log_job_density"] = np.log(df["county_total_emp"] / df["land_sq_mi"])
    return out


def load_dataset() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    q = data.table("qcew_county")
    X = make_features(q)
    y = np.log(q["annual_avg_wkly_wage"]).rename(TARGET)
    return X, y, q["area_fips"], q


# ============================================================================ models
def _ridge() -> Pipeline:
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("num", StandardScaler(), NUM)])
    return Pipeline([("pre", pre), ("model", Ridge())])


def _rf() -> Pipeline:
    pre = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
                             ("num", "passthrough", NUM)])
    return Pipeline([("pre", pre), ("model", RandomForestRegressor(
        n_estimators=300, random_state=SEED, n_jobs=-1))])


def _hgb() -> Pipeline:
    pre = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
                             ("num", "passthrough", NUM)])
    return Pipeline([("pre", pre), ("model", HistGradientBoostingRegressor(
        categorical_features=[0, 1], max_iter=600, early_stopping=False, random_state=SEED))])


CANDIDATES = {
    "ridge": (_ridge, {"model__alpha": [0.1, 1, 10, 100]}),
    "rf": (_rf, {"model__min_samples_leaf": [2, 5, 15], "model__max_features": [0.4, 0.7]}),
    # grid brackets the optimum on every axis (a wider probe, incl. max_iter 1500, gained < 0.001 RMSE)
    "hgb": (_hgb, {"model__learning_rate": [0.02, 0.03, 0.05], "model__max_leaf_nodes": [15, 31, 63],
                   "model__l2_regularization": [0.0, 1.0, 5.0], "model__max_iter": [800]}),
}


# ============================================================================ metrics
def scores(y_log: np.ndarray, p_log: np.ndarray) -> dict:
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p - y) / y
    return {
        "rmse_log": float(np.sqrt(mean_squared_error(y_log, p_log))),
        "mae_log": float(mean_absolute_error(y_log, p_log)),
        "r2_log": float(r2_score(y_log, p_log)),
        "rmse_usd": float(np.sqrt(mean_squared_error(y, p))),
        "mae_usd": float(mean_absolute_error(y, p)),
        "r2_usd": float(r2_score(y, p)),
        "median_ape_pct": float(100 * np.median(ape)),
        "within_10pct": float(100 * np.mean(ape <= 0.10)),
        "within_20pct": float(100 * np.mean(ape <= 0.20)),
    }


def _group_median_baseline(Xtr, ytr, Xte, keys) -> np.ndarray:
    """Predict the training median log wage of the same group (fallback: sector, then overall)."""
    tr = Xtr.assign(y=ytr.values)
    pred = Xte[keys].merge(tr.groupby(keys)["y"].median().rename("p").reset_index(), on=keys, how="left")["p"]
    if keys != ["industry_label"]:
        sec = Xte[["industry_label"]].merge(tr.groupby("industry_label")["y"].median().rename("p").reset_index(),
                                            on="industry_label", how="left")["p"]
        pred = pred.fillna(sec)
    return pred.fillna(ytr.median()).to_numpy()


@dataclass
class TrainResult:
    best_key: str
    cv: pd.DataFrame
    test: pd.DataFrame
    importance: pd.DataFrame
    predictions: pd.DataFrame


# ============================================================================ training
def train(verbose: bool = True) -> TrainResult:
    X, y, groups, q = load_dataset()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_i, te_i = next(gss.split(X, y, groups))
    Xtr, Xte, ytr, yte, gtr = X.iloc[tr_i], X.iloc[te_i], y.iloc[tr_i], y.iloc[te_i], groups.iloc[tr_i]
    assert not set(groups.iloc[tr_i]) & set(groups.iloc[te_i]), "a county leaked across the split"
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    log = lambda *a: print(*a, flush=True) if verbose else None
    log(f"train {len(Xtr):,} rows / {gtr.nunique():,} counties | test {len(Xte):,} rows / "
        f"{groups.iloc[te_i].nunique():,} counties")

    cv_rows, fitted = [], {}
    for key, (factory, grid) in CANDIDATES.items():
        t0 = time.perf_counter()
        gs = GridSearchCV(factory(), grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1,
                          return_train_score=False)
        gs.fit(Xtr, ytr, groups=gtr)
        best = gs.best_index_
        folds = np.array([gs.cv_results_[f"split{k}_test_score"][best] for k in range(5)])
        cv_rows.append({"key": key, "model": MODEL_NAMES[key], "best_params": json.dumps(gs.best_params_),
                        "cv_rmse_log": -folds.mean(), "cv_rmse_log_sd": folds.std(),
                        "fit_seconds": time.perf_counter() - t0})
        fitted[key] = gs.best_estimator_
        log(f"  {MODEL_NAMES[key]:28s} CV RMSE {-folds.mean():.4f} ± {folds.std():.4f}  {gs.best_params_}")

    # baselines, scored with the same grouped folds for a fair comparison
    for key, keys in [("base_sector", ["industry_label"]), ("base_sector_state", ["industry_label", "state"])]:
        f = []
        for a, b in cv.split(Xtr, ytr, gtr):
            p = _group_median_baseline(Xtr.iloc[a], ytr.iloc[a], Xtr.iloc[b], keys)
            f.append(np.sqrt(mean_squared_error(ytr.iloc[b], p)))
        cv_rows.append({"key": key, "model": "Baseline: " + (" × ".join(k.replace("industry_label", "sector")
                                                                         for k in keys)) + " median",
                        "best_params": "{}", "cv_rmse_log": np.mean(f), "cv_rmse_log_sd": np.std(f),
                        "fit_seconds": 0.0})
    cv_df = pd.DataFrame(cv_rows).sort_values("cv_rmse_log").reset_index(drop=True)

    # selection (one-standard-error rule): among models whose CV RMSE is within one fold-SD of the
    # best, take the simplest / most deployable. Order: linear < boosted trees < full random forest.
    ml = cv_df[cv_df["key"].isin(MODEL_NAMES)].set_index("key")
    top = ml["cv_rmse_log"].idxmin()
    threshold = ml.loc[top, "cv_rmse_log"] + ml.loc[top, "cv_rmse_log_sd"]
    best_key = next(k for k in ["ridge", "hgb", "rf"] if ml.loc[k, "cv_rmse_log"] <= threshold)
    selection_note = (f"lowest CV RMSE: {MODEL_NAMES[top]} ({ml.loc[top, 'cv_rmse_log']:.4f}); one-SE threshold "
                      f"{threshold:.4f}; selected the simplest model under it: {MODEL_NAMES[best_key]}")
    log("selection:", selection_note)

    # held-out test set: every model, once
    test_rows, preds = [], {"area_fips": groups.iloc[te_i].values, "industry_label": Xte["industry_label"].values,
                            "y_log": yte.values}
    for key, est in fitted.items():
        p = est.predict(Xte)
        preds[key] = p
        test_rows.append({"key": key, "model": MODEL_NAMES[key], **scores(yte.values, p)})
    for key, keys in [("base_sector", ["industry_label"]), ("base_sector_state", ["industry_label", "state"])]:
        p = _group_median_baseline(Xtr, ytr, Xte, keys)
        preds[key] = p
        test_rows.append({"key": key, "model": cv_df.set_index("key").loc[key, "model"], **scores(yte.values, p)})
    test_df = pd.DataFrame(test_rows).sort_values("rmse_log").reset_index(drop=True)

    # interpretation: permutation importance of the winner on the test counties
    best = fitted[best_key]
    pi = permutation_importance(best, Xte, yte, n_repeats=10, random_state=SEED, n_jobs=-1,
                                scoring="neg_root_mean_squared_error")
    imp = pd.DataFrame({"feature": FEATURES, "label": [FEATURE_LABELS[f] for f in FEATURES],
                        "importance": pi.importances_mean, "sd": pi.importances_std}
                       ).sort_values("importance", ascending=False).reset_index(drop=True)

    # prediction intervals: out-of-fold residuals of the winner on TRAIN counties, per sector
    oof = cross_val_predict(best, Xtr, ytr, cv=cv, groups=gtr, n_jobs=-1)
    resid = pd.DataFrame({"industry_label": Xtr["industry_label"].values, "r": ytr.values - oof})
    rq = resid.groupby("industry_label")["r"].quantile([0.1, 0.9]).unstack()
    rq.columns = ["q10", "q90"]
    te_df = pd.DataFrame(preds).assign(
        county_label=q.iloc[te_i]["county_label"].values, state=Xte["state"].values,
        actual_wkly=np.exp(yte.values), pred_wkly=np.exp(preds[best_key]))
    lo = te_df["industry_label"].map(rq["q10"])
    hi = te_df["industry_label"].map(rq["q90"])
    coverage = float(np.mean((yte.values >= preds[best_key] + lo) & (yte.values <= preds[best_key] + hi)))
    log(f"80% interval coverage on test counties: {100 * coverage:.1f}%")

    # refit the winner on ALL counties for the app (hyper-parameters fixed by CV)
    final = clone(fitted[best_key]).fit(X, y)  # same tuned hyper-parameters, all 3,129 counties

    C.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(final, C.MODELS_DIR / "wage_model.joblib", compress=3)
    cv_df.to_csv(C.MODELS_DIR / "cv_results.csv", index=False)
    test_df.to_csv(C.MODELS_DIR / "test_metrics.csv", index=False)
    imp.to_csv(C.MODELS_DIR / "importance.csv", index=False)
    te_df.to_parquet(C.MODELS_DIR / "test_predictions.parquet", index=False)
    meta = {
        "best_key": best_key, "best_model": MODEL_NAMES[best_key],
        "best_params": json.loads(cv_df.set_index("key").loc[best_key, "best_params"]),
        "selection": selection_note,
        "features": FEATURES, "target": "log(annual_avg_wkly_wage)", "split": "GroupShuffleSplit by county, 80/20",
        "cv": "GroupKFold(5) by county within train", "seed": SEED,
        "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
        "n_train_counties": int(gtr.nunique()), "n_test_counties": int(groups.iloc[te_i].nunique()),
        "interval": {"level": 0.8, "method": "per-sector 10th/90th pct of out-of-fold log residuals",
                     "test_coverage": coverage, "quantiles": rq.round(5).to_dict(orient="index")},
        "test": test_df.set_index("key").loc[best_key].drop("model").to_dict(),
    }
    (C.MODELS_DIR / "model_card.json").write_text(json.dumps(meta, indent=2))
    log(test_df[["model", "rmse_log", "mae_usd", "r2_log", "median_ape_pct", "within_20pct"]].round(3).to_string(index=False))
    return TrainResult(best_key, cv_df, test_df, imp, te_df)


# ============================================================================ inference
def load_model():
    return joblib.load(C.MODELS_DIR / "wage_model.joblib")


def load_card() -> dict:
    return json.loads((C.MODELS_DIR / "model_card.json").read_text())


def predict_one(model, card: dict, *, industry_label: str, state: str, workers: float, estabs: float,
                county_total_emp: float, land_sq_mi: float) -> dict:
    """Predicted weekly wage + 80% interval for one hypothetical county-sector."""
    row = pd.DataFrame([{"industry_label": industry_label, "state": state, "annual_avg_emplvl": workers,
                         "annual_avg_estabs": estabs, "county_total_emp": max(county_total_emp, workers),
                         "land_sq_mi": land_sq_mi}])
    p = float(model.predict(make_features(row))[0])
    qq = card["interval"]["quantiles"][industry_label]
    return {"pred": float(np.exp(p)), "lo": float(np.exp(p + qq["q10"])), "hi": float(np.exp(p + qq["q90"]))}


if __name__ == "__main__":
    train()
