"""Model checks: no leakage, an honest county-grouped split, a model that beats the baselines."""
import numpy as np
import pytest
from sklearn.model_selection import GroupShuffleSplit

from blsstory import config as C
from blsstory import modeling as M


@pytest.fixture(scope="module")
def card():
    return M.load_card()


def test_no_target_leakage_in_features():
    leaky = {"total_annual_wages", "avg_annual_pay", "annual_avg_wkly_wage", "county_total_wkly_wage",
             "log_wkly_wage", "wage_robust_z", "is_wage_outlier"}
    assert not leaky & set(M.FEATURES)


def test_features_are_finite():
    X, y, groups, _ = M.load_dataset()
    assert np.isfinite(X[M.NUM].to_numpy()).all() and np.isfinite(y).all()
    assert X["sector_emp_share"].between(0, 1).all()


def test_split_holds_out_whole_counties(card):
    X, y, groups, _ = M.load_dataset()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=M.SEED).split(X, y, groups))
    assert not set(groups.iloc[tr]) & set(groups.iloc[te])
    assert groups.iloc[te].nunique() == card["n_test_counties"]


def test_selected_model_beats_baselines_and_intervals_are_calibrated(card):
    import pandas as pd
    t = pd.read_csv(M.C.MODELS_DIR / "test_metrics.csv").set_index("key")
    assert t.loc[card["best_key"], "rmse_log"] < t.loc["base_sector_state", "rmse_log"]
    assert t.loc[card["best_key"], "rmse_log"] == t["rmse_log"].min()
    assert 0.75 <= card["interval"]["test_coverage"] <= 0.85


def test_predict_one_wayne_county_manufacturing(card):
    model = M.load_model()
    p = M.predict_one(model, card, industry_label="Manufacturing", state="MI", workers=89_659, estabs=1_710,
                      county_total_emp=693_000, land_sq_mi=612)
    assert p["lo"] < p["pred"] < p["hi"]
    assert abs(p["pred"] / 1752 - 1) < 0.25  # actual 2024 weekly wage was $1,752



def test_experiments_are_consistent():
    """Bootstrap CIs bracket their point estimates; the ablation refit reproduces the stored model."""
    import json

    import pandas as pd
    exp = C.MODELS_DIR / "experiments"
    ci = pd.read_csv(exp / "bootstrap_ci.csv")
    assert ((ci["ci_lo"] <= ci["estimate"]) & (ci["estimate"] <= ci["ci_hi"])).all()
    ab = pd.read_csv(exp / "ablation.csv")
    test = pd.read_csv(C.MODELS_DIR / "test_metrics.csv").set_index("key")
    assert abs(ab.loc[0, "rmse_log"] - test.loc["hgb", "rmse_log"]) < 1e-9  # full-model row == stored test score
    sm = json.loads((exp / "summary.json").read_text())
    assert sm["delta_base_rmse"][1] > 0  # boosting beats the best baseline with a CI above zero
    cal = pd.read_csv(exp / "calibration.csv")
    ours = cal[(cal["kind"] == "per sector (ours)") & (cal["level"] == 0.8)].iloc[0]
    assert abs(ours["coverage"] - 0.8) < 0.03



def test_robustness_checks():
    """Gap decomposition multiplies back to the gap; worker-weighted scoring favours the model; families exist."""
    import pandas as pd
    exp = C.MODELS_DIR / "experiments"
    r = pd.read_csv(exp / "robust_task3.csv")
    recon = 100 * ((1 + r["skew_pct"] / 100) * (1 + r["weighting_pct"] / 100) - 1)
    assert (recon - r["gap_pct"]).abs().max() < 1e-6
    ww = pd.read_csv(exp / "robust_worker_weighted.csv").set_index("key")
    assert ww.loc["hgb", "rmse_worker"] < ww.loc["base_sector_state", "rmse_worker"]
    assert len(pd.read_csv(exp / "robust_occ_families.csv")) >= 10
