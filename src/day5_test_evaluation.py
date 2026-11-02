"""One-time Day 5 Test evaluation for frozen Nhung models.
The existing XGBoost Test result is imported from EXP-004; XGBoost is not predicted again.
Successful model results are checkpointed immediately to prevent accidental repeat evaluation.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from time import perf_counter
sys.stdout.reconfigure(encoding="utf-8")
import joblib
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modeling import prepare_train, build_pipelines
from src.evaluate import evaluate_all
DATA = ROOT / "data" / "processed"
LOGS = ROOT / "logs"
RESULT_PATH = LOGS / "day5_test_metrics.json"
FEATURES_PATH = DATA / "features.csv"
RF_PATH = ROOT / "models" / "random_forest_default_train.joblib"
TEST_START = pd.Timestamp("2009-12-01 00:00:00")
TEST_END_EXCLUSIVE = pd.Timestamp("2010-12-01 00:00:00")
XGB_PRIOR_TEST = {"model": "XGBoost tối ưu", "evaluation_set": "Test", "rmse": 0.4737, "mae": 0.3287, "r2": 0.6511, "n_test": 8368, "elapsed_seconds": 0.0362, "record_id": "EXP-004", "note": "Số liệu lấy nguyên từ lần Test đã chạy và ghi trước đó; không chạy predict XGBoost lại."}

def save(state):
    temp = RESULT_PATH.with_suffix(".json.tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(RESULT_PATH)

def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    state = json.loads(RESULT_PATH.read_text(encoding="utf-8")) if RESULT_PATH.exists() else {"project": "Nhung Day 5", "test_start": str(TEST_START), "test_end_exclusive": str(TEST_END_EXCLUSIVE), "results": {}}
    state["results"].setdefault("XGBoost tối ưu", XGB_PRIOR_TEST)
    save(state)
    data = pd.read_csv(FEATURES_PATH, parse_dates=["forecast_origin"])
    origin = pd.DatetimeIndex(data.pop("forecast_origin"))
    y_all = pd.to_numeric(data.pop("target_t_plus_1"), errors="coerce")
    X_all = data
    label_time = origin + pd.Timedelta(hours=1)
    train_mask = label_time < TEST_START
    test_mask = (label_time >= TEST_START) & (label_time < TEST_END_EXCLUSIVE)
    train_observed = train_mask & y_all.notna().to_numpy()
    test_observed = test_mask & y_all.notna().to_numpy()
    X_train, y_train = X_all.loc[train_observed].copy(), y_all.loc[train_observed].copy()
    X_test, y_test = X_all.loc[test_observed].copy(), y_all.loc[test_observed].copy()
    train_origins, test_origins = origin[train_observed], origin[test_observed]
    X_train.index = train_origins; y_train.index = train_origins
    X_test.index = test_origins; y_test.index = test_origins
    X_test = X_test[X_train.columns]
    if train_origins.max() >= test_origins.min(): raise ValueError("Train/Test chronological boundary overlaps")
    state["n_test_candidate_rows"] = int(test_mask.sum())
    state["n_test_observed_labels"] = len(y_test)
    state["test_observed_target_time_start"] = str(test_origins.min() + pd.Timedelta(hours=1))
    state["test_observed_target_time_end"] = str(test_origins.max() + pd.Timedelta(hours=1))
    state["train_observed_rows"] = len(y_train)
    save(state)
    # Baselines as defined in notebooks/04_baseline.ipynb: time-shifted observed target.
    target_by_origin = pd.Series(y_all.to_numpy(), index=origin).sort_index()
    for name, lag_hours in (("Naive t-1", 1), ("Naive t-24", 24)):
        if name in state["results"]: continue
        prediction = target_by_origin.shift(lag_hours, freq="h").reindex(test_origins)
        valid = prediction.notna().to_numpy()
        positions = np.flatnonzero(valid)
        scores = evaluate_all(y_test.iloc[positions], prediction.iloc[positions])
        state["results"][name] = {"model": name, "evaluation_set": "Test", **{k.lower(): v for k,v in scores.items()}, "n_test": int(valid.sum()), "elapsed_seconds": 0.0, "note": f"Baseline dịch nhãn theo thời gian {lag_hours} giờ; chỉ chấm các dòng có dự báo khả dụng."}
        save(state)
        print(name, state["results"][name])
    # Linear Regression baseline: preprocessing is fit only on observed Train labels.
    name = "Linear Regression"
    if name not in state["results"]:
        lr = build_pipelines()[name]
        started = perf_counter(); lr.fit(X_train, y_train); pred = lr.predict(X_test); elapsed = perf_counter()-started
        scores = evaluate_all(y_test, pred)
        state["results"][name] = {"model": name, "evaluation_set": "Test", **{k.lower(): v for k,v in scores.items()}, "n_test": len(y_test), "elapsed_seconds": round(elapsed,4), "note": "Pipeline median imputer + StandardScaler + LinearRegression fit trên Train; không tuning."}
        save(state)
        print(name, state["results"][name])
    # Random Forest uses the Day 4 Train-fitted saved pipeline; no refit.
    name = "Random Forest mặc định"
    if name not in state["results"]:
        rf = joblib.load(RF_PATH)
        if hasattr(rf, "feature_names_in_") and list(rf.feature_names_in_) != list(X_train.columns): raise ValueError("RF feature order mismatch")
        started = perf_counter(); pred = rf.predict(X_test); elapsed = perf_counter()-started
        scores = evaluate_all(y_test, pred)
        state["results"][name] = {"model": name, "evaluation_set": "Test", **{k.lower(): v for k,v in scores.items()}, "n_test": len(y_test), "elapsed_seconds": round(elapsed,4), "note": "Dùng pipeline Random Forest đã fit trên Train ở Day 4; không fit lại, không tuning."}
        save(state)
        print(name, state["results"][name])
    print("CHECKPOINT:", RESULT_PATH)
    print("Rows: Train", len(y_train), "Test candidates", int(test_mask.sum()), "Test observed", len(y_test))
    print("XGBoost Test was reused from EXP-004; it was not evaluated again.")

if __name__ == "__main__": main()
