# Tác giả: An Nhung (Nhung)
# Ngày tạo: 03/11/2026 (commit 0ace656)
# Mục đích: Chạy một lần toàn bộ so sánh trên tập dòng chung (25.545 Train / 8.272 Test):
#           CV-Train, fit toàn Train, chấm Test một lần cho cấu hình đã chốt; ghi kết quả vào
#           logs/experiment_log.xlsx (EXP-011 → EXP-022), lưu mô hình vào models/.
#           _assert_not_previously_run() chặn chạy lại Test.
# Lịch sử sửa:
# - 03/11/2026 (0ace656): bản đầu
# - 04/11/2026 (942f4da): tạm ghi log ra logs/experiment_log_nhung_day5_test.xlsx
# - 04/11/2026 (921af3d): ghi thêm kết quả Test của Naive t-1, Naive t-24 vào log
# - 06/11/2026 (9c66b57): trả đường dẫn log về logs/experiment_log.xlsx dùng chung
# - 16/11/2026: thêm phần đầu file (tác giả, ngày tạo, mục đích, lịch sử sửa); không sửa code

"""Run the shared Train/CV/Test comparison once and log each result centrally."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import xgboost

from src.evaluate import SEED, evaluate_all
from src.log_utils import log_run, read_log
from src.modeling import build_pipelines, evaluate_train_cv, tune_xgboost_train_cv
from src.split import feature_columns, get_cv, load_model_data, time_split


ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT / "data" / "processed" / "features.csv"
LOG_PATH = ROOT / "logs" / "experiment_log.xlsx"
MODELS_DIR = ROOT / "models"
RUN_TAG = "rows=25545/8272; warmup=168; split=label_t_plus_1"
FEATURE_SET = "26 dac trung: lag, rolling, phep do tai t, co thieu/dien, coverage va lich"
SPLIT_DESCRIPTION = (
    "Train 12/2006–11/2009; Test 12/2009–11/2010 theo thoi diem nhan t+1; "
    "TimeSeriesSplit 5-fold trong Train; tap dong chung da loc Naive"
)
TODAY = date(2026, 11, 3)


def _assert_not_previously_run(log: pd.DataFrame) -> None:
    if log["Nhận xét"].fillna("").astype(str).str.contains(RUN_TAG, regex=False).any():
        raise RuntimeError(
            f"This shared-row comparison is already recorded in {LOG_PATH}; "
            "refusing to duplicate CV, Train, or Test runs."
        )
    test_models = {
        "Naive t-1",
        "Naive t-24",
        "Linear Regression",
        "Random Forest mặc định",
        "XGBoost tối ưu",
    }
    prior_test = log[
        log["Tập đánh giá"].eq("Test") & log["Mô hình"].isin(test_models)
    ]
    if not prior_test.empty:
        raise RuntimeError(
            "A requested model already has a Test result in the primary log; "
            "review it before running Test again: "
            + ", ".join(prior_test["Mô hình"].tolist())
        )


def _log_result(
    *,
    model: str,
    params: str,
    evaluation_set: str,
    scores: dict[str, float],
    seconds: float,
    n_rows: int,
    note: str,
) -> str:
    return log_run(
        LOG_PATH,
        ngay=TODAY,
        nguoi="Nhung",
        mo_hinh=model,
        bo_dac_trung=FEATURE_SET,
        cach_chia=SPLIT_DESCRIPTION,
        tham_so=params,
        tap_danh_gia=evaluation_set,
        rmse=scores["RMSE"],
        mae=scores["MAE"],
        r2=scores["R2"],
        thoi_gian_s=round(seconds, 4),
        nhan_xet=f"{note} n={n_rows}; {RUN_TAG}.",
    )


def _save_grid_candidates(search) -> None:
    from openpyxl import load_workbook

    workbook = load_workbook(LOG_PATH)
    sheet = workbook["xgb_grid_candidates"]
    existing = {sheet.cell(row, 1).value for row in range(2, sheet.max_row + 1)}
    cv = search.cv_results_
    for i, params in enumerate(cv["params"]):
        candidate_id = f"D6-NH-C{i + 1:02d}"
        if candidate_id in existing:
            continue
        sheet.append(
            [
                candidate_id,
                int(cv["rank_test_rmse"][i]),
                json.dumps(params, ensure_ascii=False, sort_keys=True),
                "CV-Train",
                -float(cv["mean_test_rmse"][i]),
                float(cv["std_test_rmse"][i]),
                -float(cv["mean_test_mae"][i]),
                float(cv["mean_test_r2"][i]),
                float(cv["mean_fit_time"][i]),
            ]
        )
    workbook.save(LOG_PATH)


def run_experiment() -> dict:
    """Fit/CV on the common Train rows, then evaluate each final Test model once."""
    existing_log = read_log(LOG_PATH)
    _assert_not_previously_run(existing_log)

    data = load_model_data(FEATURES_PATH)
    train, test = time_split(data)
    features = feature_columns(data)
    X_train, y_train = train[features], train["target_t_plus_1"]
    X_test, y_test = test[features], test["target_t_plus_1"]
    if (len(train), len(test)) != (25_545, 8_272):
        raise ValueError(
            f"Unexpected common row counts: Train={len(train)}, Test={len(test)}"
        )
    if not data.index.is_monotonic_increasing:
        raise ValueError("Common data must be chronological.")

    pipelines = build_pipelines()
    results: dict[str, dict] = {
        "rows": {"common": len(data), "train": len(train), "test": len(test), "features": len(features)},
        "cv": {},
        "train": {},
        "test": {},
    }
    cv_params = {
        "Linear Regression": (
            "SimpleImputer(median) + StandardScaler + LinearRegression; random_state=42 convention (not used by estimator)"
        ),
        "Random Forest mặc định": "RandomForestRegressor(random_state=42; tham so con lai mac dinh)",
        "XGBoost mặc định": f"XGBRegressor(random_state=42; tham so con lai mac dinh; xgboost {xgboost.__version__})",
    }
    estimator_names = {
        "Linear Regression": "Linear Regression",
        "Random Forest mặc định": "Random Forest (default)",
        "XGBoost mặc định": "XGBoost (default)",
    }

    # Fixed-model CV results are recorded as soon as each evaluation completes.
    for model_name, estimator_name in estimator_names.items():
        started = perf_counter()
        cv = evaluate_train_cv(pipelines[estimator_name], X_train, y_train, n_splits=5)
        elapsed = perf_counter() - started
        scores = {
            "RMSE": cv["mean_rmse"],
            "MAE": cv["mean_mae"],
            "R2": cv["mean_r2"],
        }
        exp_id = _log_result(
            model=model_name,
            params=cv_params[model_name],
            evaluation_set="CV-Train",
            scores=scores,
            seconds=elapsed,
            n_rows=len(y_train),
            note="Mean metric cua TimeSeriesSplit 5-fold; chi dung Train.",
        )
        results["cv"][model_name] = {
            "id": exp_id,
            **scores,
            "std_rmse": cv["std_rmse"],
            "seconds": elapsed,
        }

    # Grid search is confined to Train; the best estimator is refit on all Train.
    search, search_seconds = tune_xgboost_train_cv(X_train, y_train, n_splits=5)
    best_index = search.best_index_
    cv_results = search.cv_results_
    tuned_cv_scores = {
        "RMSE": -float(cv_results["mean_test_rmse"][best_index]),
        "MAE": -float(cv_results["mean_test_mae"][best_index]),
        "R2": float(cv_results["mean_test_r2"][best_index]),
    }
    best_params = json.dumps(search.best_params_, ensure_ascii=False, sort_keys=True)
    tuned_id = _log_result(
        model="XGBoost tối ưu",
        params=f"{best_params}; base XGBRegressor(random_state=42); GridSearchCV 8 cau hinh; refit=True; xgboost {xgboost.__version__}",
        evaluation_set="CV-Train",
        scores=tuned_cv_scores,
        seconds=search_seconds,
        n_rows=len(y_train),
        note="Chon theo RMSE CV-Train 5-fold; best_estimator_ refit tren toan Train.",
    )
    results["cv"]["XGBoost tối ưu"] = {
        "id": tuned_id,
        **tuned_cv_scores,
        "std_rmse": float(cv_results["std_test_rmse"][best_index]),
        "seconds": search_seconds,
        "best_params": search.best_params_,
    }
    _save_grid_candidates(search)

    # Fit the default estimators on all Train for in-sample diagnostics.
    fitted = {
        "Linear Regression": pipelines["Linear Regression"],
        "Random Forest mặc định": pipelines["Random Forest (default)"],
        "XGBoost mặc định": pipelines["XGBoost (default)"],
        "XGBoost tối ưu": search.best_estimator_,
    }
    for model_name, estimator in fitted.items():
        started = perf_counter()
        if model_name != "XGBoost tối ưu":
            estimator.fit(X_train, y_train)
        elapsed = perf_counter() - started
        train_scores = evaluate_all(y_train, estimator.predict(X_train))
        params = (
            cv_params.get(model_name)
            if model_name != "XGBoost tối ưu"
            else f"{best_params}; XGBRegressor(random_state=42; refit tren toan Train)"
        )
        exp_id = _log_result(
            model=model_name,
            params=params,
            evaluation_set="Train",
            scores=train_scores,
            seconds=elapsed,
            n_rows=len(y_train),
            note="Metric in-sample sau khi fit tren toan bo Train.",
        )
        results["train"][model_name] = {"id": exp_id, **train_scores, "seconds": elapsed}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted["Random Forest mặc định"], MODELS_DIR / "random_forest_default_train.joblib", compress=3)
    joblib.dump(fitted["XGBoost tối ưu"], MODELS_DIR / "xgboost_best_train_cv.joblib", compress=3)

    # Final Test evaluation. All five predictions use the same 8,272 rows.
    test_predictions = {
        "Naive t-1": test["naive_t1"],
        "Naive t-24": test["naive_t24"],
    }
    naive_test_specs = (
        ("Naive t-1", test_predictions["Naive t-1"]),
        ("Naive t-24", test_predictions["Naive t-24"]),
    )
    for name, prediction in naive_test_specs:
        scores = evaluate_all(y_test, prediction)
        exp_id = _log_result(
            model=name,
            params="khong co tham so",
            evaluation_set="Test",
            scores=scores,
            seconds=0.0,
            n_rows=len(y_test),
            note="Danh gia cuoi cung; Test chi chay mot lan cho cau hinh da chot.",
        )
        results["test"][name] = {"id": exp_id, **scores, "seconds": 0.0}

    test_models = {
        "Linear Regression": fitted["Linear Regression"],
        "Random Forest mặc định": fitted["Random Forest mặc định"],
        "XGBoost tối ưu": fitted["XGBoost tối ưu"],
    }
    for name, estimator in test_models.items():
        started = perf_counter()
        test_predictions[name] = estimator.predict(X_test)
        elapsed = perf_counter() - started
        scores = evaluate_all(y_test, test_predictions[name])
        params = (
            cv_params[name]
            if name != "XGBoost tối ưu"
            else f"{best_params}; base XGBRegressor(random_state=42); cau hinh chot bang CV-Train truoc khi Test"
        )
        exp_id = _log_result(
            model=name,
            params=params,
            evaluation_set="Test",
            scores=scores,
            seconds=elapsed,
            n_rows=len(y_test),
            note="Danh gia cuoi cung; Test chi chay mot lan cho cau hinh da chot.",
        )
        results["test"][name] = {"id": exp_id, **scores, "seconds": elapsed}

    checkpoint = {
        "project": "Nhung Day 5 shared-row comparison",
        "test_start": "2009-12-01 00:00:00",
        "test_end_exclusive": "2010-12-01 00:00:00",
        "common_rows": len(data),
        "train_rows": len(train),
        "test_rows": len(test),
        "warmup_rows_removed": 168,
        "split_basis": "target timestamp t+1",
        "results": {
            name: {
                "model": name,
                "evaluation_set": "Test",
                "rmse": result["RMSE"],
                "mae": result["MAE"],
                "r2": result["R2"],
                "n_test": len(test),
                "elapsed_seconds": result["seconds"],
                "record_id": result["id"],
                "note": "Shared rows after removing warm-up, missing labels, and unavailable Naive lags.",
            }
            for name, result in results["test"].items()
        },
    }
    checkpoint_path = ROOT / "logs" / "day5_test_metrics.json"
    checkpoint_path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2, default=lambda value: np.asarray(value).tolist()))
    return results


def resume_test_evaluation() -> dict:
    """Finish Test logging after a transient workbook-save failure.

    Train/CV and the final XGBoost configuration are already recorded. This
    resumes only the not-yet-logged Test rows and refuses any duplicate Test.
    """
    log = read_log(LOG_PATH)
    if not log["Nhận xét"].fillna("").astype(str).str.contains(RUN_TAG, regex=False).any():
        raise RuntimeError("No shared-row Train/CV run is recorded to resume.")
    names = [
        "Naive t-1",
        "Naive t-24",
        "Linear Regression",
        "Random Forest mặc định",
        "XGBoost tối ưu",
    ]
    prior_test = log[log["Tập đánh giá"].eq("Test") & log["Mô hình"].isin(names)]
    if not prior_test.empty:
        raise RuntimeError("Test already contains a result for: " + ", ".join(prior_test["Mô hình"].tolist()))

    data = load_model_data(FEATURES_PATH)
    train, test = time_split(data)
    features = feature_columns(data)
    X_train, y_train = train[features], train["target_t_plus_1"]
    X_test, y_test = test[features], test["target_t_plus_1"]
    if (len(train), len(test)) != (25_545, 8_272):
        raise ValueError(f"Unexpected common row counts: Train={len(train)}, Test={len(test)}")

    pipelines = build_pipelines()
    fitted = {"Linear Regression": pipelines["Linear Regression"]}
    # Refit only the deterministic LR pipeline to recover its unlogged score.
    fitted["Linear Regression"].fit(X_train, y_train)
    fitted["Random Forest mặc định"] = joblib.load(MODELS_DIR / "random_forest_default_train.joblib")
    fitted["XGBoost tối ưu"] = joblib.load(MODELS_DIR / "xgboost_best_train_cv.joblib")

    predictions = {
        "Naive t-1": test["naive_t1"],
        "Naive t-24": test["naive_t24"],
    }
    prediction_seconds = {"Naive t-1": 0.0, "Naive t-24": 0.0}
    for name in ("Linear Regression", "Random Forest mặc định", "XGBoost tối ưu"):
        started = perf_counter()
        predictions[name] = fitted[name].predict(X_test)
        prediction_seconds[name] = perf_counter() - started

    cv_params = {
        "Linear Regression": "SimpleImputer(median) + StandardScaler + LinearRegression; random_state=42 convention (not used by estimator)",
        "Random Forest mặc định": "RandomForestRegressor(random_state=42; tham so con lai mac dinh)",
        "XGBoost tối ưu": "{\"model__learning_rate\": 0.05, \"model__max_depth\": 6, \"model__n_estimators\": 100}; base XGBRegressor(random_state=42); cau hinh chot bang CV-Train truoc khi Test",
        "Naive t-1": "khong co tham so",
        "Naive t-24": "khong co tham so",
    }
    results = {}
    for name in names:
        scores = evaluate_all(y_test, predictions[name])
        elapsed = prediction_seconds[name]
        note = "Danh gia cuoi cung tren cac dong chung; cau hinh da chot bang CV-Train truoc Test."
        if name == "Linear Regression":
            note += " Ghi lai metric sau loi luu log o lan chay dau; khong dung Test de chon mo hinh."
        exp_id = _log_result(
            model=name,
            params=cv_params[name],
            evaluation_set="Test",
            scores=scores,
            seconds=elapsed,
            n_rows=len(test),
            note=note,
        )
        results[name] = {"id": exp_id, **scores, "seconds": elapsed}

    checkpoint = {
        "project": "Nhung Day 5 shared-row comparison",
        "test_start": "2009-12-01 00:00:00",
        "test_end_exclusive": "2010-12-01 00:00:00",
        "common_rows": len(data),
        "train_rows": len(train),
        "test_rows": len(test),
        "warmup_rows_removed": 168,
        "split_basis": "target timestamp t+1",
        "results": {
            name: {
                "model": name,
                "evaluation_set": "Test",
                "rmse": scores["RMSE"],
                "mae": scores["MAE"],
                "r2": scores["R2"],
                "n_test": len(test),
                "elapsed_seconds": scores["seconds"],
                "record_id": scores["id"],
                "note": "Shared rows after removing warm-up, missing labels, and unavailable Naive lags.",
            }
            for name, scores in results.items()
        },
    }
    (ROOT / "logs" / "day5_test_metrics.json").write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    run_experiment()
