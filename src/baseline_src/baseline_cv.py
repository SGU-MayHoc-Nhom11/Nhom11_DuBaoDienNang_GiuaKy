"""
Tạo và sửa ngày 15/11/2026. Tách 04_baseline thành ba lượt CV-Train.
Kế thừa bộ lọc dòng và TimeSeriesSplit của src/split.py.
17/11/2026 (L1-L3 cuối kỳ): thêm metric Train từng fold (Train = phần fit của fold), Train toàn tập đối chiếu
EXP-002/004/006, bảng hệ số Linear Regression, và lưu thư mục lần chạy bằng luu_lan_chay() (L25).
Vẫn chỉ dùng Train; không chạm Test.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.evaluate import SEED, evaluate_all
from src.log_utils import luu_lan_chay
from src.split import TARGET, feature_columns, get_cv, load_model_data, time_split

MODELS = {"naive_t1": "Naive t-1", "naive_t24": "Naive t-24", "linear_regression": "Linear Regression"}
MA_TN = {"naive_t1": ("04a", "naive_t1_Linh", "EXP-001", "EXP-002"),
         "naive_t24": ("04b", "naive_t24_Linh", "EXP-003", "EXP-004"),
         "linear_regression": ("04c", "linear_regression_Linh", "EXP-005", "EXP-006")}


def _lr_model():
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("lr", LinearRegression())])


def run_cv(root: Path, key: str, log_path: Path):
    data = load_model_data(root / "data/processed/features.csv")
    train, _ = time_split(data)
    X, y = train[feature_columns(train)], train[TARGET]
    records, long_rows = [], []
    for fold, (fit, validation) in enumerate(get_cv().split(X), 1):
        start = perf_counter()
        if key == "linear_regression":
            model = _lr_model()
            model.fit(X.iloc[fit], y.iloc[fit])
            prediction = model.predict(X.iloc[validation])
            prediction_fit = model.predict(X.iloc[fit])
        else:
            prediction = train[key].iloc[validation]
            prediction_fit = train[key].iloc[fit]
        valid_metrics = evaluate_all(y.iloc[validation], prediction)
        train_metrics = evaluate_all(y.iloc[fit], prediction_fit)
        records.append({
            "fold": fold, "model": MODELS[key], "n_fit": len(fit), "n_val": len(validation),
            **valid_metrics, "fit_predict_seconds": perf_counter() - start,
        })
        long_rows.append({"fold": fold, "tap": "Train", "n": len(fit), **train_metrics})
        long_rows.append({"fold": fold, "tap": "Valid", "n": len(validation), **valid_metrics})
    folds = pd.DataFrame(records)
    result = pd.DataFrame([{
        "model": MODELS[key], "n_train": len(train), "n_features": len(X.columns),
        **{metric: round(float(folds[metric].mean()), 4) for metric in ("RMSE", "MAE", "R2")},
        "std_RMSE": float(folds.RMSE.std(ddof=1)),
        "file_log": str(log_path.relative_to(root)), "scope": "CV-Train only",
    }])
    folder = root / "thi_nghiem/baseline_thi_nghiem"
    folder.mkdir(parents=True, exist_ok=True)
    folds.to_csv(folder / f"{key}_folds.csv", index=False, encoding="utf-8-sig")
    result.to_csv(folder / f"{key}_summary.csv", index=False, encoding="utf-8-sig")
    print(folds.to_string(index=False))
    print(result.to_string(index=False))
    old = pd.read_excel(root / "logs/experiment_log.xlsx", sheet_name="Experiment_Log")
    reference = old.loc[(old["Mô hình"] == MODELS[key]) & (old["Tập đánh giá"] == "CV-Train")]
    if len(reference) != 1:
        raise ValueError("Cần đúng một dòng tham chiếu CV-Train.")
    comparison = pd.DataFrame([{
        "ID": reference.iloc[0]["ID"], "metric": metric,
        "historical": float(reference.iloc[0][column]), "rerun": result.iloc[0][metric],
        "delta": float(result.iloc[0][metric]) - float(reference.iloc[0][column]),
    } for metric, column in (("RMSE", "RMSE"), ("MAE", "MAE"), ("R2", "R²"))])
    comparison.to_csv(folder / f"{key}_doi_chieu.csv", index=False, encoding="utf-8-sig")
    print(comparison.to_string(index=False))
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(7, 3.5))
    axis.bar(folds.fold, folds.RMSE)
    axis.set(xlabel="Fold", ylabel="RMSE (kW)", title=f"{MODELS[key]} trên CV-Train")
    figure.tight_layout()
    path = root / "figures" / "baseline_figures" / f"04_{key}_cv_train.png"
    figure.savefig(path, dpi=150)
    plt.show()
    # --- L25: thư mục lần chạy, chỉ Train -------------------------------------------------------------
    ma, ten, exp_cv, exp_train = MA_TN[key]
    if key == "linear_regression":
        full = _lr_model().fit(X, y)
        train_all = evaluate_all(y, full.predict(X))
        coef = pd.DataFrame({"dac_trung": list(X.columns), "he_so_sau_chuan_hoa": full.named_steps["lr"].coef_})
        coef = coef.reindex(coef.he_so_sau_chuan_hoa.abs().sort_values(ascending=False).index)
    else:
        train_all, coef = evaluate_all(y, train[key]), None
    ref = old.loc[(old["Mô hình"] == MODELS[key]) & (old["Tập đánh giá"] == "Train")]
    tom_tat = {"Train_toan_tap": {**{k: float(v) for k, v in train_all.items()}, "n": len(train)},
               "doi_chieu": {"CV-Train": exp_cv, "Train": exp_train,
                             "RMSE_Train_log": float(ref.iloc[0]["RMSE"]) if len(ref) == 1 else None},
               "pham_vi": "Chi Train va CV-Train, khong cham Test"}
    run_dir = luu_lan_chay("baseline", ma, ten, nguoi="Linh", root=root, seed=SEED,
                           tham_so={"mo_hinh": MODELS[key], "tien_xu_ly": "SimpleImputer(median)+StandardScaler (fit theo fold)" if key == "linear_regression" else "khong"},
                           cach_chia="TimeSeriesSplit 5 fold trong Train (src/split.py get_cv); Test khong dung",
                           bo_dac_trung=f"{len(X.columns)} dac trung (data/processed/features.csv); Naive chi dung cot {key}" if key != "linear_regression" else f"{len(X.columns)} dac trung",
                           file_log=log_path, ket_qua_fold=pd.DataFrame(long_rows), tom_tat=tom_tat)
    comparison.to_csv(run_dir / "doi_chieu_EXP.csv", index=False, encoding="utf-8-sig")
    if coef is not None:
        coef.to_csv(run_dir / "he_so_linear_regression.csv", index=False, encoding="utf-8-sig")
    print("Thu muc lan chay:", run_dir.relative_to(root))
    return folds, result, comparison
