"""
Tạo và sửa ngày 15/11/2026. Tách 04_baseline thành ba lượt CV-Train.
Kế thừa bộ lọc dòng và TimeSeriesSplit của src/split.py.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.evaluate import evaluate_all
from src.split import TARGET, feature_columns, get_cv, load_model_data, time_split

MODELS = {"naive_t1": "Naive t-1", "naive_t24": "Naive t-24", "linear_regression": "Linear Regression"}


def run_cv(root: Path, key: str, log_path: Path):
    data = load_model_data(root / "data/processed/features.csv")
    train, _ = time_split(data)
    X, y = train[feature_columns(train)], train[TARGET]
    records = []
    for fold, (fit, validation) in enumerate(get_cv().split(X), 1):
        start = perf_counter()
        if key == "linear_regression":
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("lr", LinearRegression()),
            ])
            model.fit(X.iloc[fit], y.iloc[fit])
            prediction = model.predict(X.iloc[validation])
        else:
            prediction = train[key].iloc[validation]
        records.append({
            "fold": fold, "model": MODELS[key], "n_fit": len(fit), "n_val": len(validation),
            **evaluate_all(y.iloc[validation], prediction),
            "fit_predict_seconds": perf_counter() - start,
        })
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
    return folds, result, comparison
