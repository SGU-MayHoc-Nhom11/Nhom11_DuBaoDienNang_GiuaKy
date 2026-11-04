"""Day 5 interpretation artifacts for the fixed Train-selected models.

Uses only Train labels for fitting the Linear Regression interpretation model.
Does not refit/tune RF or XGBoost and does not read or evaluate Test data.
"""
from __future__ import annotations

from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.modeling import prepare_train, build_pipelines

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
FIGURE_DIR = PROJECT_ROOT / "figures"
FEATURES_PATH = DATA_DIR / "features.csv"
RF_PATH = MODEL_DIR / "random_forest_default_train.joblib"
XGB_PATH = MODEL_DIR / "xgboost_best_train_cv.joblib"


def _feature_names(estimator, expected):
    names = list(getattr(estimator, "feature_names_in_", []))
    if names and names != list(expected):
        raise ValueError("Saved estimator feature order differs from features.csv")
    return names or list(expected)


def _plot_importance(frame: pd.DataFrame, model_name: str, stem: str) -> None:
    top = frame.sort_values("importance", ascending=False).head(15).sort_values("importance")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"], top["importance"], color="#444444")
    ax.set_title(f"Top 15 feature importances — {model_name}")
    ax.set_xlabel("Importance (gain/impurity as provided by the fitted estimator)")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _plot_coefficients(frame: pd.DataFrame) -> None:
    top = frame.reindex(frame["coefficient"].abs().sort_values(ascending=False).index).head(15)
    top = top.sort_values("coefficient")
    colors = ["#444444" if value >= 0 else "#9a9a9a" for value in top["coefficient"]]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"], top["coefficient"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Top 15 Linear Regression coefficients by absolute magnitude")
    ax.set_xlabel("Coefficient (per one standard deviation of the feature)")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(handles=[
        Patch(facecolor="#444444", label="Positive coefficient"),
        Patch(facecolor="#9a9a9a", label="Negative coefficient"),
    ], loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "05_linear_regression_coefficients.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "05_linear_regression_coefficients.svg", bbox_inches="tight")
    plt.close(fig)


def _draw_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        ("Hourly source", "data/processed/\nhourly_clean.csv\n\nContinuous hourly grid;\nobservations and missing flags", "#f1f1f1"),
        ("Feature construction", "src/features.py\n\nMeasurements through t;\ncalendar for t+1;\nlabel = Global_active_power(t+1)", "#f1f1f1"),
        ("Common rows + split", "src/split.py\n\nDrop 168 warm-up rows, missing labels\nand rows without Naive t-1/t-24\nSplit by label timestamp t+1", "#f1f1f1"),
        ("Train-only modeling", "Median imputer inside each fold\nStandardScaler for Linear Regression\nTimeSeriesSplit 5-fold;\nXGBoost selected by CV-Train RMSE", "#e5e5e5"),
        ("Frozen model", "models/\nxgboost_best_train_cv.joblib\n\nSelected configuration is fixed;\nno further tuning", "#e5e5e5"),
        ("One-time Test evaluation", "Predict the shared Test rows once\nsrc/evaluate.py: RMSE, MAE, R²\n\nResult recorded in\nlogs/experiment_log_nhung_day5_test.xlsx", "#dcdcdc"),
    ]
    x0, gap, width, y, height = 0.02, 0.014, 0.145, 0.33, 0.48
    for i, (title, body, color) in enumerate(boxes):
        x = x0 + i * (width + gap)
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.012", linewidth=1.2, edgecolor="#333333", facecolor=color)
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height - 0.06, title, ha="center", va="top", fontsize=10, fontweight="bold", wrap=True)
        ax.text(x + width / 2, y + height - 0.14, body, ha="center", va="top", fontsize=8.5, linespacing=1.3, wrap=True)
    # Draw arrows after boxes so they remain visible in the narrow gaps.
    for i in range(len(boxes) - 1):
        x = x0 + i * (width + gap)
        x_start = x + width
        x_end = x + width + gap
        ax.add_patch(FancyArrowPatch((x_start, y + height / 2), (x_end, y + height / 2), arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color="#111111", zorder=5))
    ax.text(0.5, 0.18, "Leakage control: split by target timestamp; all preprocessing/model selection uses Train only; Test is reserved for the final evaluation.", ha="center", va="center", fontsize=10, fontweight="bold", wrap=True)
    ax.text(0.5, 0.09, "Interpretation artifacts: Random Forest and XGBoost feature importance; Linear Regression coefficients are measured on standardized features.", ha="center", va="center", fontsize=9, wrap=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "05_pipeline_overview.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / "05_pipeline_overview.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(FEATURES_PATH)
    for path in (RF_PATH, XGB_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    features = pd.read_csv(FEATURES_PATH, parse_dates=["forecast_origin"])
    X_train, y_train = prepare_train(features)
    names = list(X_train.columns)

    rows = []
    for model_name, path in (("Random Forest", RF_PATH), ("XGBoost (selected CV-Train)", XGB_PATH)):
        pipeline = joblib.load(path)
        _feature_names(pipeline, names)
        estimator = pipeline.named_steps["model"]
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        if importances.size != len(names):
            raise ValueError(f"{model_name} importance count does not match feature count")
        importance_type = "impurity" if model_name == "Random Forest" else "gain (XGBoost estimator default)"
        rows.extend({"model": model_name, "importance_type": importance_type, "feature": feature, "importance": float(value)} for feature, value in zip(names, importances))
        model_key = "random_forest" if model_name == "Random Forest" else "xgboost"
        _plot_importance(pd.DataFrame({"feature": names, "importance": importances}), model_name, f"05_feature_importance_{model_key}")

    importance_frame = pd.DataFrame(rows)
    importance_frame["rank"] = importance_frame.groupby("model")["importance"].rank(method="first", ascending=False).astype(int)
    importance_frame.to_csv(DATA_DIR / "feature_importance_train_models.csv", index=False, encoding="utf-8-sig")

    # Fit LR on the full Train only to extract interpretable standardized coefficients.
    lr = build_pipelines()["Linear Regression"]
    lr.fit(X_train, y_train)
    lr_model = lr.named_steps["model"]
    coef_frame = pd.DataFrame({"feature": names, "coefficient": np.asarray(lr_model.coef_, dtype=float)})
    coef_frame["abs_coefficient"] = coef_frame["coefficient"].abs()
    coef_frame["rank_by_abs_coefficient"] = coef_frame["abs_coefficient"].rank(method="first", ascending=False).astype(int)
    coef_frame.to_csv(DATA_DIR / "linear_regression_train_coefficients.csv", index=False, encoding="utf-8-sig")
    _plot_coefficients(coef_frame)
    _draw_pipeline()

    print("Train rows used for interpretation:", len(y_train))
    print("Train interval:", X_train.index.min(), "to", X_train.index.max())
    print("Feature count:", len(names))
    print("Saved feature importance table: data/processed/feature_importance_train_models.csv")
    print("Saved LR coefficient table: data/processed/linear_regression_train_coefficients.csv")
    print("Saved PNG/SVG charts and pipeline diagram in figures/05_*")
    print("No Test data was loaded or evaluated by this script.")


if __name__ == "__main__":
    main()
