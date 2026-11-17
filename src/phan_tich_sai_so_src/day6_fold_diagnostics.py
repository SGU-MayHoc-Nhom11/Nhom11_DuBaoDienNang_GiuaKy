"""Ngay 6 (Linh): RMSE tung fold CV-Train va doi chieu do kho Test vs CV.

Muc dich (tra loi 4 viec Nhung nho):
  1. Xac nhan Naive t-1 / t-24 cham tren dung 8.272 dong Test nhu cac mo hinh khac.
  2. Bang chung cho muc 6.8: vi sao RMSE Test thap hon RMSE CV-Train (ke ca Naive).
  3. RMSE tung fold (Naive, LR, RF, XGBoost toi uu) + chenh lech ghep cap theo fold.

Khong chon/tinh chinh mo hinh o day. Test chi dung de MO TA (std nhan, ty le dinh),
khong dung de chon cau hinh. Chay tu thu muc goc repo:  python -m src.phan_tich_sai_so_src.day6_fold_diagnostics
Neu may chua cai xgboost, phan XGBoost se bi bo qua (in canh bao) -> Nhung chay lai tren may co xgboost.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate import SEED
from src.split import NAIVE_COLS, TARGET, feature_columns, get_cv, load_model_data, time_split

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "phan_tich_sai_so_data"  # 17/11/2026 Hân: bảng kết quả tách khỏi data/processed


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def season(month: int) -> str:
    return "Dong" if month in (12, 1, 2) else "Xuan" if month in (3, 4, 5) else "He" if month in (6, 7, 8) else "Thu"


def build_models() -> dict[str, Pipeline]:
    imp = lambda: SimpleImputer(strategy="median", keep_empty_features=True)
    models = {
        "Linear Regression": Pipeline([("imputer", imp()), ("scaler", StandardScaler()), ("model", LinearRegression())]),
        "Random Forest mac dinh": Pipeline([("imputer", imp()), ("model", RandomForestRegressor(random_state=SEED, n_jobs=-1))]),
    }
    try:
        from xgboost import XGBRegressor

        models["XGBoost toi uu"] = Pipeline(
            [("imputer", imp()), ("model", XGBRegressor(random_state=SEED, learning_rate=0.05, max_depth=6, n_estimators=100))]
        )
    except ImportError:
        print("CANH BAO: chua cai xgboost -> bo qua XGBoost toi uu (chay lai tren may co xgboost).")
    return models


def historical_diagnostics(*, allow_test=False) -> None:
    if not allow_test:
        raise RuntimeError("Chẩn đoán lịch sử có sử dụng Test. Xem các CSV đã lưu hoặc notebook 06 chế độ CV-Train.")
    data = load_model_data(ROOT / "data" / "processed" / "features.csv")
    train, test = time_split(data)
    feats = feature_columns(data)
    X, y = train[feats], train[TARGET]

    # --- Viec 1: Naive tren dung tap Test chung ---
    assert len(test) == 8272, len(test)
    assert test[NAIVE_COLS].notna().all().all(), "Naive co NaN tren Test"
    naive_rows = []
    for c in NAIVE_COLS:
        e = test[TARGET] - test[c]
        r2 = 1 - (e**2).sum() / ((test[TARGET] - test[TARGET].mean())**2).sum()
        naive_rows.append({"baseline": c, "n_test": len(test), "RMSE": rmse(test[TARGET], test[c]),
                           "MAE": e.abs().mean(), "R2": r2})
        print(f"{c}: n={len(test)} RMSE={rmse(test[TARGET], test[c]):.4f} MAE={e.abs().mean():.4f} R2={r2:.4f}")
    pd.DataFrame(naive_rows).to_csv(OUT / "day6_naive_test.csv", index=False, encoding="utf-8-sig")

    # --- Viec 3: RMSE tung fold ---
    models = build_models()
    rows = []
    for k, (a, b) in enumerate(get_cv().split(X), 1):
        yb = y.iloc[b]
        r = {
            "fold": k, "n_fit": len(a), "n_val": len(b),
            "nhan_dau": str(train.index[b[0]] + pd.Timedelta(hours=1)),
            "nhan_cuoi": str(train.index[b[-1]] + pd.Timedelta(hours=1)),
            "y_mean": yb.mean(), "y_std": yb.std(),
            "Naive t-1": rmse(yb, train["naive_t1"].iloc[b]),
            "Naive t-24": rmse(yb, train["naive_t24"].iloc[b]),
        }
        for name, m in models.items():
            m.fit(X.iloc[a], y.iloc[a])
            r[name] = rmse(yb, m.predict(X.iloc[b]))
        rows.append(r)
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "day6_fold_rmse_cv_train.csv", index=False, encoding="utf-8-sig")

    # chenh lech ghep cap theo fold (cung fold = cung do kho)
    pairs = []
    names = [c for c in folds.columns if c in models or c.startswith("Naive")]
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            d = folds[p] - folds[q]
            pairs.append({"A": p, "B": q, "mean_A_minus_B": d.mean(), "std_diff": d.std(ddof=1),
                          "so_fold_A_thap_hon": int((d < 0).sum()), "n_fold": len(d)})
    pd.DataFrame(pairs).to_csv(OUT / "day6_fold_paired_diff.csv", index=False, encoding="utf-8-sig")

    # --- Viec 2: do kho Test vs CV (mo ta, khong chon mo hinh) ---
    cv_val = train.iloc[len(train) - 5 * 4257:]
    def desc(df):
        s = pd.Series([season(m) for m in (df.index + pd.Timedelta(hours=1)).month], index=df.index)
        out = {"n": len(df), "y_mean": df[TARGET].mean(), "y_std": df[TARGET].std(),
               "ty_le_>3kW": (df[TARGET] > 3).mean(), "p95": df[TARGET].quantile(.95),
               "|thay_doi_1h|": (df[TARGET] - df["naive_t1"]).abs().mean(),
               "Naive t-1 RMSE": rmse(df[TARGET], df["naive_t1"])}
        for sn in ["Dong", "Xuan", "He", "Thu"]:
            m = s == sn
            out[f"Naive t-1 RMSE {sn}"] = rmse(df.loc[m, TARGET], df.loc[m, "naive_t1"])
            out[f"y_std {sn}"] = df.loc[m, TARGET].std()
        return out
    pd.DataFrame({"CV-Train (valid gop 5 fold)": desc(cv_val), "Test": desc(test)}).to_csv(
        OUT / "day6_test_vs_cv_difficulty.csv", encoding="utf-8-sig")
    print(folds.round(4).to_string())
    print(pd.DataFrame(pairs).round(4).to_string())


def main() -> None:
    """Đọc kết quả lịch sử đã lưu, phù hợp lượt cuối kỳ."""
    for name in ("day6_fold_rmse_cv_train.csv", "day6_fold_paired_diff.csv", "day6_test_vs_cv_difficulty.csv"):
        path = OUT / name
        print(f"\nNguồn {path.relative_to(ROOT)}")
        print(pd.read_csv(path).to_string(index=False))


if __name__ == "__main__":
    main()
