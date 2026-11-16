# Tác giả: Trần Đỗ Khánh Linh.
# Bổ sung thông tin và rà đường dẫn ngày 15/11/2026.
# Ngày tạo gốc theo commit đầu tiên của tệp: 2026-11-02 915d244
"""Ham danh gia dung chung cho ca nhom (Nhom 11).

Do do: RMSE (tieu chi chon cau hinh), MAE, R2.
Moi nguoi import tu day de so lieu thong nhat giua notebook, log va bao cao.

Vi du:
    from src.evaluate import evaluate_all, rmse
    scores = evaluate_all(y_test, y_pred)   # {'RMSE': ..., 'MAE': ..., 'R2': ...}
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42  # random_state thong nhat cho moi noi


def _check(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Khac kich thuoc: {y_true.shape} vs {y_pred.shape}")
    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        raise ValueError("y_true/y_pred con NaN: xu ly truoc khi danh gia")
    return y_true, y_pred


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = _check(y_true, y_pred)
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _check(y_true, y_pred)
    return float(mean_absolute_error(y_true, y_pred))


def r2(y_true, y_pred) -> float:
    y_true, y_pred = _check(y_true, y_pred)
    return float(r2_score(y_true, y_pred))


def evaluate_all(y_true, y_pred) -> dict:
    """Tra ve dict {'RMSE', 'MAE', 'R2'} (lam tron 4 chu so de ghi log)."""
    return {
        "RMSE": round(rmse(y_true, y_pred), 4),
        "MAE": round(mae(y_true, y_pred), 4),
        "R2": round(r2(y_true, y_pred), 4),
    }


if __name__ == "__main__":
    print(evaluate_all([1.0, 2.0, 3.0, 4.0], [1.1, 1.9, 3.2, 3.8]))
