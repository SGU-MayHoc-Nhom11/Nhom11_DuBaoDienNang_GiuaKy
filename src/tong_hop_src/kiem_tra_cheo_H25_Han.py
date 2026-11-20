"""H25 – Kiểm tra chéo (Hân): chạy lại từ đầu 03_features, 05a–05e, 05_models của Nhung.

Tác giả: Cao Ngọc Hân (Nhóm 11). Ngày tạo: 20/11/2026. Viết cùng Claude.

Cách làm (theo quy định kiểm tra chéo 17/11 và quy tắc ngày 20/11):
- Không sửa, không commit notebook của Nhung. Script tạo một git worktree TẠM từ origin/main mới nhất,
  chạy lại từng notebook ở đó (Restart + Run All tương đương: chạy lần lượt mọi ô từ đầu trong một namespace mới),
  rồi xoá worktree.
- Không chấm lại Test: 05a–05c, 05e chỉ chạy CV-Train/nạp mô hình; 05d có ô chặn chấm Test lần 2
  (DA_CHAM_TEST). Script kiểm tra thêm logs/experiment_log.xlsx trong worktree không đổi sau khi chạy.
- Mang về repo chính: log của từng lần chạy (đổi tên đuôi _KT_Han, đặt trong logs/<bước>_log/kiem_tra_cheo/)
  và bảng so sánh logs/mo_hinh_log/kiem_tra_cheo/H25_so_sanh_KT_Han.csv.

Chạy từ thư mục gốc repo, trong môi trường tạo từ requirements.txt:
    source .venv/bin/activate
    python src/tong_hop_src/kiem_tra_cheo_H25_Han.py
Mất khoảng 20–30 phút (05a và 05d huấn luyện Random Forest qua 5 fold).
"""
import ast, base64, datetime, hashlib, io, json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = [  # (đường dẫn notebook, thư mục log, thư mục lần chạy gốc để so, mô tả)
    ("notebooks/dac_trung_notebooks/03_features.ipynb", "dac_trung_log", None, "03 tạo đặc trưng"),
    ("notebooks/mo_hinh_notebooks/05a_random_forest_mac_dinh_Nhung.ipynb", "mo_hinh_log",
     "thi_nghiem/mo_hinh_thi_nghiem/05a_random_forest_mac_dinh_Nhung_261118-1327", "05a RF mặc định"),
    ("notebooks/mo_hinh_notebooks/05b_xgboost_mac_dinh_Nhung.ipynb", "mo_hinh_log",
     "thi_nghiem/mo_hinh_thi_nghiem/05b_xgboost_mac_dinh_Nhung_261118-1343", "05b XGBoost mặc định"),
    ("notebooks/mo_hinh_notebooks/05c_xgboost_gridsearch_Nhung.ipynb", "mo_hinh_log",
     "thi_nghiem/mo_hinh_thi_nghiem/05c_xgboost_gridsearch_Nhung_261118-1432", "05c XGBoost lưới 8 cấu hình"),
    ("notebooks/mo_hinh_notebooks/05d_random_forest_tinh_chinh_Nhung.ipynb", "mo_hinh_log",
     "thi_nghiem/mo_hinh_thi_nghiem/05d_random_forest_tinh_chinh_Nhung_261118-0011", "05d RF tinh chỉnh"),
    ("notebooks/mo_hinh_notebooks/05e_dac_trung_quan_trong_Nhung.ipynb", "mo_hinh_log",
     "thi_nghiem/mo_hinh_thi_nghiem/05e_dac_trung_quan_trong_Nhung_261118-1613", "05e đặc trưng quan trọng"),
    ("notebooks/mo_hinh_notebooks/05_models.ipynb", "mo_hinh_log", None, "05_models bảng tổng hợp"),
]
SO_FILE = ["data/processed/features.csv", "logs/experiment_log.xlsx", "models/xgboost_best_train_cv.joblib",
           "models/random_forest_tuned_train_z9.joblib", "models/random_forest_default_train_z9.joblib"]


def sh(*lenh, cwd=REPO):
    r = subprocess.run(list(lenh), cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(lenh)}\n{r.stderr}")
    return r.stdout.strip()


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest() if Path(p).exists() else "không có"


# ---------- chạy một notebook từ đầu (không cần Jupyter), output ghi lại vào notebook trong worktree ----------
class Luong(io.TextIOBase):
    def __init__(self, ten): self.ten, self.buf, self.echo = ten, [], None
    def write(self, s):
        self.buf.append(s)
        if self.echo is not None: self.echo.write(s)
        return len(s)
    def flush(self):
        if self.echo is not None: self.echo.flush()
    def lay(self):
        s = "".join(self.buf); self.buf = []; return s


def chay_notebook(duong_dan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nb = json.loads(Path(duong_dan).read_text(encoding="utf-8"))
    cwd_cu, out_cu, err_cu = os.getcwd(), sys.stdout, sys.stderr
    os.chdir(Path(duong_dan).parent)
    out, err = Luong("stdout"), Luong("stderr")
    sys.stdout, sys.stderr = out, err
    ns = {"__name__": "__main__"}
    dem, loi = 0, None
    try:
        for c in nb["cells"]:
            if c["cell_type"] != "code":
                continue
            dem += 1
            cur = []
            def xa():
                for l in (out, err):
                    s = l.lay()
                    if s: cur.append({"name": l.ten, "output_type": "stream", "text": s.splitlines(keepends=True)})
            def hien_hinh():
                for n in plt.get_fignums():
                    b = io.BytesIO(); plt.figure(n).savefig(b, format="png", bbox_inches="tight"); xa()
                    cur.append({"data": {"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": ["<Figure>"]},
                                "metadata": {}, "output_type": "display_data"})
                plt.close("all")
            plt.show = lambda *a, **k: hien_hinh()
            ns["display"] = lambda *o, **k: [xa() or cur.append({"data": {"text/plain": repr(x).splitlines(True)},
                                                                   "metadata": {}, "output_type": "display_data"}) for x in o]
            try:
                cay = ast.parse("".join(c["source"]))
                cuoi = ast.Expression(cay.body.pop().value) if cay.body and isinstance(cay.body[-1], ast.Expr) else None
                exec(compile(cay, f"<o {dem}>", "exec"), ns)
                gt = eval(compile(cuoi, f"<o {dem}>", "eval"), ns) if cuoi else None
                hien_hinh(); xa()
                if gt is not None:
                    cur.append({"data": {"text/plain": repr(gt).splitlines(True)}, "execution_count": dem,
                                "metadata": {}, "output_type": "execute_result"})
            except Exception as e:
                xa()
                cur.append({"ename": type(e).__name__, "evalue": str(e), "output_type": "error",
                            "traceback": traceback.format_exc().splitlines()})
                loi = f"ô {dem}: {type(e).__name__}: {e}"
            c["execution_count"], c["outputs"] = dem, cur
            if loi:
                break
    finally:
        for l in (out, err):
            if l.echo is not None: l.echo.flush()
        sys.stdout, sys.stderr = out_cu, err_cu
        os.chdir(cwd_cu)
    Path(duong_dan).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return dem, loi


def doc_tom_tat(thu_muc):
    p = Path(thu_muc) / "tom_tat.json"
    if not p.exists():
        return {}
    t = json.loads(p.read_text(encoding="utf-8"))
    kq = {}
    for tap in ("Train", "Valid"):
        v = t.get(tap, {})
        v = v.get("RMSE", v) if isinstance(v, dict) else {}
        if isinstance(v, dict) and "trung_binh" in v:
            kq[f"RMSE {tap} TB"] = v["trung_binh"]
    return kq


def main():
    bat_dau = datetime.datetime.now()
    print(f"H25 – kiểm tra chéo của Hân, bắt đầu {bat_dau:%d/%m/%Y %H:%M}")
    sh("git", "fetch", "origin")
    ma_main = sh("git", "rev-parse", "--short", "origin/main")
    wt = REPO.parent / f"_kt_H25_Han_{bat_dau:%H%M}"
    sh("git", "worktree", "add", "--detach", str(wt), "origin/main")
    print(f"Worktree tạm: {wt} (origin/main {ma_main})")
    md5_truoc = {f: md5(wt / f) for f in SO_FILE}
    hang = []
    try:
        for nb, buoc_log, goc, mo_ta in NOTEBOOK:
            log_truoc = set((wt / "logs").rglob("*.log"))
            tn_truoc = set(p for p in (wt / "thi_nghiem").glob("*/*") if p.is_dir())
            t0 = time.time()
            print(f"\n[{datetime.datetime.now():%H:%M}] Chạy {nb} …", flush=True)
            so_o, loi = chay_notebook(wt / nb)
            giay = time.time() - t0
            print(f"   {so_o} ô, {'LỖI ' + loi if loi else 'không lỗi'}, {giay/60:.1f} phút", flush=True)
            log_moi = sorted(set((wt / "logs").rglob("*.log")) - log_truoc)
            tn_moi = sorted(set(p for p in (wt / "thi_nghiem").glob("*/*") if p.is_dir()) - tn_truoc)
            # mang log về repo chính, đuôi _KT_Han
            dich_log = []
            for lg in log_moi:
                dich = REPO / "logs" / buoc_log / "kiem_tra_cheo" / f"{lg.stem}_KT_Han.log"
                dich.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(lg, dich)
                dich_log.append(dich.relative_to(REPO).as_posix())
            r = {"notebook": Path(nb).stem, "mo_ta": mo_ta, "so_o_code": so_o, "loi": loi or "",
                 "phut_chay": round(giay / 60, 1), "log_KT": "; ".join(dich_log),
                 "thu_muc_lan_chay_moi": "; ".join(p.name for p in tn_moi)}
            if goc and tn_moi:
                cu, moi = doc_tom_tat(REPO / goc), doc_tom_tat(tn_moi[-1])
                for k in sorted(set(cu) | set(moi)):
                    r[f"{k} (gốc)"] = round(cu[k], 6) if k in cu else None
                    r[f"{k} (KT)"] = round(moi[k], 6) if k in moi else None
                lech = [abs(cu[k] - moi[k]) for k in cu if k in moi]
                r["lech_lon_nhat"] = round(max(lech), 8) if lech else None
                if "05e" in nb:
                    a = pd.read_csv(REPO / goc / "do_quan_trong_3_mo_hinh.csv")
                    b = pd.read_csv(tn_moi[-1] / "do_quan_trong_3_mo_hinh.csv")
                    m = a.merge(b, on=["mo_hinh", "dac_trung"], suffixes=("_goc", "_kt"))
                    r["lech_lon_nhat"] = round(float((m["importance_goc"] - m["importance_kt"]).abs().max()), 8)
            hang.append(r)
        md5_sau = {f: md5(wt / f) for f in SO_FILE}
        for f in SO_FILE:
            hang.append({"notebook": "(file)", "mo_ta": f, "loi": "",
                         "lech_lon_nhat": 0 if md5_truoc[f] == md5_sau[f] else 1,
                         "log_KT": f"md5 trước {md5_truoc[f][:10]} / sau {md5_sau[f][:10]}"})
    finally:
        bang = pd.DataFrame(hang)
        ra = REPO / "logs" / "mo_hinh_log" / "kiem_tra_cheo" / "H25_so_sanh_KT_Han.csv"
        ra.parent.mkdir(parents=True, exist_ok=True)
        bang.to_csv(ra, index=False, encoding="utf-8-sig")
        sh("git", "worktree", "remove", "--force", str(wt))
        print(f"\nĐã ghi {ra.relative_to(REPO)}; đã xoá worktree tạm. origin/main {ma_main}. "
              f"Xong {datetime.datetime.now():%H:%M} ({(datetime.datetime.now() - bat_dau).seconds // 60} phút).")
        print(bang.drop(columns=["log_KT", "thu_muc_lan_chay_moi"], errors="ignore").to_string())


if __name__ == "__main__":
    main()
