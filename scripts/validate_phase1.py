"""Validasi otomatis artefak Fase 1 (split, anti-leakage, notebook, laporan)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config, project_path  # noqa: E402
from src.download import EXPECTED_SHA256, sha256_file  # noqa: E402
from src.preprocessing import load_processed_splits  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"  [OK] {message}")


def main() -> None:
    cfg = load_config(ROOT / "configs" / "phase1.yaml")
    df = pd.read_csv(project_path(cfg, cfg["paths"]["raw_csv"]))
    processed_dir = project_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = project_path(cfg, cfg["paths"]["reports_dir"])

    target = cfg["data"]["target"]
    num = list(cfg["data"]["numerical_features"])
    cat = list(cfg["data"]["categorical_features"])
    features = num + cat
    drop = list(cfg["data"]["drop_columns"])

    print("1) Dataset mentah")
    check(df.shape == (10_000, 14), "raw shape = (10000, 14)")
    check(sha256_file(project_path(cfg, cfg["paths"]["raw_csv"])).lower() == EXPECTED_SHA256,
          "SHA-256 raw CSV cocok")
    check(int(df.isna().sum().sum()) == 0, "tidak ada missing value pada data mentah")

    print("2) Split stratified")
    splits = {
        name: pd.read_csv(processed_dir / "splits" / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    check([len(splits[n]) for n in ("train", "val", "test")] == [7000, 1500, 1500],
          "ukuran split = 7000 / 1500 / 1500")
    expected_cols = ["original_index"] + features + [target]
    check(all(list(part.columns) == expected_cols for part in splits.values()),
          "kolom split benar; ID/PII tidak ikut tersimpan")
    idx_sets = [set(splits[n]["original_index"]) for n in ("train", "val", "test")]
    check(sum(len(s) for s in idx_sets) == 10_000 and len(set.union(*idx_sets)) == 10_000,
          "split disjoint dan mencakup seluruh 10.000 baris")
    churn_rates = {n: splits[n][target].mean() for n in splits}
    check(all(abs(r - df[target].mean()) < 0.002 for r in churn_rates.values()),
          f"stratifikasi target terjaga: {[round(r * 100, 2) for r in churn_rates.values()]}%")

    print("3) Matriks terproses")
    proc = load_processed_splits(processed_dir)
    with (processed_dir / "preprocessing_metadata.json").open(encoding="utf-8") as fh:
        meta = json.load(fh)
    check(proc["X_train"].shape == (7000, 18) and proc["X_val"].shape == (1500, 18)
          and proc["X_test"].shape == (1500, 18), "bentuk array = (7000,18)/(1500,18)/(1500,18)")
    check(all(proc[f"X_{n}"].dtype == np.float32 for n in ("train", "val", "test")),
          "dtype semua X = float32")
    check(all(np.isfinite(proc[f"X_{n}"]).all() for n in ("train", "val", "test")),
          "tidak ada NaN/Inf pada matriks terproses")
    names = proc["feature_names"]
    check(len(names) == 18, "18 nama fitur keluaran")
    check(target not in names and not any(n.startswith(target + "_") for n in names),
          "target tidak ada pada fitur")
    check(not any(n.startswith(tuple(drop)) for n in names), "kolom ID/PII tidak ada pada fitur")

    print("4) Anti-leakage: preprocessor")
    pre = joblib.load(processed_dir / "preprocessor.joblib")
    train_raw = splits["train"][features]
    val_raw = splits["val"][features]
    X_train_re = np.asarray(pre.transform(train_raw), dtype=np.float32)
    X_val_re = np.asarray(pre.transform(val_raw), dtype=np.float32)
    check(np.allclose(X_train_re, proc["X_train"], atol=1e-6),
          "preprocessor tersimpan mereproduksi X_train")
    check(np.allclose(X_val_re, proc["X_val"], atol=1e-6),
          "preprocessor tersimpan mereproduksi X_val")

    # Statistik scaler harus sama dengan statistik Train (bukan Train+Val+Test).
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    q1 = train_raw[num].quantile(0.25).to_numpy()
    q3 = train_raw[num].quantile(0.75).to_numpy()
    med = train_raw[num].median().to_numpy()
    check(np.allclose(scaler.center_, med) and np.allclose(scaler.scale_, q3 - q1),
          "center/scale RobustScaler = median/IQR data Train saja")

    # Pembanding: scaler yang (keliru) di-fit pada seluruh data akan berbeda.
    q1_full = df[num].quantile(0.25).to_numpy()
    q3_full = df[num].quantile(0.75).to_numpy()
    med_full = df[num].median().to_numpy()
    check(not (np.allclose(scaler.center_, med_full) and np.allclose(scaler.scale_, q3_full - q1_full)),
          "statistik scaler berbeda dari statistik seluruh data (bukti tidak fit pada Val/Test)")
    check(meta["preprocessing"]["fit_on"].startswith("train only"), "metadata mencatat fit_on = train only")

    print("5) Notebook & keluaran EDA")
    notebook_path = ROOT / "notebooks" / "01_eda_phase1.ipynb"
    nb = nbformat.read(notebook_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    errors = [o for c in code_cells for o in c.get("outputs", []) if o.output_type == "error"]
    check(len(code_cells) > 0 and not errors, "notebook berhasil dieksekusi tanpa sel error")
    with_output = sum(1 for c in code_cells if c.get("outputs"))
    check(with_output == len(code_cells), f"semua {len(code_cells)} sel kode memiliki output tersimpan")

    required_tables = [
        "data_quality.csv", "numeric_summary.csv", "categorical_summary.csv",
        "correlation_spearman_numeric.csv", "numeric_target_correlation.csv",
        "cramers_v_categorical.csv", "split_summary.csv", "preprocessing_checks.csv",
        "scaling_comparison.csv", "pca_explained_variance.csv",
    ]
    missing_tables = [t for t in required_tables if not (reports_dir / "tables" / t).exists()]
    check(not missing_tables, f"{len(required_tables)} tabel wajib tersedia")
    figures = sorted((reports_dir / "figures").glob("*.png"))
    check(len(figures) >= 8, f"{len(figures)} gambar EDA tersedia")
    check((reports_dir / "phase1_report.md").exists(), "laporan naratif Fase 1 tersedia")

    print("\nSEMUA VALIDASI FASE 1 LULUS.")


if __name__ == "__main__":
    main()
