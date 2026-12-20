"""Validasi otomatis artefak Fase 2 (baseline B1/B2/B3).

Skrip ini memeriksa:
- protokol & anti-leakage (Test tidak dipakai, dimensi sesuai);
- inversi/representasi: embedding B1/B2/B3 dapat direproduksi dari artefak;
- label klaster konsisten dengan K-Means yang di-fit ulang;
- metrik utama (Silhouette, DBI, ARI, linear probe, profil risiko) cocok dengan
  perhitungan ulang;
- tabel, gambar, notebook tereksekusi, dan laporan tersedia.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
import json
import sys

import joblib
import nbformat
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    f1_score,
    roc_auc_score,
    silhouette_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autoencoder import TabularAutoencoder, encode_latent  # noqa: E402
from src.config import load_config, project_path  # noqa: E402
from src.evaluation import fit_kmeans  # noqa: E402

METHODS = ["B1", "B2", "B3"]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"  [OK] {message}")


def main() -> None:
    cfg = load_config(ROOT / "configs" / "phase2.yaml")
    processed_dir = project_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = project_path(cfg, cfg["paths"]["reports_dir"])
    artifacts_dir = project_path(cfg, cfg["paths"]["artifacts_dir"])
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"

    seeds = [int(s) for s in cfg["seeds"]]
    seed_ref = int(cfg["seed"])
    k_main = int(cfg["protocol"]["k_primary"])
    k_candidates = [int(k) for k in cfg["protocol"]["k_candidates"]]
    km_kwargs = {
        "n_init": int(cfg["protocol"]["n_init"]),
        "max_iter": int(cfg["protocol"]["max_iter"]),
        "tol": float(cfg["protocol"]["tol"]),
    }

    print("1) Protokol & anti-leakage")
    with (artifacts_dir / "experiment_metadata.json").open(encoding="utf-8") as fh:
        exp_meta = json.load(fh)
    with (artifacts_dir / "pca_metadata.json").open(encoding="utf-8") as fh:
        pca_meta = json.load(fh)
    check(exp_meta["phase"] == 2, "metadata fase = 2")
    check(exp_meta["test_set_used"] is False, "Test set tidak dipakai di Fase 2")
    check(exp_meta["evaluate_on"] == "validation", "evaluasi non-geometri pada Validation")
    check(exp_meta["seeds"] == seeds and len(seeds) >= 5, "5 seed sesuai konfigurasi")
    check(exp_meta["k_primary"] == k_main == 5, "k utama = 5")
    check(exp_meta["k_candidates"] == k_candidates, "kandidat k sesuai konfigurasi")
    check(exp_meta["n_train"] == 7000 and exp_meta["n_val"] == 1500, "ukuran Train/Val = 7000/1500")
    check(
        not any("test" in p.name.lower() for p in (artifacts_dir / "embeddings").glob("*")),
        "tidak ada embedding Test di data/phase2/embeddings",
    )

    print("2) Memuat data & representasi")
    X_train = np.load(processed_dir / "X_train.npy").astype(np.float64)
    X_val = np.load(processed_dir / "X_val.npy").astype(np.float64)
    y_train = np.load(processed_dir / "y_train.npy").astype(int)
    y_val = np.load(processed_dir / "y_val.npy").astype(int)
    with (processed_dir / "feature_names.json").open(encoding="utf-8") as fh:
        feature_names = list(json.load(fh))
    check(X_train.shape == (7000, 18) and X_val.shape == (1500, 18), "bentuk X Train/Val benar")
    check(len(feature_names) == 18 and "Exited" not in feature_names, "18 fitur, target tidak termasuk")

    emb_dir = artifacts_dir / "embeddings"
    emb: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {m: {} for m in METHODS}

    # B1 = fitur terproses
    b1_tr = np.load(emb_dir / "B1_train.npy")
    b1_va = np.load(emb_dir / "B1_val.npy")
    check(np.allclose(b1_tr, X_train.astype(np.float32), atol=1e-6), "embedding B1_train = X_train")
    check(np.allclose(b1_va, X_val.astype(np.float32), atol=1e-6), "embedding B1_val = X_val")
    emb["B1"][seed_ref] = (b1_tr.astype(np.float64), b1_va.astype(np.float64))
    for s in seeds:
        if s != seed_ref:
            emb["B1"][s] = emb["B1"][seed_ref]

    # B2 = PCA ter-fit pada Train
    pca: PCA = joblib.load(artifacts_dir / "pca.joblib")
    check(np.allclose(pca.mean_, X_train.mean(axis=0), atol=1e-8), "mean PCA = mean X_train")
    n_comp = int(pca_meta["n_components"])
    Ztr_pca = pca.transform(X_train)
    Zva_pca = pca.transform(X_val)
    b2_tr = np.load(emb_dir / "B2_train.npy")
    b2_va = np.load(emb_dir / "B2_val.npy")
    check(b2_tr.shape == (7000, n_comp) and b2_va.shape == (1500, n_comp), "bentuk embedding B2 sesuai")
    check(np.allclose(b2_tr, Ztr_pca[:, :n_comp].astype(np.float32), atol=1e-5), "B2_train = PCA(X_train)[:10]")
    check(np.allclose(b2_va, Zva_pca[:, :n_comp].astype(np.float32), atol=1e-5), "B2_val = PCA(X_val)[:10]")
    cum = np.cumsum(pca.explained_variance_ratio_)
    auto_n = int(np.searchsorted(cum, float(cfg["b2"]["variance_threshold"])) + 1)
    check(n_comp == auto_n == 10, "10 komponen = ambang 95% varians Train")
    check(abs(pca_meta["cumulative_variance_pct"] - cum[n_comp - 1] * 100) < 1e-9, "varians kumulatif metadata cocok")
    emb["B2"][seed_ref] = (b2_tr.astype(np.float64), b2_va.astype(np.float64))
    for s in seeds:
        if s != seed_ref:
            emb["B2"][s] = emb["B2"][seed_ref]

    # B3 = latent Autoencoder; verifikasi ulang semua model per seed
    torch.set_num_threads(1)
    b3_cfg = cfg["b3"]
    ae_summary = pd.read_csv(tables_dir / "ae_training_summary.csv")
    for s in seeds:
        model = TabularAutoencoder(
            input_dim=len(feature_names),
            hidden_dims=b3_cfg["hidden_dims"],
            latent_dim=b3_cfg["latent_dim"],
        )
        state = torch.load(artifacts_dir / "models" / f"B3_autoencoder_seed{s}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()
        ztr = encode_latent(model, X_train.astype(np.float32)).astype(np.float64)
        zva = encode_latent(model, X_val.astype(np.float32)).astype(np.float64)
        saved_tr = np.load(emb_dir / f"B3_seed{s}_train.npy")
        saved_va = np.load(emb_dir / f"B3_seed{s}_val.npy")
        check(saved_tr.shape == (7000, 8) and saved_va.shape == (1500, 8), f"bentuk latent B3 seed {s} = (n, 8)")
        check(np.allclose(saved_tr, ztr, atol=1e-5) and np.allclose(saved_va, zva, atol=1e-5),
              f"latent B3 seed {s} direproduksi dari bobot tersimpan")
        check(np.isfinite(saved_tr).all() and np.isfinite(saved_va).all(), f"latent B3 seed {s} finite")
        emb["B3"][s] = (saved_tr.astype(np.float64), saved_va.astype(np.float64))
    b3_ref = np.load(emb_dir / "B3_train.npy")
    check(np.allclose(b3_ref, np.load(emb_dir / "B3_seed42_train.npy"), atol=0), "B3_train.npy = B3_seed42_train.npy")
    ari_b3_ref = adjusted_rand_score(
        np.load(artifacts_dir / "clusters" / "B3_seed42_train.npy"),
        np.load(artifacts_dir / "clusters" / "B3_seed42_train.npy"),
    )
    check(ari_b3_ref == 1.0, "label B3 seed 42 terbaca")
    for m in METHODS:
        for s in seeds:
            ztr, zva = emb[m][s]
            check(ztr.shape[1] == exp_meta["methods"][m]["representation_dim"]
                  and zva.shape[1] == exp_meta["methods"][m]["representation_dim"],
                  f"dimensi {m} seed {s} = {exp_meta['methods'][m]['representation_dim']}")
            check(np.isfinite(ztr).all() and np.isfinite(zva).all(), f"{m} seed {s} tanpa NaN/Inf")

    print("3) Autoencoder: parameter, riwayat, dan early stopping")
    check(int(ae_summary["n_params"].iloc[0]) == 7130, "AE memiliki 7.130 parameter")
    for row in ae_summary.itertuples():
        s = int(row.seed)
        hist = pd.read_csv(tables_dir / f"ae_training_history_seed{s}.csv")
        check(len(hist) == int(row.epochs_run) <= int(row.epochs_max) == 400,
              f"seed {s}: epochs_run={row.epochs_run} <= 400")
        best_row = hist.loc[hist["epoch"] == int(row.best_epoch)].iloc[0]
        check(abs(best_row["val_mse"] - row.best_val_mse) < 1e-12,
              f"seed {s}: best_val_mse = val_mse pada best_epoch")
        check(abs(row.val_mse_after_restore - row.best_val_mse) < 1e-12,
              f"seed {s}: bobot terbaik dipulihkan")
    recon = pd.read_csv(tables_dir / "ae_reconstruction_by_feature.csv")
    check(len(recon) == 18 and np.allclose(recon["val_mse"].mean(), ae_summary["best_val_mse"].iloc[0], atol=1e-6),
          "rata-rata MSE rekonstruksi per fitur = best_val_mse seed 42")
    check(recon.iloc[0]["feature"] == "NumOfProducts_2" and recon.iloc[1]["feature"] == "NumOfProducts_3",
          "2 fitur dengan MSE rekonstruksi terbesar = NumOfProducts_2 dan _3")

    print("4) Label klaster & metrik geometri")
    per_seed = pd.read_csv(tables_dir / "baseline_per_seed.csv")
    summary = pd.read_csv(tables_dir / "baseline_summary.csv").set_index("method_id")
    profiles = pd.read_csv(tables_dir / "cluster_profiles.csv")
    clusters_dir = artifacts_dir / "clusters"

    labels: dict[str, dict[int, dict[str, np.ndarray]]] = {m: {} for m in METHODS}
    for m in METHODS:
        for s in seeds:
            tr = np.load(clusters_dir / f"{m}_seed{s}_train.npy").astype(int)
            va = np.load(clusters_dir / f"{m}_seed{s}_val.npy").astype(int)
            check(tr.shape == (7000,) and va.shape == (1500,), f"{m} seed {s}: bentuk label Train/Val benar")
            check(len(np.unique(tr)) == k_main and len(np.unique(va)) == k_main,
                  f"{m} seed {s}: {k_main} klaster unik di Train dan Val")
            check(tr.min() >= 0 and tr.max() < k_main and va.min() >= 0 and va.max() < k_main,
                  f"{m} seed {s}: rentang label 0..{k_main - 1}")
            labels[m][s] = {"train": tr, "val": va}

        # Reproduksi K-Means seed referensi (pakai representasi float64 asli;
        # embedding tersimpan float32 dapat menggeser inertia sedikit).
        ztr, zva = emb[m][seed_ref]
        if m == "B2":
            ztr_km = Ztr_pca[:, :n_comp]
            zva_km = Zva_pca[:, :n_comp]
        else:
            ztr_km, zva_km = ztr, zva
        km = fit_kmeans(ztr_km, k=k_main, seed=seed_ref, **km_kwargs)
        thr = labels[m][seed_ref]["train"]
        tva = labels[m][seed_ref]["val"]
        check(adjusted_rand_score(km.labels_, thr) == 1.0, f"{m} seed 42: K-Means di-fit ulang = label Train tersimpan")
        check(adjusted_rand_score(km.predict(zva_km), tva) == 1.0, f"{m} seed 42: predict Val = label Val tersimpan")

        # Metrik geometri seed referensi & per seed
        sil_ref = float(silhouette_score(ztr, thr))
        dbi_ref = float(davies_bouldin_score(ztr, thr))
        ref_row = per_seed[(per_seed["method_id"] == m) & (per_seed["seed"] == seed_ref)].iloc[0]
        check(abs(sil_ref - ref_row["silhouette_train"]) < 1e-9, f"{m}: Silhouette seed 42 cocok ({sil_ref:.4f})")
        check(abs(dbi_ref - ref_row["davies_bouldin_train"]) < 1e-9, f"{m}: DBI seed 42 cocok ({dbi_ref:.4f})")
        check(abs(float(km.inertia_) - ref_row["inertia_train"]) < 1e-6, f"{m}: inertia seed 42 cocok")
        sil_all, dbi_all = [], []
        for s in seeds:
            ztr_s, _ = emb[m][s]
            sil_s = float(silhouette_score(ztr_s, labels[m][s]["train"]))
            dbi_s = float(davies_bouldin_score(ztr_s, labels[m][s]["train"]))
            row = per_seed[(per_seed["method_id"] == m) & (per_seed["seed"] == s)].iloc[0]
            check(abs(sil_s - row["silhouette_train"]) < 1e-9 and abs(dbi_s - row["davies_bouldin_train"]) < 1e-9,
                  f"{m} seed {s}: Silhouette & DBI per seed cocok")
            sil_all.append(sil_s)
            dbi_all.append(dbi_s)
        check(abs(np.mean(sil_all) - summary.loc[m, "silhouette_mean"]) < 1e-9, f"{m}: rata-rata Silhouette cocok")
        check(abs(np.std(dbi_all, ddof=1) - summary.loc[m, "davies_bouldin_std"]) < 1e-9, f"{m}: std DBI cocok")

    print("5) Stabilitas: ARI pairwise")
    for m in METHODS:
        values = []
        for a, b in combinations(seeds, 2):
            ari = float(adjusted_rand_score(labels[m][a]["train"], labels[m][b]["train"]))
            values.append(ari)
        arr = np.asarray(values)
        check(abs(arr.mean() - summary.loc[m, "ari_mean"]) < 1e-9, f"{m}: ARI mean cocok ({arr.mean():.4f})")
        check(abs(arr.std(ddof=1) - summary.loc[m, "ari_std"]) < 1e-9, f"{m}: ARI std cocok")
        check(abs(arr.min() - summary.loc[m, "ari_min"]) < 1e-9 and abs(arr.max() - summary.loc[m, "ari_max"]) < 1e-9,
              f"{m}: ARI min/maks cocok")
        mat = pd.read_csv(tables_dir / f"ari_pairwise_{m}.csv", index_col=0).to_numpy()
        check(np.allclose(mat, mat.T) and np.allclose(np.diag(mat), 1.0), f"{m}: matriks ARI simetris, diagonal 1")
    check(abs(summary.loc["B1", "ari_mean"] - 1.0) < 1e-12, "B1 stabil sempurna (ARI = 1,0)")
    check(summary.loc["B3", "ari_mean"] < 0.5 and summary.loc["B3", "ari_min"] < 0.01,
          "B3 tidak stabil antar seed (ARI mean < 0,5; min < 0,01)")

    print("6) Linear probe")
    probe_cfg = cfg["linear_probe"]

    def probe_metrics(ztr: np.ndarray, zva: np.ndarray, seed: int) -> tuple[float, float]:
        clf = LogisticRegression(
            C=float(probe_cfg["C"]),
            class_weight=probe_cfg["class_weight"],
            max_iter=int(probe_cfg["max_iter"]),
            solver=str(probe_cfg["solver"]),
            random_state=int(seed),
        ).fit(ztr, y_train)
        proba = clf.predict_proba(zva)[:, 1]
        pred = (proba >= float(probe_cfg["threshold"])).astype(int)
        return float(roc_auc_score(y_val, proba)), float(f1_score(y_val, pred, zero_division=0))

    for m in METHODS:
        aucs, f1s = [], []
        for s in seeds:
            ztr_s, zva_s = emb[m][s]
            auc, f1 = probe_metrics(ztr_s, zva_s, s)
            row = per_seed[(per_seed["method_id"] == m) & (per_seed["seed"] == s)].iloc[0]
            check(abs(auc - row["probe_roc_auc"]) < 1e-9 and abs(f1 - row["probe_f1"]) < 1e-9,
                  f"{m} seed {s}: linear probe ROC-AUC & F1 cocok")
            aucs.append(auc)
            f1s.append(f1)
        check(abs(np.mean(aucs) - summary.loc[m, "probe_roc_auc_mean"]) < 1e-9, f"{m}: rata-rata ROC-AUC cocok")
        check(abs(np.mean(f1s) - summary.loc[m, "probe_f1_mean"]) < 1e-9, f"{m}: rata-rata F1 cocok")
    check(summary.loc["B1", "probe_roc_auc_mean"] > summary.loc["B2", "probe_roc_auc_mean"],
          "B1 mengungguli B2 pada ROC-AUC")
    check(summary.loc["B1", "probe_f1_mean"] > summary.loc["B3", "probe_f1_mean"],
          "B1 mengungguli B3 pada F1")

    print("7) Profil klaster (seed 42, Validation)")
    for m in METHODS:
        sub = profiles[profiles["method_id"] == m].sort_values("risk_order")
        check(len(sub) == k_main and int(sub["n_val"].sum()) == 1500 and int(sub["n_train"].sum()) == 7000,
              f"{m}: profil lengkap (5 baris; n Train/Val = 7000/1500)")
        va_lab = labels[m][seed_ref]["val"]
        tr_lab = labels[m][seed_ref]["train"]
        for row in sub.itertuples():
            cid = int(row.kmeans_cluster)
            churn_va = float(y_val[va_lab == cid].mean() * 100)
            churn_tr = float(y_train[tr_lab == cid].mean() * 100)
            n_va = int((va_lab == cid).sum())
            check(abs(churn_va - row.churn_rate_val_pct) < 1e-8 and abs(churn_tr - row.churn_rate_train_pct) < 1e-8
                  and n_va == int(row.n_val),
                  f"{m} klaster {cid}: n & churn rate Train/Val cocok")
        gap = sub["churn_rate_val_pct"].max() - sub["churn_rate_val_pct"].min()
        check(abs(gap - summary.loc[m, "val_churn_rate_gap_pct"]) < 1e-8, f"{m}: gap churn Val cocok")
        check(list(sub["churn_rate_val_pct"]) == sorted(sub["churn_rate_val_pct"]), f"{m}: urutan risiko menaik")
    check(summary.loc["B1", "val_churn_rate_gap_pct"] > summary.loc["B3", "val_churn_rate_gap_pct"],
          "pemisahan risiko B1 lebih lebar dari B3")

    print("8) Sensitivitas k & PCA")
    k_sens = pd.read_csv(tables_dir / "k_sensitivity.csv")
    for m in METHODS:
        sub = k_sens[k_sens["method_id"] == m].sort_values("k")
        check(list(sub["k"]) == k_candidates, f"{m}: tabel sensitivitas k lengkap (k=2..8)")
    # Hitung ulang kurva B1 penuh dari X_train
    for k in k_candidates:
        km = fit_kmeans(X_train, k=k, seed=seed_ref, **km_kwargs)
        row = k_sens[(k_sens["method_id"] == "B1") & (k_sens["k"] == k)].iloc[0]
        sil = float(silhouette_score(X_train, km.labels_))
        dbi = float(davies_bouldin_score(X_train, km.labels_))
        check(abs(sil - row["silhouette_train"]) < 1e-9 and abs(dbi - row["davies_bouldin_train"]) < 1e-9,
              f"B1 k={k}: Silhouette & DBI cocok dengan hitungan ulang")
    b3_k = k_sens[k_sens["method_id"] == "B3"]
    check(b3_k["ari_mean"].max() < 0.43, "B3: ARI rata-rata < 0,43 untuk semua k=2..8")
    pca_sens = pd.read_csv(tables_dir / "pca_sensitivity.csv").sort_values("n_components")
    check(list(pca_sens["n_components"]) == sorted(set(cfg["b2"]["sensitivity_components"] + [n_comp])),
          "sensitivitas PCA mencakup semua komponen yang dikonfigurasi + utama")
    check(int(pca_sens.loc[pca_sens["is_primary"], "n_components"].iloc[0]) == n_comp, "komponen utama ditandai benar")
    row10 = pca_sens[pca_sens["n_components"] == 10].iloc[0]
    km10 = fit_kmeans(Ztr_pca[:, :10], k=k_main, seed=seed_ref, **km_kwargs)
    check(abs(float(silhouette_score(Ztr_pca[:, :10], km10.labels_)) - row10["silhouette_train"]) < 1e-9,
          "PCA 10 komponen: Silhouette cocok dengan hitungan ulang")

    print("9) Notebook, tabel, gambar, laporan")
    notebook_path = ROOT / "notebooks" / "02_baselines_phase2.ipynb"
    nb = nbformat.read(notebook_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    errors = [o for c in code_cells for o in c.get("outputs", []) if o.output_type == "error"]
    check(len(code_cells) > 0 and not errors, "notebook Fase 2 tereksekusi tanpa error")
    with_output = sum(1 for c in code_cells if c.get("outputs"))
    check(with_output == len(code_cells), f"semua {len(code_cells)} sel kode notebook memiliki output")
    nb_out = "\n".join(
        o.get("text", "")
        for c in code_cells
        for o in c.get("outputs", [])
        if o.output_type == "stream"
    )
    check("Test set dipakai di Fase 2? False" in nb_out, "output notebook menyatakan Test tidak dipakai")
    executable_lines = [
        line.split("#", 1)[0]
        for c in code_cells
        for line in c.source.splitlines()
    ]
    check(not any("X_test" in line or "y_test" in line for line in executable_lines),
          "tidak ada kode notebook yang memuat X_test/y_test")

    required_tables = [
        "baseline_summary.csv", "baseline_per_seed.csv", "k_sensitivity.csv", "pca_sensitivity.csv",
        "ari_pairs_B1.csv", "ari_pairs_B2.csv", "ari_pairs_B3.csv",
        "ari_pairwise_B1.csv", "ari_pairwise_B2.csv", "ari_pairwise_B3.csv",
        "ae_training_summary.csv", "ae_reconstruction_by_feature.csv", "cluster_profiles.csv",
    ] + [f"ae_training_history_seed{s}.csv" for s in seeds]
    missing = [t for t in required_tables if not (tables_dir / t).exists()]
    check(not missing, f"{len(required_tables)} tabel wajib tersedia")
    figures = sorted(figures_dir.glob("*.png"))
    check(len(figures) == 8, "8 gambar Fase 2 tersedia")
    for fig_path in figures:
        with Image.open(fig_path) as im:
            im.verify()
        with Image.open(fig_path) as im:
            check(im.width >= 600 and im.height >= 300, f"gambar valid: {fig_path.name} ({im.width}x{im.height})")
    report = reports_dir / "phase2_report.md"
    check(report.exists() and report.stat().st_size > 5000, "laporan naratif Fase 2 tersedia")
    for fig_name in ["01_k_selection_b1.png", "02_pca_sensitivity.png", "03_ae_training_curves.png",
                     "04_ae_reconstruction_by_feature.png", "05_baseline_metric_comparison.png",
                     "06_k_sensitivity.png", "07_cluster_churn_profiles.png", "08_ari_pairwise_heatmaps.png"]:
        check(f"figures/{fig_name}" in report.read_text(encoding="utf-8"), f"laporan merujuk {fig_name}")

    print("\nSEMUA VALIDASI FASE 2 LULUS.")


if __name__ == "__main__":
    main()
