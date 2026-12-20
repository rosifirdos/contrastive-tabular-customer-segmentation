"""Validasi otomatis artefak Fase 4 (evaluasi final Test holdout).

Skrip ini memeriksa:
- protokol & anti-leakage (Test diunlock sekali, tidak ada fitting pada Test;
  fase 2-3 tetap tidak memakai Test);
- reproduksi embedding Test dari model Train yang tersimpan (B1/B2/B3/M1);
- label klaster Test, metrik geometri, ARI Train/Test, linear probe Val/Test;
- tabel ringkasan, delta Val-Test, konfirmasi ablasi, acceptance Val/Test;
- profil segmen Test, analisis borderline, HDBSCAN eksploratif, UMAP (fit Train);
- gambar, laporan naratif, dan notebook tereksekusi.
"""

from __future__ import annotations

import json
import sys
import warnings
from itertools import combinations
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
import torch
import umap
from PIL import Image
from sklearn.cluster import HDBSCAN
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_samples,
    silhouette_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.autoencoder import TabularAutoencoder, encode_latent  # noqa: E402
from src.config import load_config, project_path  # noqa: E402
from src.contrastive import ContrastiveEncoder, encode_representation  # noqa: E402
from src.evaluation import effective_rank, fit_kmeans, pairwise_ari  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"  [OK] {message}")


def _close(a: float, b: float, tol: float = 1e-7) -> bool:
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return True
    return bool(abs(a - b) <= tol)


def main() -> None:
    cfg = load_config(ROOT / "configs" / "phase4.yaml")
    processed_dir = project_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = project_path(cfg, cfg["paths"]["reports_dir"])
    artifacts_dir = project_path(cfg, cfg["paths"]["artifacts_dir"])
    p2_reports = project_path(cfg, cfg["paths"]["phase2_reports_dir"])
    p2_artifacts = project_path(cfg, cfg["paths"]["phase2_artifacts_dir"])
    p3_reports = project_path(cfg, cfg["paths"]["phase3_reports_dir"])
    p3_artifacts = project_path(cfg, cfg["paths"]["phase3_artifacts_dir"])
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"

    seeds = [int(s) for s in cfg["seeds"]]
    seed_ref = int(cfg["seed"])
    k_main = int(cfg["protocol"]["k_primary"])
    km_kwargs = {
        "n_init": int(cfg["protocol"]["n_init"]),
        "max_iter": int(cfg["protocol"]["max_iter"]),
        "tol": float(cfg["protocol"]["tol"]),
    }
    probe_kwargs = {
        "C": float(cfg["linear_probe"]["C"]),
        "class_weight": cfg["linear_probe"]["class_weight"],
        "max_iter": int(cfg["linear_probe"]["max_iter"]),
        "solver": cfg["linear_probe"]["solver"],
        "threshold": float(cfg["linear_probe"]["threshold"]),
    }

    # ------------------------------------------------------------------ 1
    print("1) Protokol & anti-leakage")
    with (artifacts_dir / "experiment_metadata.json").open(encoding="utf-8") as fh:
        meta = json.load(fh)
    with (p3_artifacts / "experiment_metadata.json").open(encoding="utf-8") as fh:
        meta3 = json.load(fh)
    with (p2_artifacts / "experiment_metadata.json").open(encoding="utf-8") as fh:
        meta2 = json.load(fh)
    check(meta["phase"] == 4, "metadata fase = 4")
    check(meta["test_set_used"] is True and meta["test_unlocked"] is True, "Test diunlock di Fase 4")
    check(meta["fit_on_test"] is False, "metadata menyatakan fit_on_test = False")
    check(meta["evaluate_on"] == ["validation", "test"], "evaluasi pada Validation dan Test")
    check("single final" in meta["test_usage"].lower(), "Test dipakai sekali untuk evaluasi final")
    check(meta2["test_set_used"] is False and meta2["evaluate_on"] == "validation", "Fase 2 tetap tidak memakai Test")
    check(meta3["test_set_used"] is False and meta3["evaluate_on"] == "validation", "Fase 3 tetap tidak memakai Test")
    check(meta["seeds"] == seeds and len(seeds) == 5, "5 seed sesuai konfigurasi")
    check(meta["seed_reference"] == seed_ref == 42, "seed referensi = 42")
    check(meta["k_primary"] == k_main == 5, "k utama = 5")
    check(meta["n_train"] == 7000 and meta["n_val"] == 1500 and meta["n_test"] == 1500, "ukuran Train/Val/Test = 7000/1500/1500")
    main_id = str(cfg["main_config"])
    check(meta["main_config_id"] == main_id == "M1_p04_t02" == meta3["main_config_id"], "konfigurasi utama konsisten Fase 3-4")
    ordered_ids = list(meta3["ordered_config_ids"])
    check(meta["ordered_config_ids"] == ordered_ids and len(ordered_ids) == 5, "5 konfigurasi M1 diwariskan dari Fase 3")
    primary = list(meta["primary_methods"])
    check(primary == ["B1", "B2", "B3", main_id], "metode primer = B1, B2, B3, M1 utama")
    for name in ("embeddings", "clusters_test", "probe_proba", "umap", "hdbscan"):
        check((artifacts_dir / name).exists(), f"direktori artefak data/phase4/{name} ada")
    for fig_or_tab in (reports_dir / "phase4_report.md",):
        check(fig_or_tab.exists(), f"berkas {fig_or_tab.name} ada")

    # ------------------------------------------------------------------ 2
    print("2) Data & embedding Test dari model tersimpan (tanpa fitting pada Test)")
    X_train = np.load(processed_dir / "X_train.npy").astype(np.float64)
    X_val = np.load(processed_dir / "X_val.npy").astype(np.float64)
    X_test = np.load(processed_dir / "X_test.npy").astype(np.float64)
    y_train = np.load(processed_dir / "y_train.npy").astype(int)
    y_val = np.load(processed_dir / "y_val.npy").astype(int)
    y_test = np.load(processed_dir / "y_test.npy").astype(int)
    with (processed_dir / "feature_names.json").open(encoding="utf-8") as fh:
        feature_names = list(json.load(fh))
    check(X_train.shape == (7000, 18) and X_val.shape == (1500, 18) and X_test.shape == (1500, 18), "bentuk X Train/Val/Test benar")
    check(len(feature_names) == 18 and "Exited" not in feature_names, "18 fitur, target tidak termasuk")
    check(np.isfinite(X_train).all() and np.isfinite(X_val).all() and np.isfinite(X_test).all(), "tidak ada NaN/Inf")
    check(abs(y_train.mean() - meta["overall_train_churn_pct"] / 100.0) < 1e-9, "churn Train sesuai metadata")
    check(abs(y_val.mean() - meta["overall_val_churn_pct"] / 100.0) < 1e-9, "churn Val sesuai metadata")
    check(abs(y_test.mean() - meta["overall_test_churn_pct"] / 100.0) < 1e-9, "churn Test sesuai metadata")

    emb_dir = artifacts_dir / "embeddings"
    # B1
    B1_train = np.load(p2_artifacts / "embeddings" / "B1_train.npy").astype(np.float64)
    B1_val = np.load(p2_artifacts / "embeddings" / "B1_val.npy").astype(np.float64)
    B1_test = np.load(emb_dir / "B1_test.npy").astype(np.float64)
    check(np.allclose(B1_train, X_train, atol=1e-6) and np.allclose(B1_val, X_val, atol=1e-6), "B1_train/val = X_train/val ter-scale")
    check(np.array_equal(B1_test, X_test), "B1_test = X_test (tanpa fitting)")
    # B2
    pca = joblib.load(p2_artifacts / "pca.joblib")
    with (p2_artifacts / "pca_metadata.json").open(encoding="utf-8") as fh:
        pca_meta = json.load(fh)
    check("train" in str(pca_meta.get("fit_on", "")).lower(), "PCA di-fit pada Train")
    B2_train = np.load(p2_artifacts / "embeddings" / "B2_train.npy").astype(np.float64)
    B2_val = np.load(p2_artifacts / "embeddings" / "B2_val.npy").astype(np.float64)
    B2_test = np.load(emb_dir / "B2_test.npy").astype(np.float64)
    check(np.allclose(B2_test, pca.transform(X_test)[:, :10], atol=1e-5), "B2_test = PCA.transform(X_test)[:, :10]")
    check(np.allclose(B2_train, pca.transform(X_train)[:, :10], atol=1e-5), "B2_train konsisten dengan PCA")
    check(np.allclose(B2_val, pca.transform(X_val)[:, :10], atol=1e-5), "B2_val konsisten dengan PCA")
    # B3
    b3_meta = meta2["methods"]["B3"]
    b3_emb: dict[int, dict[str, np.ndarray]] = {s: {} for s in seeds}
    max_diff_b3 = 0.0
    for s in seeds:
        ae = TabularAutoencoder(input_dim=18, hidden_dims=b3_meta["hidden_dims"], latent_dim=int(b3_meta["representation_dim"]))
        ae.load_state_dict(torch.load(p2_artifacts / "models" / f"B3_autoencoder_seed{s}.pt", map_location="cpu", weights_only=True))
        ae.eval()
        ztr = np.load(p2_artifacts / "embeddings" / f"B3_seed{s}_train.npy").astype(np.float64)
        zva = np.load(p2_artifacts / "embeddings" / f"B3_seed{s}_val.npy").astype(np.float64)
        zte_saved = np.load(emb_dir / f"B3_seed{s}_test.npy").astype(np.float64)
        zte_live = encode_latent(ae, X_test.astype(np.float32)).astype(np.float64)
        max_diff_b3 = max(max_diff_b3, float(np.max(np.abs(zte_live - zte_saved))))
        check(zte_saved.shape == (1500, 8) and np.isfinite(zte_saved).all(), f"B3 seed {s} embedding Test bentuk/finite benar")
        b3_emb[s] = {"train": ztr, "val": zva, "test": zte_saved}
    check(max_diff_b3 < 1e-4, f"5 encoder B3 mereproduksi embedding Test (selisih maks {max_diff_b3:.2e})")
    # M1
    enc_cfg = meta3["encoder"]
    m1_emb: dict[str, dict[int, dict[str, np.ndarray]]] = {cid: {s: {} for s in seeds} for cid in ordered_ids}
    max_diff_m1 = 0.0
    for cid in ordered_ids:
        for s in seeds:
            model = ContrastiveEncoder(
                input_dim=18,
                hidden_dims=enc_cfg["hidden_dims"],
                projection_hidden_dims=enc_cfg["projection_hidden_dims"],
                projection_dim=int(enc_cfg["projection_dim"]),
                norm=enc_cfg["norm"],
                activation=enc_cfg["activation"],
                dropout=float(enc_cfg["dropout"]),
            )
            model.load_state_dict(torch.load(p3_artifacts / "models" / f"M1_{cid}_seed{s}.pt", map_location="cpu", weights_only=True))
            model.eval()
            ztr = np.load(p3_artifacts / "embeddings" / f"M1_{cid}_seed{s}_train.npy").astype(np.float64)
            zva = np.load(p3_artifacts / "embeddings" / f"M1_{cid}_seed{s}_val.npy").astype(np.float64)
            zte_saved = np.load(emb_dir / f"M1_{cid}_seed{s}_test.npy").astype(np.float64)
            zte_live = encode_representation(model, X_test.astype(np.float32)).astype(np.float64)
            max_diff_m1 = max(max_diff_m1, float(np.max(np.abs(zte_live - zte_saved))))
            if zte_saved.shape != (1500, 64) or not np.isfinite(zte_saved).all():
                raise AssertionError(f"embedding Test M1 salah untuk {cid} seed {s}")
            m1_emb[cid][s] = {"train": ztr, "val": zva, "test": zte_saved}
    check(max_diff_m1 < 1e-4, f"25 encoder M1 mereproduksi embedding Test (selisih maks {max_diff_m1:.2e})")

    # ------------------------------------------------------------------ 3
    print("3) Evaluasi 40 run: K-Means, metrik Test, linear probe, label tersimpan")
    per_seed = pd.read_csv(tables_dir / "test_per_seed.csv")
    method_order = ["B1", "B2", "B3"] + ordered_ids
    check(len(per_seed) == 40, "test_per_seed berisi 40 run (8 metode x 5 seed)")
    check(
        set(map(tuple, per_seed[["method_id", "seed"]].to_numpy())) == {(m, s) for m in method_order for s in seeds},
        "semua pasangan metode x seed lengkap",
    )

    def emb_for(mid: str, s: int) -> dict[str, np.ndarray]:
        if mid == "B1":
            return {"train": B1_train, "val": B1_val, "test": B1_test}
        if mid == "B2":
            return {"train": B2_train, "val": B2_val, "test": B2_test}
        if mid == "B3":
            return b3_emb[s]
        return m1_emb[mid][s]

    def train_labels_path(mid: str, s: int) -> Path:
        if mid in ("B1", "B2", "B3"):
            return p2_artifacts / "clusters" / f"{mid}_seed{s}_train.npy"
        return p3_artifacts / "clusters" / f"M1_{mid}_seed{s}_train.npy"

    def test_label_prefix(mid: str) -> str:
        return mid if mid in ("B1", "B2", "B3") else f"M1_{mid}"

    labels_store: dict[str, dict[int, dict[str, np.ndarray]]] = {m: {} for m in method_order}
    centroids_store: dict[tuple[str, int], np.ndarray] = {}
    proba_test_store: dict[tuple[str, int], np.ndarray] = {}
    max_metric_diff = 0.0
    max_probe_diff = 0.0
    for mid in method_order:
        for s in seeds:
            E = emb_for(mid, s)
            Ztr, Zva, Zte = E["train"], E["val"], E["test"]
            km = fit_kmeans(Ztr, k=k_main, seed=s, **km_kwargs)
            ltr = km.labels_.astype(np.int64)
            lva = km.predict(Zva).astype(np.int64)
            lte = km.predict(Zte).astype(np.int64)
            saved_tr = np.load(train_labels_path(mid, s)).astype(np.int64)
            saved_va = np.load(
                (p2_artifacts if mid in ("B1", "B2", "B3") else p3_artifacts)
                / "clusters"
                / f"{mid if mid in ('B1', 'B2', 'B3') else 'M1_' + mid}_seed{s}_val.npy"
            ).astype(np.int64)
            saved_te = np.load(artifacts_dir / "clusters_test" / f"{test_label_prefix(mid)}_seed{s}_test.npy").astype(np.int64)
            if not (np.array_equal(saved_tr, ltr) and np.array_equal(saved_va, lva) and np.array_equal(saved_te, lte)):
                raise AssertionError(f"label tidak cocok dengan K-Means/predict ({mid}, seed {s})")
            labels_store[mid][s] = {"train": ltr, "val": lva, "test": lte}
            centroids_store[(mid, s)] = np.asarray(km.cluster_centers_, dtype=np.float64)

            row = per_seed[(per_seed["method_id"] == mid) & (per_seed["seed"] == s)].iloc[0]
            checks = {
                "silhouette_train": silhouette_score(Ztr, ltr),
                "davies_bouldin_train": davies_bouldin_score(Ztr, ltr),
                "inertia_train": float(km.inertia_),
                "silhouette_test": silhouette_score(Zte, lte),
                "davies_bouldin_test": davies_bouldin_score(Zte, lte),
                "effective_rank_train": effective_rank(Ztr),
            }
            sizes = np.bincount(lte, minlength=k_main)
            checks["min_cluster_size_test"] = float(sizes.min())
            checks["max_cluster_size_test"] = float(sizes.max())
            churn_clusters = [float(y_test[lte == j].mean() * 100.0) for j in range(k_main)]
            checks["test_churn_rate_min_pct"] = min(churn_clusters)
            checks["test_churn_rate_max_pct"] = max(churn_clusters)
            checks["test_churn_rate_gap_pct"] = max(churn_clusters) - min(churn_clusters)
            for key, val in checks.items():
                diff = abs(float(row[key]) - float(val))
                max_metric_diff = max(max_metric_diff, diff)
                if diff > (1e-5 if key == "inertia_train" else 1e-8):
                    raise AssertionError(f"metrik {key} tidak cocok ({mid}, seed {s}): {row[key]} vs {val}")

            clf = LogisticRegression(
                C=float(probe_kwargs["C"]),
                class_weight=probe_kwargs["class_weight"],
                max_iter=int(probe_kwargs["max_iter"]),
                solver=probe_kwargs["solver"],
                random_state=s,
            )
            clf.fit(Ztr, y_train)
            for part, Z, y in (("val", Zva, y_val), ("test", Zte, y_test)):
                proba = clf.predict_proba(Z)[:, 1]
                pred = (proba >= float(probe_kwargs["threshold"])).astype(int)
                pvals = {
                    f"probe_roc_auc_{part}": float(roc_auc_score(y, proba)),
                    f"probe_f1_{part}": float(f1_score(y, pred, zero_division=0)),
                    f"probe_precision_{part}": float(precision_score(y, pred, zero_division=0)),
                    f"probe_recall_{part}": float(recall_score(y, pred, zero_division=0)),
                    f"probe_accuracy_{part}": float(accuracy_score(y, pred)),
                }
                for key, val in pvals.items():
                    diff = abs(float(row[key]) - val)
                    max_probe_diff = max(max_probe_diff, diff)
                    if diff > 1e-8:
                        raise AssertionError(f"{key} tidak cocok ({mid}, seed {s}): {row[key]} vs {val}")
                if part == "test":
                    proba_test_store[(mid, s)] = proba
            if mid in primary:
                saved_proba = np.load(artifacts_dir / "probe_proba" / f"{mid}_seed{s}_test_proba.npy").astype(np.float64)
                if float(np.max(np.abs(saved_proba - proba_test_store[(mid, s)]))) > 1e-5:
                    raise AssertionError(f"proba Test tersimpan tidak cocok ({mid}, seed {s})")
    check(max_metric_diff <= 1e-5, f"metrik geometri/churn semua 40 run cocok (selisih maks {max_metric_diff:.2e})")
    check(max_probe_diff <= 1e-8, f"linear probe Val/Test semua 40 run cocok (selisih maks {max_probe_diff:.2e})")
    check(True, "label Train/Val/Test dan proba Test tersimpan cocok dengan refit")

    # ------------------------------------------------------------------ 4
    print("4) ARI Train/Test & ringkasan metode primer")
    ari_df = pd.read_csv(tables_dir / "ari_stability_train_test.csv")
    check(len(ari_df) == 8 and list(ari_df["method_id"]) == method_order, "ari_stability_train_test berisi 8 metode berurutan")
    ari_store: dict[str, dict[str, dict]] = {}
    for mid in method_order:
        ari_tr = pairwise_ari({s: labels_store[mid][s]["train"] for s in seeds})
        ari_te = pairwise_ari({s: labels_store[mid][s]["test"] for s in seeds})
        ari_store[mid] = {"train": ari_tr, "test": ari_te}
        r = ari_df[ari_df["method_id"] == mid].iloc[0]
        exp = {
            "ari_train_mean": ari_tr["mean"],
            "ari_train_std": ari_tr["std"],
            "ari_train_min": ari_tr["min"],
            "ari_train_max": ari_tr["max"],
            "ari_test_mean": ari_te["mean"],
            "ari_test_std": ari_te["std"],
            "ari_test_min": ari_te["min"],
            "ari_test_max": ari_te["max"],
        }
        for key, val in exp.items():
            if not _close(r[key], val, 1e-9):
                raise AssertionError(f"{key} tidak cocok untuk {mid}: {r[key]} vs {val}")
    check(True, "ARI pairwise Train dan Test semua metode cocok")

    p2_base = pd.read_csv(p2_reports / "tables" / "baseline_summary.csv")
    p2_base["method_id"] = p2_base["method_id"].astype(str)
    p2_idx = p2_base.set_index("method_id")
    p3_sum = pd.read_csv(p3_reports / "tables" / "contrastive_summary.csv")
    p3_idx = p3_sum.set_index("config_id")
    for mid in ("B1", "B2", "B3"):
        if not (_close(p2_idx.loc[mid, "ari_mean"], ari_df.set_index("method_id").loc[mid, "ari_train_mean"], 1e-9) and _close(p2_idx.loc[mid, "ari_std"], ari_df.set_index("method_id").loc[mid, "ari_train_std"], 1e-9)):
            raise AssertionError(f"ARI Train {mid} tidak cocok dengan Fase 2")
    for cid in ordered_ids:
        if not (_close(p3_idx.loc[cid, "ari_mean"], ari_df.set_index("method_id").loc[cid, "ari_train_mean"], 1e-9) and _close(p3_idx.loc[cid, "ari_std"], ari_df.set_index("method_id").loc[cid, "ari_train_std"], 1e-9)):
            raise AssertionError(f"ARI Train {cid} tidak cocok dengan Fase 3")
    check(True, "ARI Train konsisten dengan ringkasan Fase 2 dan Fase 3")

    summary = pd.read_csv(tables_dir / "test_summary.csv")
    check(len(summary) == 4 and list(summary["method_id"]) == primary, "test_summary berisi 4 metode primer berurutan")
    for mid in primary:
        sub = per_seed[per_seed["method_id"] == mid]
        row = summary[summary["method_id"] == mid].iloc[0]
        pairs = [
            ("silhouette_train_mean", "silhouette_train_std", "silhouette_train"),
            ("davies_bouldin_train_mean", "davies_bouldin_train_std", "davies_bouldin_train"),
            ("silhouette_test_mean", "silhouette_test_std", "silhouette_test"),
            ("davies_bouldin_test_mean", "davies_bouldin_test_std", "davies_bouldin_test"),
            ("roc_auc_val_mean", "roc_auc_val_std", "probe_roc_auc_val"),
            ("f1_val_mean", "f1_val_std", "probe_f1_val"),
            ("roc_auc_test_mean", "roc_auc_test_std", "probe_roc_auc_test"),
            ("f1_test_mean", "f1_test_std", "probe_f1_test"),
            ("precision_test_mean", None, "probe_precision_test"),
            ("recall_test_mean", None, "probe_recall_test"),
            ("accuracy_test_mean", None, "probe_accuracy_test"),
            ("test_churn_rate_gap_mean_pct", None, "test_churn_rate_gap_pct"),
        ]
        for mean_col, std_col, base_col in pairs:
            if not _close(row[mean_col], sub[base_col].mean(), 1e-9):
                raise AssertionError(f"{mean_col} tidak cocok untuk {mid}")
            if std_col is not None and not _close(row[std_col], sub[base_col].std(ddof=1), 1e-9):
                raise AssertionError(f"{std_col} tidak cocok untuk {mid}")
        if not (
            _close(row["ari_train_mean"], ari_store[mid]["train"]["mean"], 1e-9)
            and _close(row["ari_test_mean"], ari_store[mid]["test"]["mean"], 1e-9)
            and _close(row["delta_roc_auc_test_minus_val"], row["roc_auc_test_mean"] - row["roc_auc_val_mean"], 1e-9)
            and _close(row["delta_f1_test_minus_val"], row["f1_test_mean"] - row["f1_val_mean"], 1e-9)
        ):
            raise AssertionError(f"nilai turunan ringkasan tidak cocok untuk {mid}")
        # gap churn Val/Test seed referensi
        lva = labels_store[mid][seed_ref]["val"]
        lte = labels_store[mid][seed_ref]["test"]
        gap_val = max(float(y_val[lva == c].mean() * 100.0) for c in range(k_main)) - min(float(y_val[lva == c].mean() * 100.0) for c in range(k_main))
        gap_te = max(float(y_test[lte == c].mean() * 100.0) for c in range(k_main)) - min(float(y_test[lte == c].mean() * 100.0) for c in range(k_main))
        if not (_close(row["val_churn_rate_gap_pct"], gap_val, 1e-8) and _close(row["test_churn_rate_gap_pct"], gap_te, 1e-8)):
            raise AssertionError(f"gap churn referensi tidak cocok untuk {mid}")
    check(True, "ringkasan 4 metode primer (mean/std/delta/gap) cocok dengan per-seed")

    delta_df = pd.read_csv(tables_dir / "val_test_delta.csv")
    check(len(delta_df) == 20, "val_test_delta berisi 20 baris")
    for r in delta_df.itertuples(index=False):
        if not (_close(r.delta_roc_auc, r.probe_roc_auc_test - r.probe_roc_auc_val, 1e-9) and _close(r.delta_f1, r.probe_f1_test - r.probe_f1_val, 1e-9)):
            raise AssertionError(f"delta Val-Test salah untuk {r.method_id} seed {r.seed}")
    check(True, "delta Val-Test konsisten")

    # ------------------------------------------------------------------ 5
    print("5) Konfirmasi ablasi, acceptance Val & Test")
    acc = pd.read_csv(tables_dir / "test_acceptance_summary.csv")
    ablation = pd.read_csv(tables_dir / "test_ablation_confirmation.csv")
    check(len(acc) == 5 and list(acc["config_id"]) == ordered_ids, "test_acceptance_summary berisi 5 konfigurasi berurutan")
    check(len(ablation) == 5 and list(ablation["config_id"]) == ordered_ids, "test_ablation_confirmation berisi 5 konfigurasi berurutan")
    b1_te = summary.set_index("method_id").loc["B1"]
    b2_te = summary.set_index("method_id").loc["B2"]
    b1_te_auc, b1_te_f1, b1_te_ari = float(b1_te["roc_auc_test_mean"]), float(b1_te["f1_test_mean"]), float(b1_te["ari_test_mean"])
    b2_te_auc, b2_te_f1, b2_te_ari = float(b2_te["roc_auc_test_mean"]), float(b2_te["f1_test_mean"]), float(b2_te["ari_test_mean"])
    b1_va_auc, b1_va_f1, b1_va_ari = float(p2_idx.loc["B1", "probe_roc_auc_mean"]), float(p2_idx.loc["B1", "probe_f1_mean"]), float(p2_idx.loc["B1", "ari_mean"])
    b2_va_auc, b2_va_f1, b2_va_ari = float(p2_idx.loc["B2", "probe_roc_auc_mean"]), float(p2_idx.loc["B2", "probe_f1_mean"]), float(p2_idx.loc["B2", "ari_mean"])
    passed_val, strict_val, passed_test, strict_test = [], [], [], []
    for cid in ordered_ids:
        r = acc[acc["config_id"] == cid].iloc[0]
        ab = ablation[ablation["config_id"] == cid].iloc[0]
        sub = per_seed[per_seed["method_id"] == cid]
        va_auc, va_f1 = float(p3_idx.loc[cid, "probe_roc_auc_mean"]), float(p3_idx.loc[cid, "probe_f1_mean"])
        va_ari = float(p3_idx.loc[cid, "ari_mean"])
        te_auc, te_f1 = float(sub["probe_roc_auc_test"].mean()), float(sub["probe_f1_test"].mean())
        te_ari = ari_store[cid]["test"]["mean"]
        if not (
            _close(r["val_roc_auc_mean"], va_auc, 1e-9) and _close(r["val_f1_mean"], va_f1, 1e-9) and _close(r["val_ari_mean"], va_ari, 1e-9)
            and _close(r["test_roc_auc_mean"], te_auc, 1e-9) and _close(r["test_f1_mean"], te_f1, 1e-9) and _close(r["test_ari_mean"], te_ari, 1e-9)
        ):
            raise AssertionError(f"nilai acceptance tidak cocok untuk {cid}")
        v_flags = {
            "val_roc_auc_gt_B1": va_auc > b1_va_auc,
            "val_roc_auc_gt_B2": va_auc > b2_va_auc,
            "val_f1_gt_B1": va_f1 > b1_va_f1,
            "val_f1_gt_B2": va_f1 > b2_va_f1,
            "val_downstream_any_beats_b1_b2": (va_auc > b1_va_auc and va_auc > b2_va_auc) or (va_f1 > b1_va_f1 and va_f1 > b2_va_f1),
            "val_downstream_both_beats_b1_b2": va_auc > b1_va_auc and va_auc > b2_va_auc and va_f1 > b1_va_f1 and va_f1 > b2_va_f1,
            "val_stability_beats_b1_b2": va_ari > max(b1_va_ari, b2_va_ari),
        }
        v_flags["val_acceptance_pass"] = v_flags["val_downstream_any_beats_b1_b2"] or v_flags["val_stability_beats_b1_b2"]
        t_flags = {
            "test_roc_auc_gt_B1": te_auc > b1_te_auc,
            "test_roc_auc_gt_B2": te_auc > b2_te_auc,
            "test_f1_gt_B1": te_f1 > b1_te_f1,
            "test_f1_gt_B2": te_f1 > b2_te_f1,
            "test_downstream_any_beats_b1_b2": (te_auc > b1_te_auc and te_auc > b2_te_auc) or (te_f1 > b1_te_f1 and te_f1 > b2_te_f1),
            "test_downstream_both_beats_b1_b2": te_auc > b1_te_auc and te_auc > b2_te_auc and te_f1 > b1_te_f1 and te_f1 > b2_te_f1,
            "test_stability_beats_b1_b2": te_ari > max(b1_te_ari, b2_te_ari),
        }
        t_flags["test_acceptance_pass"] = t_flags["test_downstream_any_beats_b1_b2"] or t_flags["test_stability_beats_b1_b2"]
        for key, val in {**v_flags, **t_flags}.items():
            if bool(r[key]) != bool(val):
                raise AssertionError(f"flag {key} salah untuk {cid}: {r[key]} vs {val}")
        if not (
            _close(r["delta_roc_auc_vs_B1_val"], va_auc - b1_va_auc, 1e-9)
            and _close(r["delta_f1_vs_B1_val"], va_f1 - b1_va_f1, 1e-9)
            and _close(r["delta_roc_auc_vs_B1_test"], te_auc - b1_te_auc, 1e-9)
            and _close(r["delta_f1_vs_B1_test"], te_f1 - b1_te_f1, 1e-9)
            and _close(r["delta_roc_auc_vs_B2_test"], te_auc - b2_te_auc, 1e-9)
            and _close(r["delta_f1_vs_B2_test"], te_f1 - b2_te_f1, 1e-9)
            and _close(r["delta_ari_vs_B2_test"], te_ari - b2_te_ari, 1e-9)
        ):
            raise AssertionError(f"delta acceptance salah untuk {cid}")
        counts = {
            "n_seeds_auc_gt_B1_test": int((sub["probe_roc_auc_test"].to_numpy() > b1_te_auc).sum()),
            "n_seeds_f1_gt_B1_test": int((sub["probe_f1_test"].to_numpy() > b1_te_f1).sum()),
            "n_seeds_auc_gt_B2_test": int((sub["probe_roc_auc_test"].to_numpy() > b2_te_auc).sum()),
            "n_seeds_f1_gt_B2_test": int((sub["probe_f1_test"].to_numpy() > b2_te_f1).sum()),
        }
        for key, val in counts.items():
            if int(r[key]) != val:
                raise AssertionError(f"{key} salah untuk {cid}")
        if not (
            _close(ab["val_roc_auc_mean"], va_auc, 1e-9) and _close(ab["val_f1_mean"], va_f1, 1e-9)
            and _close(ab["test_roc_auc_mean"], te_auc, 1e-9) and _close(ab["test_f1_mean"], te_f1, 1e-9)
            and _close(ab["test_ari_mean"], te_ari, 1e-9)
            and _close(ab["delta_roc_auc_test_minus_val"], te_auc - va_auc, 1e-9)
            and _close(ab["delta_f1_test_minus_val"], te_f1 - va_f1, 1e-9)
            and bool(ab["test_acceptance_pass"]) == bool(t_flags["test_acceptance_pass"])
            and bool(ab["val_acceptance_pass"]) == bool(v_flags["val_acceptance_pass"])
        ):
            raise AssertionError(f"tabel konfirmasi ablasi tidak cocok untuk {cid}")
        if v_flags["val_acceptance_pass"]:
            passed_val.append(cid)
        if v_flags["val_downstream_both_beats_b1_b2"]:
            strict_val.append(cid)
        if t_flags["test_acceptance_pass"]:
            passed_test.append(cid)
        if t_flags["test_downstream_both_beats_b1_b2"]:
            strict_test.append(cid)
    check(True, "semua flag, delta, dan hitungan seed acceptance Val/Test benar")
    acc_meta = meta["acceptance"]
    check(acc_meta["validation"]["passed_configs"] == passed_val, f"metadata passed Val = {passed_val}")
    check(acc_meta["validation"]["downstream_both_passed_configs"] == strict_val, f"metadata strict Val = {strict_val}")
    check(acc_meta["test"]["passed_configs"] == passed_test, f"metadata passed Test = {passed_test}")
    check(acc_meta["test"]["downstream_both_passed_configs"] == strict_test, f"metadata strict Test = {strict_test}")
    check(acc_meta["test"]["any_config_passed"] == bool(passed_test), "metadata any_config_passed Test konsisten")
    check(acc_meta["test"]["main_config_passed"] == (main_id in passed_test), "metadata main_config_passed Test konsisten")
    check(acc_meta["test"]["main_config_downstream_both"] == (main_id in strict_test), "metadata main_config_downstream_both Test konsisten")
    check(bool(acc_meta["test"]["main_config_auc_gt_b1"]) == (float(acc[acc["config_id"] == main_id]["test_roc_auc_mean"].iloc[0]) > b1_te_auc), "metadata flag main AUC > B1 Test konsisten")
    check(bool(acc_meta["test"]["main_config_f1_gt_b1"]) == (float(acc[acc["config_id"] == main_id]["test_f1_mean"].iloc[0]) > b1_te_f1), "metadata flag main F1 > B1 Test konsisten")
    best_auc = str(ablation.loc[ablation["test_roc_auc_mean"].idxmax(), "config_id"])
    best_f1 = str(ablation.loc[ablation["test_f1_mean"].idxmax(), "config_id"])
    best_ari = str(ablation.loc[ablation["test_ari_mean"].idxmax(), "config_id"])
    check(
        acc_meta["test"]["best_by_roc_auc"] == best_auc
        and acc_meta["test"]["best_by_f1"] == best_f1
        and acc_meta["test"]["best_by_ari"] == best_ari,
        "metadata best_by_* Test konsisten",
    )
    print(f"  [INFO] Val passed={passed_val}; strict={strict_val}")
    print(f"  [INFO] Test passed={passed_test}; strict={strict_test}; main AUC>B1={acc_meta['test']['main_config_auc_gt_b1']} F1>B1={acc_meta['test']['main_config_f1_gt_b1']}")

    # ------------------------------------------------------------------ 6
    print("6) Profil segmen Test (median/IQR, churn Train/Val/Test, urutan risiko dari Train)")
    profiles = pd.read_csv(tables_dir / "cluster_profiles_test.csv")
    check(len(profiles) == 20, "cluster_profiles_test berisi 4 metode x 5 klaster")
    split_train = pd.read_csv(processed_dir / "splits" / "train.csv")
    split_val = pd.read_csv(processed_dir / "splits" / "val.csv")
    split_test = pd.read_csv(processed_dir / "splits" / "test.csv")
    target = cfg["data"]["target"]
    check(target == "Exited", "target = Exited")
    check(len(split_train) == 7000 and len(split_val) == 1500 and len(split_test) == 1500, "split mentah Train/Val/Test sesuai")
    for mid in primary:
        sub = profiles[profiles["method_id"] == mid]
        if sorted(sub["risk_order"].tolist()) != [1, 2, 3, 4, 5] or sorted(sub["kmeans_cluster"].tolist()) != list(range(k_main)):
            raise AssertionError(f"profil tidak lengkap untuk {mid}")
        ltr = labels_store[mid][seed_ref]["train"]
        lva = labels_store[mid][seed_ref]["val"]
        lte = labels_store[mid][seed_ref]["test"]
        churn_tr_by_c = {c: float(split_train.loc[ltr == c, target].mean() * 100.0) for c in range(k_main)}
        order = sorted(range(k_main), key=lambda c: churn_tr_by_c[c])
        if list(sub.sort_values("risk_order")["kmeans_cluster"].astype(int)) != order:
            raise AssertionError(f"urutan risiko bukan berdasarkan churn Train untuk {mid}")
        if list(sub.sort_values("risk_order")["churn_rate_train_pct"]) != sorted(sub["churn_rate_train_pct"].tolist()):
            raise AssertionError(f"churn Train tidak menaik menurut risk_order untuk {mid}")
        for c in range(k_main):
            row = sub[sub["kmeans_cluster"] == c].iloc[0]
            t = split_train[ltr == c]
            v = split_val[lva == c]
            e = split_test[lte == c]
            if not (int(row["n_train"]) == len(t) and int(row["n_val"]) == len(v) and int(row["n_test"]) == len(e)):
                raise AssertionError(f"ukuran klaster salah {mid} klaster {c}")
            for col, n in (("share_train_pct", len(t)), ("share_val_pct", len(v)), ("share_test_pct", len(e))):
                if not _close(row[col], n / (7000 if "train" in col else 1500) * 100.0, 1e-8):
                    raise AssertionError(f"{col} salah {mid} klaster {c}")
            if not (
                _close(row["churn_rate_train_pct"], t[target].mean() * 100.0, 1e-8)
                and _close(row["churn_rate_val_pct"], v[target].mean() * 100.0, 1e-8)
                and _close(row["churn_rate_test_pct"], e[target].mean() * 100.0, 1e-8)
            ):
                raise AssertionError(f"churn rate klaster salah {mid} klaster {c}")
            for col in ["Age", "Balance", "CreditScore", "Tenure", "EstimatedSalary"]:
                q1, med, q3 = e[col].quantile(0.25), e[col].median(), e[col].quantile(0.75)
                if not (
                    _close(row[f"q1_{col}"], q1, 1e-6) and _close(row[f"median_{col}"], med, 1e-6)
                    and _close(row[f"q3_{col}"], q3, 1e-6) and _close(row[f"iqr_{col}"], q3 - q1, 1e-6)
                ):
                    raise AssertionError(f"median/IQR {col} salah {mid} klaster {c}")
                if not (q1 <= med <= q3):
                    raise AssertionError(f"urutan q1<=median<=q3 salah {mid} klaster {c}")
            share_checks = {
                "mean_NumOfProducts": e["NumOfProducts"].mean(),
                "median_NumOfProducts": e["NumOfProducts"].median(),
                "share_NumOfProducts_3plus_pct": (e["NumOfProducts"] >= 3).mean() * 100.0,
                "share_Germany_pct": (e["Geography"] == "Germany").mean() * 100.0,
                "share_Female_pct": (e["Gender"] == "Female").mean() * 100.0,
                "share_Inactive_pct": (e["IsActiveMember"] == 0).mean() * 100.0,
                "share_HasCrCard_pct": (e["HasCrCard"] == 1).mean() * 100.0,
                "share_BalanceZero_pct": (e["Balance"] == 0).mean() * 100.0,
            }
            for key, val in share_checks.items():
                if not _close(row[key], val, 1e-8):
                    raise AssertionError(f"{key} salah {mid} klaster {c}: {row[key]} vs {val}")
        srow = summary.set_index("method_id").loc[mid]
        if not _close(float(sub["churn_rate_test_pct"].max() - sub["churn_rate_test_pct"].min()), float(srow["test_churn_rate_gap_pct"]), 1e-9):
            raise AssertionError(f"gap churn Test referensi tidak cocok dengan profil untuk {mid}")
    check(True, "profil 4 metode primer cocok dengan data Test (n, churn, median/IQR, share) dan urut dari churn Train")

    # ------------------------------------------------------------------ 7
    print("7) Analisis borderline (margin centroid, kuintil, silhouette sampel)")
    n_q = 5
    border_summary = pd.read_csv(tables_dir / "borderline_summary_test.csv")
    border_overall = pd.read_csv(tables_dir / "borderline_overall.csv")
    check(len(border_summary) == 20 and len(border_overall) == 4, "tabel borderline berisi 20 baris kuintil dan 4 baris ringkasan")
    for mid in primary:
        if mid == "B1":
            E = {"train": B1_train, "test": B1_test}
        elif mid == "B2":
            E = {"train": B2_train, "test": B2_test}
        elif mid == "B3":
            E = {"train": b3_emb[seed_ref]["train"], "test": b3_emb[seed_ref]["test"]}
        else:
            E = {"train": m1_emb[mid][seed_ref]["train"], "test": m1_emb[mid][seed_ref]["test"]}
        Ztr, Zte = E["train"], E["test"]
        ltr = labels_store[mid][seed_ref]["train"]
        lte = labels_store[mid][seed_ref]["test"]
        centers = centroids_store[(mid, seed_ref)]
        dists = np.sort(np.linalg.norm(Zte[:, None, :] - centers[None, :, :], axis=2), axis=1)
        margin = dists[:, 1] - dists[:, 0]
        edges = np.quantile(margin, np.linspace(0, 1, n_q + 1))
        bins = np.clip(np.digitize(margin, edges[1:-1]), 0, n_q - 1)
        sil = silhouette_samples(Zte, lte)
        proba = proba_test_store[(mid, seed_ref)]
        sub_b = border_summary[border_summary["method_id"] == mid]
        check(sorted(sub_b["margin_quintile"].tolist()) == [1, 2, 3, 4, 5], f"{mid}: 5 kuintil borderline lengkap")
        for q in range(n_q):
            row = sub_b[sub_b["margin_quintile"] == q + 1].iloc[0]
            m = bins == q
            e = split_test.loc[m]
            exp = {
                "n_test": int(m.sum()),
                "share_test_pct": float(m.mean() * 100.0),
                "margin_min": float(margin[m].min()),
                "margin_max": float(margin[m].max()),
                "margin_mean": float(margin[m].mean()),
                "churn_rate_test_pct": float(y_test[m].mean() * 100.0),
                "silhouette_sample_mean": float(sil[m].mean()),
                "probe_proba_mean": float(proba[m].mean()),
                "share_probe_positive_pct": float((proba[m] >= float(probe_kwargs["threshold"])).mean() * 100.0),
                "median_Age": float(e["Age"].median()),
                "mean_NumOfProducts": float(e["NumOfProducts"].mean()),
                "share_Germany_pct": float((e["Geography"] == "Germany").mean() * 100.0),
                "share_Inactive_pct": float((e["IsActiveMember"] == 0).mean() * 100.0),
            }
            for key, val in exp.items():
                if not _close(row[key], val, 1e-6):
                    raise AssertionError(f"borderline {key} salah {mid} Q{q+1}: {row[key]} vs {val}")
        ov = border_overall[border_overall["method_id"] == mid].iloc[0]
        neg = sil < 0
        train_neg_share = float((silhouette_samples(Ztr, ltr) < 0).mean() * 100.0)
        churn_q1 = float(y_test[bins == 0].mean() * 100.0)
        churn_q5 = float(y_test[bins == n_q - 1].mean() * 100.0)
        exp_ov = {
            "negative_silhouette_share_pct": float(neg.mean() * 100.0),
            "churn_negative_silhouette_pct": float(y_test[neg].mean() * 100.0) if neg.any() else float("nan"),
            "churn_nonnegative_silhouette_pct": float(y_test[~neg].mean() * 100.0) if (~neg).any() else float("nan"),
            "churn_borderline_q1_pct": churn_q1,
            "churn_core_q5_pct": churn_q5,
            "borderline_minus_core_pp": churn_q1 - churn_q5,
            "overall_test_churn_pct": float(y_test.mean() * 100.0),
            "train_silhouette_neg_share_pct": train_neg_share,
        }
        for key, val in exp_ov.items():
            if not _close(ov[key], val, 1e-6):
                raise AssertionError(f"borderline overall {key} salah {mid}: {ov[key]} vs {val}")
    check(True, "borderline summary & overall cocok dengan perhitungan ulang margin/silhouette/proba")

    # ------------------------------------------------------------------ 8
    print("8) HDBSCAN eksploratif (sweep grid + stabilitas 5 seed)")
    sweep = pd.read_csv(tables_dir / "hdbscan_sweep.csv")
    seed_stab = pd.read_csv(tables_dir / "hdbscan_seed_stability.csv")
    h_ari = pd.read_csv(tables_dir / "hdbscan_ari_summary.csv")
    hcfg = cfg["hdbscan"]
    mcs_grid = [int(v) for v in hcfg["min_cluster_size_grid"]]
    ms_grid = [int(v) for v in hcfg["min_samples_grid"]]
    sel_mcs, sel_ms = int(hcfg["selected_min_cluster_size"]), int(hcfg["selected_min_samples"])
    check(len(sweep) == len(mcs_grid) * len(ms_grid) == 8, "hdbscan_sweep berisi 8 kombinasi grid")
    check(len(seed_stab) == 5 and list(seed_stab["seed"]) == seeds, "hdbscan_seed_stability berisi 5 seed")
    check(len(h_ari) == 1, "hdbscan_ari_summary berisi 1 baris")

    def hdb_row(Z: np.ndarray, y: np.ndarray, mcs: int, ms: int) -> tuple[dict, np.ndarray]:
        h = HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="euclidean", cluster_selection_method="eom", copy=True)
        lab = h.fit_predict(Z)
        mask = lab >= 0
        clusters = sorted(set(lab.tolist()) - {-1})
        sil_non = float("nan")
        dbi_non = float("nan")
        if len(clusters) > 1 and int(mask.sum()) > len(clusters):
            sil_non = float(silhouette_score(Z[mask], lab[mask]))
            dbi_non = float(davies_bouldin_score(Z[mask], lab[mask]))
        churns = [float(y[lab == c].mean() * 100.0) for c in clusters]
        return (
            {
                "n_clusters": len(clusters),
                "n_clustered": int(mask.sum()),
                "noise_n": int((~mask).sum()),
                "noise_pct": float((~mask).mean() * 100.0),
                "silhouette_non_noise": sil_non,
                "davies_bouldin_non_noise": dbi_non,
                "clustered_churn_pct": float(y[mask].mean() * 100.0) if mask.any() else float("nan"),
                "noise_churn_pct": float(y[~mask].mean() * 100.0) if (~mask).any() else float("nan"),
                "churn_min_pct": float(min(churns)) if churns else float("nan"),
                "churn_max_pct": float(max(churns)) if churns else float("nan"),
                "churn_gap_pct": float(max(churns) - min(churns)) if churns else float("nan"),
                "largest_cluster_size": int(max((lab == c).sum() for c in clusters)) if clusters else 0,
            },
            lab.astype(np.int64),
        )

    Z_main_tr = m1_emb[main_id][seed_ref]["train"]
    for r in sweep.itertuples(index=False):
        exp, _ = hdb_row(Z_main_tr, y_train, int(r.min_cluster_size), int(r.min_samples))
        for key, val in exp.items():
            if not _close(getattr(r, key), val, 1e-7):
                raise AssertionError(f"HDBSCAN sweep {key} salah (mcs={r.min_cluster_size}, ms={r.min_samples}): {getattr(r, key)} vs {val}")
    check(True, "seluruh 8 baris HDBSCAN sweep cocok dengan perhitungan ulang seed 42")
    labels_by_seed: dict[int, np.ndarray] = {}
    for s in seeds:
        exp, lab = hdb_row(m1_emb[main_id][s]["train"], y_train, sel_mcs, sel_ms)
        saved = np.load(artifacts_dir / "hdbscan" / f"hdbscan_{main_id}_seed{s}_train.npy").astype(np.int64)
        if not np.array_equal(lab, saved):
            raise AssertionError(f"label HDBSCAN tersimpan tidak cocok seed {s}")
        labels_by_seed[s] = lab
        row = seed_stab[seed_stab["seed"] == s].iloc[0]
        for key, val in exp.items():
            if not _close(row[key], val, 1e-7):
                raise AssertionError(f"HDBSCAN seed {s} {key} salah: {row[key]} vs {val}")
    h_ari_live = pairwise_ari(labels_by_seed)
    if not (
        _close(h_ari.loc[0, "ari_mean"], h_ari_live["mean"], 1e-9)
        and _close(h_ari.loc[0, "ari_std"], h_ari_live["std"], 1e-9)
        and _close(h_ari.loc[0, "ari_min"], h_ari_live["min"], 1e-9)
        and _close(h_ari.loc[0, "ari_max"], h_ari_live["max"], 1e-9)
    ):
        raise AssertionError("ARI HDBSCAN tidak cocok")
    check(_close(h_ari.loc[0, "ari_mean"], meta["hdbscan"]["seed_stability_ari"]["mean"], 1e-9), "ARI HDBSCAN cocok dengan metadata")
    print(f"  [INFO] HDBSCAN terpilih: noise seed 42 = {float(sweep[(sweep['min_cluster_size']==sel_mcs) & (sweep['min_samples']==sel_ms)]['noise_pct'].iloc[0]):.1f}%; ARI={h_ari_live['mean']:.4f}")

    # ------------------------------------------------------------------ 9
    print("9) UMAP: koordinat Train/Val/Test, ringkasan, dan reproduksi fit-on-Train")
    umap_summary = pd.read_csv(tables_dir / "umap_summary.csv")
    check(len(umap_summary) == 4 and list(umap_summary["method_id"]) == primary, "umap_summary berisi 4 metode primer")
    check(set(umap_summary["fit_on"]) == {"train"}, "UMAP fit_on = train")
    umap_cfg = cfg["umap"]
    coords_store: dict[str, dict[str, np.ndarray]] = {}
    for mid in primary:
        coords_store[mid] = {}
        for split, n in (("train", 7000), ("val", 1500), ("test", 1500)):
            p = artifacts_dir / "umap" / f"umap_{mid}_{split}.npy"
            if not p.exists():
                raise AssertionError(f"koordinat UMAP hilang: {p.name}")
            arr = np.load(p)
            if arr.shape != (n, 2) or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise AssertionError(f"koordinat UMAP tidak valid: {p.name}")
            coords_store[mid][split] = arr.astype(np.float64)
        row = umap_summary[umap_summary["method_id"] == mid].iloc[0]
        lab_tr = labels_store[mid][seed_ref]["train"]
        exp = {
            "n_train": 7000,
            "n_val": 1500,
            "n_test": 1500,
            "n_neighbors": int(umap_cfg["n_neighbors"]),
            "min_dist": float(umap_cfg["min_dist"]),
            "random_state": int(umap_cfg["random_state"]),
            "silhouette_2d_cluster_train": float(silhouette_score(coords_store[mid]["train"], lab_tr)),
            "silhouette_2d_churn_train": float(silhouette_score(coords_store[mid]["train"], y_train)),
            "umap_axis1_train_std": float(coords_store[mid]["train"][:, 0].std()),
            "umap_axis2_train_std": float(coords_store[mid]["train"][:, 1].std()),
        }
        for key, val in exp.items():
            if not _close(row[key], val, 1e-6):
                raise AssertionError(f"UMAP summary {key} salah untuk {mid}: {row[key]} vs {val}")
    check(True, "koordinat UMAP & ringkasan 2D cocok untuk 4 metode x 3 split")
    # Reproduksi UMAP M1 utama (fit Train -> transform Val/Test)
    kwargs = {
        "n_neighbors": int(umap_cfg["n_neighbors"]),
        "min_dist": float(umap_cfg["min_dist"]),
        "metric": str(umap_cfg["metric"]),
        "random_state": int(umap_cfg["random_state"]),
        "n_jobs": int(umap_cfg.get("n_jobs", 1)),
    }
    try:
        reducer = umap.UMAP(compatibility_layout=bool(umap_cfg.get("compatibility_layout", True)), **kwargs)
    except TypeError:
        reducer = umap.UMAP(**kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer.fit(m1_emb[main_id][seed_ref]["train"].astype(np.float32))
        xy_tr = reducer.embedding_.astype(np.float64)
        xy_va = reducer.transform(m1_emb[main_id][seed_ref]["val"].astype(np.float32)).astype(np.float64)
        xy_te = reducer.transform(m1_emb[main_id][seed_ref]["test"].astype(np.float32)).astype(np.float64)
    diff_tr = float(np.max(np.abs(xy_tr - coords_store[main_id]["train"])))
    diff_va = float(np.max(np.abs(xy_va - coords_store[main_id]["val"])))
    diff_te = float(np.max(np.abs(xy_te - coords_store[main_id]["test"])))
    max_diff_umap = max(diff_tr, diff_va, diff_te)
    check(max_diff_umap < 1e-3, f"UMAP M1 utama terreproduksi: fit Train + transform Val/Test (selisih maks {max_diff_umap:.2e})")

    # ------------------------------------------------------------------ 10
    print("10) Gambar, laporan naratif, dan notebook")
    expected_figures = [
        "01_umap_clusters.png",
        "02_umap_churn.png",
        "03_umap_m1_splits.png",
        "04_val_vs_test_metrics.png",
        "05_test_roc_curves.png",
        "06_test_seed_stability.png",
        "07_cluster_profiles_test.png",
        "08_profile_heatmap_m1_test.png",
        "09_borderline_analysis.png",
        "10_hdbscan_exploration.png",
    ]
    for fig_name in expected_figures:
        p = figures_dir / fig_name
        if not p.exists():
            raise AssertionError(f"gambar hilang: {fig_name}")
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            w, h = im.size
        if w < 500 or h < 300:
            raise AssertionError(f"gambar terlalu kecil: {fig_name} {w}x{h}")
        print(f"  [OK] gambar valid: {fig_name} ({w}x{h})")

    report_path = reports_dir / "phase4_report.md"
    check(report_path.exists(), "laporan naratif Fase 4 tersedia")
    report_text = report_path.read_text(encoding="utf-8")
    for fig_name in expected_figures:
        check(f"figures/{fig_name}" in report_text, f"laporan merujuk {fig_name}")
    for token in ("Acceptance", "Failure Modes", "UMAP", "HDBSCAN", "borderline", "Profil", "Test holdout"):
        check(token.lower() in report_text.lower(), f"laporan memuat bagian {token}")
    for cid in ordered_ids:
        check(cid in report_text, f"laporan menyebut konfigurasi {cid}")
    check("0,5935" in report_text and "0,5778" in report_text, "laporan menyebut F1 Test M1 dan B1 secara eksplisit")
    check("tidak lulus ketat" in report_text.lower() or "tidak bereplikasi" in report_text.lower(), "laporan menyatakan acceptance ketat tidak bereplikasi")
    check("B1" in report_text and "tidak ada fitting" in report_text.lower(), "laporan menyatakan tidak ada fitting pada Test")

    nb_path = ROOT / "notebooks" / "04_evaluation_phase4.ipynb"
    check(nb_path.exists(), "notebook Fase 4 tersedia")
    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    check(len(code_cells) >= 11, f"notebook memiliki >= 11 sel kode ({len(code_cells)})")
    nb_source = "\n".join(c.source for c in nb.cells)
    check("@@" not in nb_source, "tidak ada placeholder narasi yang tertinggal di notebook")
    n_images = 0
    for c in code_cells:
        if c.outputs == []:
            raise AssertionError("ada sel kode notebook tanpa output")
        for o in c.outputs:
            if o.output_type == "error":
                raise AssertionError(f"sel notebook error: {o.ename}: {o.evalue}")
            if o.output_type == "display_data" and "image/png" in o.get("data", {}):
                n_images += 1
    check(n_images >= 10, f"notebook menampilkan >= 10 gambar ({n_images})")
    executable_lines = [line.split("#", 1)[0] for c in code_cells for line in c.source.splitlines()]
    check(not any(("fit_kmeans(Zte" in line or "fit_kmeans(Z_test" in line or ".fit(X_test" in line or ".fit(Zte" in line) for line in executable_lines), "tidak ada fitting pada Test di kode notebook")
    nb_out = "\n".join(
        o.get("text", "")
        for c in code_cells
        for o in c.get("outputs", [])
        if o.output_type == "stream"
    )
    for marker in (
        "holdout dibuka di Fase 4",
        "Fase 3 memakai Test? False | Fase 4 unlock Test? True",
        "Tidak ada fitting pada Test",
        "Label Test & metrik seed referensi cocok",
        "Acceptance Test (longgar) : ['M1_p04_t02', 'M1_p04_t01']",
        "Acceptance Test (ketat)   : []",
        "Semua koordinat UMAP valid",
    ):
        check(marker in nb_out, f"output notebook memuat: {marker[:60]}")
    for token in ("Test holdout", "ROC-AUC", "F1", "UMAP", "HDBSCAN"):
        check(token.lower() in nb_source.lower(), f"notebook memuat penjelasan {token}")

    print("\nSEMUA VALIDASI FASE 4 LULUS.")


if __name__ == "__main__":
    main()
