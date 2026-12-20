"""Evaluasi Fase 4: Test holdout final, UMAP, profil segmen, borderline, HDBSCAN.

Prinsip anti-leakage fase ini:
- Test dibuka SEKALI sebagai holdout final setelah seluruh model & hyperparameter
  dibekukan pada Fase 1-3 (tidak ada tuning berdasarkan Test).
- Tidak ada fitting pada Test: PCA, encoder B3/M1, K-Means, linear probe, UMAP
  (fit pada Train lalu transform Val/Test), dan HDBSCAN semuanya di-fit pada Train.
- Geometri & stabilitas dilaporkan pada Train (protokol Fase 2-3) dan dicek ulang
  pada Test; linear probe di-fit pada Train dan dievaluasi pada Val & Test.
"""

from __future__ import annotations

import json
import platform
import warnings
from itertools import combinations
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
import umap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.cluster import HDBSCAN  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    adjusted_rand_score,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_samples,
    silhouette_score,
)

from src.autoencoder import TabularAutoencoder, encode_latent  # noqa: E402
from src.config import project_path  # noqa: E402
from src.contrastive import ContrastiveEncoder, encode_representation  # noqa: E402
from src.evaluation import (  # noqa: E402
    clustering_metrics,
    effective_rank,
    fit_kmeans,
    pairwise_ari,
)
from src.preprocessing import load_processed_splits  # noqa: E402

BASELINES = ["B1", "B2", "B3"]
METHOD_COLORS = {
    "B1": "#4C78A8",
    "B2": "#54A24B",
    "B3": "#F58518",
    "M1_p04_t02": "#7A5195",
}
METHOD_LABELS = {
    "B1": "B1 Raw+KMeans",
    "B2": "B2 PCA+KMeans",
    "B3": "B3 AE+KMeans",
    "M1_p04_t02": "M1 Contrastive+KMeans",
}


# ---------------------------------------------------------------------------
# Helper umum
# ---------------------------------------------------------------------------
def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _std(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def _save_fig(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path)
    plt.close(fig)


def _probe_with_proba(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_eval: np.ndarray,
    y_eval: np.ndarray,
    seed: int,
    probe_cfg: dict[str, Any],
) -> tuple[dict[str, float], np.ndarray]:
    """Linear probe identik Fase 2-3, sekaligus mengembalikan probabilitas positif."""
    clf = LogisticRegression(
        C=float(probe_cfg["C"]),
        class_weight=probe_cfg["class_weight"],
        max_iter=int(probe_cfg["max_iter"]),
        solver=str(probe_cfg["solver"]),
        random_state=int(seed),
    )
    clf.fit(np.asarray(Z_train, dtype=np.float64), np.asarray(y_train).astype(int))
    proba = clf.predict_proba(np.asarray(Z_eval, dtype=np.float64))[:, 1]
    pred = (proba >= float(probe_cfg["threshold"])).astype(int)
    y_eval = np.asarray(y_eval).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_eval, proba)),
        "f1": float(f1_score(y_eval, pred, zero_division=0)),
        "precision": float(precision_score(y_eval, pred, zero_division=0)),
        "recall": float(recall_score(y_eval, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_eval, pred)),
    }
    return metrics, proba.astype(np.float64)


def _build_profile_rows_test(
    split_train: pd.DataFrame,
    split_val: pd.DataFrame,
    split_test: pd.DataFrame,
    target: str,
    labels_train: np.ndarray,
    labels_val: np.ndarray,
    labels_test: np.ndarray,
    k: int,
    base: dict[str, Any],
) -> list[dict[str, Any]]:
    """Profil segmen seed referensi: median/IQR fitur pada Test, churn Train/Val/Test.

    Urutan risiko (`risk_order`) ditentukan dari churn Train (tidak memakai Test),
    lalu churn Validation dan Test ditampilkan sebagai konfirmasi.
    """
    tmp_train = split_train.copy()
    tmp_val = split_val.copy()
    tmp_test = split_test.copy()
    tmp_train["_cluster"] = labels_train
    tmp_val["_cluster"] = labels_val
    tmp_test["_cluster"] = labels_test

    rows: list[dict[str, Any]] = []
    churn_train = {c: float(tmp_train.loc[tmp_train["_cluster"] == c, target].mean()) for c in range(k)}
    order = sorted(range(k), key=lambda c: churn_train[c])
    for rank, cluster_id in enumerate(order, start=1):
        t = tmp_train[tmp_train["_cluster"] == cluster_id]
        v = tmp_val[tmp_val["_cluster"] == cluster_id]
        e = tmp_test[tmp_test["_cluster"] == cluster_id]
        row: dict[str, Any] = {
            **base,
            "risk_order": rank,
            "kmeans_cluster": int(cluster_id),
            "n_train": int(len(t)),
            "n_val": int(len(v)),
            "n_test": int(len(e)),
            "share_train_pct": float(len(t) / len(tmp_train) * 100.0),
            "share_val_pct": float(len(v) / len(tmp_val) * 100.0),
            "share_test_pct": float(len(e) / len(tmp_test) * 100.0),
            "churn_rate_train_pct": float(t[target].mean() * 100.0),
            "churn_rate_val_pct": float(v[target].mean() * 100.0),
            "churn_rate_test_pct": float(e[target].mean() * 100.0),
            "mean_NumOfProducts": float(e["NumOfProducts"].mean()),
            "median_NumOfProducts": float(e["NumOfProducts"].median()),
            "share_NumOfProducts_3plus_pct": float((e["NumOfProducts"] >= 3).mean() * 100.0),
            "share_Germany_pct": float((e["Geography"] == "Germany").mean() * 100.0),
            "share_Female_pct": float((e["Gender"] == "Female").mean() * 100.0),
            "share_Inactive_pct": float((e["IsActiveMember"] == 0).mean() * 100.0),
            "share_HasCrCard_pct": float((e["HasCrCard"] == 1).mean() * 100.0),
            "share_BalanceZero_pct": float((e["Balance"] == 0).mean() * 100.0),
        }
        for col in ["Age", "Balance", "CreditScore", "Tenure", "EstimatedSalary"]:
            row[f"median_{col}"] = float(e[col].median())
            row[f"q1_{col}"] = float(e[col].quantile(0.25))
            row[f"q3_{col}"] = float(e[col].quantile(0.75))
            row[f"iqr_{col}"] = float(e[col].quantile(0.75) - e[col].quantile(0.25))
        rows.append(row)
    return rows


def _roc_summary(y_true: np.ndarray, probas: list[np.ndarray], grid: np.ndarray) -> dict[str, Any]:
    """Kurva ROC rata-rata antar-seed dengan interpolasi pada grid FPR bersama."""
    tprs: list[np.ndarray] = []
    aucs: list[float] = []
    for proba in probas:
        fpr, tpr, _ = roc_curve(y_true, proba)
        tpr_interp = np.interp(grid, fpr, tpr)
        tpr_interp[0] = 0.0
        tprs.append(tpr_interp)
        aucs.append(float(roc_auc_score(y_true, proba)))
    tpr_arr = np.vstack(tprs)
    return {
        "fpr": grid,
        "tpr_mean": tpr_arr.mean(axis=0),
        "tpr_std": tpr_arr.std(axis=0, ddof=1) if len(tprs) > 1 else np.zeros_like(grid),
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
    }


# ---------------------------------------------------------------------------
# Visualisasi
# ---------------------------------------------------------------------------
def _plot_umap_clusters(
    coords: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    summary: pd.DataFrame,
    primary_ids: list[str],
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 10.2))
    cmap = plt.get_cmap("tab10")
    for ax, mid in zip(axes.ravel(), primary_ids):
        xy = coords[mid]
        lab = labels[mid]
        for c in range(int(lab.max()) + 1):
            m = lab == c
            ax.scatter(xy[m, 0], xy[m, 1], s=5, alpha=0.62, color=cmap(c % 10), label=f"K{c}", rasterized=True)
        sil = float(summary.set_index("method_id").loc[mid, "silhouette_train_mean"])
        ax.set_title(f"{METHOD_LABELS[mid]} (Train, seed 42)\nSilhouette = {sil:.3f}")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.legend(markerscale=3.2, fontsize=8, loc="best", framealpha=0.85, ncol=5, handletextpad=0.2)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("UMAP 2D ruang representasi (fit pada Train) diwarnai klaster K-Means (k=5)", fontsize=13.5, y=1.01)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_umap_churn(
    coords: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    y_train: np.ndarray,
    primary_ids: list[str],
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 10.2))
    for ax, mid in zip(axes.ravel(), primary_ids):
        xy = coords[mid]
        lab = labels[mid]
        for val, color, name in [(0, "#9AA5B1", "Tidak churn"), (1, "#D64550", "Churn")]:
            m = y_train == val
            ax.scatter(
                xy[m, 0], xy[m, 1], s=5, alpha=0.52 if val == 0 else 0.80, color=color,
                label=f"{name} ({int(m.sum())})", rasterized=True,
            )
        for c in range(int(lab.max()) + 1):
            cx, cy = xy[lab == c, 0].mean(), xy[lab == c, 1].mean()
            ax.scatter([cx], [cy], marker="X", s=90, color="#111111", edgecolor="white", linewidth=0.9, zorder=6)
            ax.annotate(f"K{c}", (cx, cy), xytext=(4, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
        ax.set_title(f"{METHOD_LABELS[mid]} - churn Train = {y_train.mean()*100:.1f}%")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.legend(markerscale=3.2, fontsize=8.2, loc="best", framealpha=0.85)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("UMAP 2D diwarnai label churn (Train); X hitam = pusat klaster K-Means", fontsize=13.5, y=1.01)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_umap_m1_splits(
    trains: dict[str, np.ndarray],
    y_val: np.ndarray,
    y_test: np.ndarray,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.4))
    ax = axes[0]
    tr, va, te = trains["train"], trains["val"], trains["test"]
    ax.scatter(tr[:, 0], tr[:, 1], s=4, alpha=0.20, color="#8C8C8C", label=f"Train ({len(tr)})", rasterized=True)
    ax.scatter(va[:, 0], va[:, 1], s=6, alpha=0.55, color="#4C78A8", label=f"Val ({len(va)})", rasterized=True)
    ax.scatter(te[:, 0], te[:, 1], s=6, alpha=0.55, color="#E45756", label=f"Test ({len(te)})", rasterized=True)
    ax.set_title("M1 utama: overlay split pada UMAP\n(fit UMAP pada Train, transform Val/Test)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(markerscale=2.5, fontsize=8.2, loc="best")
    ax.set_xticks([])
    ax.set_yticks([])

    for ax2, y_part, name, title in [
        (axes[1], y_val, "Validation", "M1 utama: churn Validation"),
        (axes[2], y_test, "Test", "M1 utama: churn Test (holdout)"),
    ]:
        part = trains["val"] if name == "Validation" else trains["test"]
        for val, color, lab_name in [(0, "#9AA5B1", "Tidak churn"), (1, "#D64550", "Churn")]:
            m = y_part == val
            ax2.scatter(
                part[m, 0], part[m, 1], s=7, alpha=0.55 if val == 0 else 0.85, color=color,
                label=f"{lab_name} ({int(m.sum())})", rasterized=True,
            )
        ax2.set_title(f"{title}\nchurn = {y_part.mean()*100:.1f}%")
        ax2.set_xlabel("UMAP-1")
        ax2.set_ylabel("UMAP-2")
        ax2.legend(markerscale=2.5, fontsize=8.2, loc="best")
        ax2.set_xticks([])
        ax2.set_yticks([])
    fig.suptitle("UMAP M1 utama (p=0.4, tau=0.2, seed 42): konsistensi split dan pemisahan risiko", fontsize=13.5, y=1.02)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_val_vs_test(
    summary: pd.DataFrame,
    primary_ids: list[str],
    path: Path,
) -> None:
    sub = summary.set_index("method_id").loc[primary_ids].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    x = np.arange(len(primary_ids))
    for ax, metric, title in [
        (axes[0], "roc_auc", "ROC-AUC linear probe (naik lebih baik)"),
        (axes[1], "f1", "F1 linear probe (naik lebih baik)"),
    ]:
        val_m = sub[f"{metric}_val_mean"].to_numpy(dtype=float)
        val_s = sub[f"{metric}_val_std"].to_numpy(dtype=float)
        test_m = sub[f"{metric}_test_mean"].to_numpy(dtype=float)
        test_s = sub[f"{metric}_test_std"].to_numpy(dtype=float)
        colors = [METHOD_COLORS[m] for m in primary_ids]
        for xi, vm, vs, tm, ts, col in zip(x, val_m, val_s, test_m, test_s, colors):
            ax.errorbar([xi - 0.10], [vm], yerr=[vs], fmt="o", ms=8, mfc="white", mec="#444444", ecolor="#777777", capsize=4, lw=1.3)
            ax.errorbar([xi + 0.10], [tm], yerr=[ts], fmt="o", ms=9, color=col, capsize=4, lw=2.0, mec="#222222", mew=0.6)
            ax.annotate(f"{tm:.4f}", (xi + 0.10, tm), xytext=(8, 4), textcoords="offset points", fontsize=8.2, color="#222222")
            ax.annotate(f"{vm:.4f}", (xi - 0.10, vm), xytext=(-36, -12), textcoords="offset points", fontsize=7.6, color="#666666")
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in primary_ids], fontsize=8.6)
        ax.set_title(title)
        lo = float(np.minimum(val_m - val_s, test_m - test_s).min())
        hi = float(np.maximum(val_m + val_s, test_m + test_s).max())
        pad = max(0.008, (hi - lo) * 0.28)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(metric.upper().replace("ROC_AUC", "ROC-AUC"))
        ax.scatter([], [], marker="o", facecolor="white", edgecolor="#444444", label="Validation (mean ± std)")
        ax.scatter([], [], marker="o", color="#555555", label="Test (mean ± std)")
        ax.legend(fontsize=8, loc="upper left", framealpha=0.9)
    fig.suptitle("Stabilitas utilitas downstream: Validation (Fase 3) vs Test holdout (Fase 4)", fontsize=13.2, y=1.02)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_test_roc(roc_data: dict[str, dict[str, Any]], primary_ids: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    for mid in primary_ids:
        rd = roc_data[mid]
        col = METHOD_COLORS[mid]
        label = f"{METHOD_LABELS[mid]} (AUC {rd['auc_mean']:.4f} ± {rd['auc_std']:.4f})"
        ax.plot(rd["fpr"], rd["tpr_mean"], lw=2.2, color=col, label=label)
        ax.fill_between(rd["fpr"], rd["tpr_mean"] - rd["tpr_std"], rd["tpr_mean"] + rd["tpr_std"], color=col, alpha=0.12, lw=0)
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#888888")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Kurva ROC linear probe pada Test holdout (rata-rata ± std 5 seed)")
    ax.legend(fontsize=8.4, loc="lower right")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_seed_stability(
    per_seed: pd.DataFrame,
    ari_df: pd.DataFrame,
    primary_ids: list[str],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.4, 4.9))
    rng = np.random.default_rng(7)
    for ax, metric, title in [
        (axes[0], "probe_roc_auc_test", "ROC-AUC Test per seed"),
        (axes[1], "probe_f1_test", "F1 Test per seed"),
    ]:
        for i, mid in enumerate(primary_ids):
            sub = per_seed[per_seed["method_id"] == mid]
            vals = sub[metric].to_numpy(dtype=float)
            col = METHOD_COLORS[mid]
            jitter = rng.uniform(-0.10, 0.10, size=len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=44, color=col, alpha=0.88, zorder=4)
            ax.errorbar(i, vals.mean(), yerr=vals.std(ddof=1) if len(vals) > 1 else 0.0, fmt="D", ms=7, color="#111111", capsize=4, zorder=5)
        ax.set_xticks(np.arange(len(primary_ids)))
        ax.set_xticklabels([METHOD_LABELS[m].replace("+", "\n+") for m in primary_ids], fontsize=8.2)
        ax.set_title(title)
        allv = per_seed[per_seed["method_id"].isin(primary_ids)][metric].to_numpy(dtype=float)
        pad = max(0.004, (allv.max() - allv.min()) * 0.25)
        ax.set_ylim(allv.min() - pad, allv.max() + pad)

    ax = axes[2]
    x = np.arange(len(primary_ids))
    width = 0.36
    sub_ari = ari_df.set_index("method_id").loc[primary_ids].reset_index()
    for off, col, name, color in [(-width / 2, "ari_train_mean", "ARI Train", "#4C78A8"), (width / 2, "ari_test_mean", "ARI Test", "#F58518")]:
        vals = sub_ari[col].to_numpy(dtype=float)
        errs = sub_ari[col.replace("_mean", "_std")].to_numpy(dtype=float)
        bars = ax.bar(x + off, vals, width=width, yerr=errs, capsize=3, color=color, alpha=0.9, label=name)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], padding=3, fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m].replace("+", "\n+") for m in primary_ids], fontsize=8.2)
    ax.set_title("Stabilitas antar-seed: ARI Train vs Test")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("ARI pairwise (mean ± std)")
    ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Konsistensi antar-seed di Test holdout dan stabilitas klaster", fontsize=13.2, y=1.02)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_cluster_profiles(
    profiles: pd.DataFrame,
    primary_ids: list[str],
    overall_test_churn: float,
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    shades = [
        ("#B8C4D6", "Train", "churn_rate_train_pct"),
        ("#6C8EBF", "Validation", "churn_rate_val_pct"),
        ("#1F4E79", "Test", "churn_rate_test_pct"),
    ]
    for ax, mid in zip(axes.ravel(), primary_ids):
        sub = profiles[profiles["method_id"] == mid].sort_values("risk_order")
        x = sub["risk_order"].to_numpy()
        width = 0.26
        for j, (col, name, colname) in enumerate(shades):
            vals = sub[colname].to_numpy(dtype=float)
            bars = ax.bar(x + (j - 1) * width, vals, width=width, color=col, label=name, alpha=0.95)
            if name == "Test":
                ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=2, fontsize=7.6)
        ax.axhline(overall_test_churn, ls="--", lw=1.1, color="#B00020", label=f"Churn Test keseluruhan ({overall_test_churn:.1f}%)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"R{int(v)}" for v in x])
        ax.set_xlabel("Peringkat risiko (diurutkan dari churn Train)")
        ax.set_ylabel("Churn rate (%)")
        test_vals = sub["churn_rate_test_pct"].to_numpy(dtype=float)
        ax.set_title(f"{METHOD_LABELS[mid]}\nGap churn Test = {test_vals.max() - test_vals.min():.1f} pp")
        ax.legend(fontsize=7.6, loc="upper left", framealpha=0.9)
        ax.set_ylim(0, max(float(sub[["churn_rate_train_pct", "churn_rate_val_pct", "churn_rate_test_pct"]].to_numpy().max()) * 1.25, 55))
    fig.suptitle("Profil risiko segmen seed 42: churn Train / Validation / Test per peringkat risiko", fontsize=13.5, y=1.01)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_profile_heatmap(profiles: pd.DataFrame, main_id: str, path: Path) -> None:
    sub = profiles[profiles["method_id"] == main_id].sort_values("risk_order").reset_index(drop=True)
    specs = [
        ("median_Age", "Age (median)", "{:.0f}"),
        ("median_Balance", "Balance (median)", "{:.0f}"),
        ("median_CreditScore", "CreditScore (median)", "{:.0f}"),
        ("median_Tenure", "Tenure (median)", "{:.0f}"),
        ("median_EstimatedSalary", "Salary (median)", "{:.0f}"),
        ("mean_NumOfProducts", "NumProduk (mean)", "{:.2f}"),
        ("share_Germany_pct", "Germany (%)", "{:.1f}"),
        ("share_Female_pct", "Female (%)", "{:.1f}"),
        ("share_Inactive_pct", "Inactive (%)", "{:.1f}"),
        ("share_BalanceZero_pct", "Balance=0 (%)", "{:.1f}"),
        ("share_NumOfProducts_3plus_pct", "Produk>=3 (%)", "{:.1f}"),
        ("churn_rate_train_pct", "Churn Train (%)", "{:.1f}"),
        ("churn_rate_val_pct", "Churn Val (%)", "{:.1f}"),
        ("churn_rate_test_pct", "Churn Test (%)", "{:.1f}"),
    ]
    raw = np.vstack([sub[c].to_numpy(dtype=float) for c, _, _ in specs]).T  # (5, n_cols)
    z = (raw - raw.mean(axis=0, keepdims=True)) / np.where(raw.std(axis=0, keepdims=True) > 0, raw.std(axis=0, keepdims=True), 1.0)
    fig, ax = plt.subplots(figsize=(16.2, 4.8))
    im = ax.imshow(z.T, aspect="auto", cmap="RdBu_r", vmin=-1.8, vmax=1.8)
    ax.set_yticks(np.arange(len(specs)))
    ax.set_yticklabels([name for _, name, _ in specs], fontsize=8.6)
    ax.set_xticks(np.arange(len(sub)))
    ax.set_xticklabels([f"R{int(r)}\n(klaster {int(k)})\nn={int(n)}" for r, k, n in zip(sub["risk_order"], sub["kmeans_cluster"], sub["n_test"])], fontsize=8.6)
    for i in range(len(sub)):
        for j, (colname, _, fmt) in enumerate(specs):
            val = raw[i, j]
            txt = fmt.format(val / 1000.0) + "k" if colname in ("median_Balance", "median_EstimatedSalary") else fmt.format(val)
            color = "white" if abs(z[i, j]) > 1.05 else "#111111"
            ax.text(i, j, txt, ha="center", va="center", fontsize=7.1, color=color)
    ax.set_title(f"Profil segmen M1 utama ({main_id}, seed 42) pada Test: fitur (z-score antar klaster) dan churn", fontsize=11.6)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cbar.set_label("z-score antar klaster")
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_borderline(
    borderline_summary: pd.DataFrame,
    borderline_overall: pd.DataFrame,
    primary_ids: list[str],
    overall_test_churn: float,
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    q_labels = ["Q1\n(terdekat batas)", "Q2", "Q3", "Q4", "Q5\n(terdalam/core)"]
    for ax, mid in zip(axes.ravel(), primary_ids):
        sub = borderline_summary[borderline_summary["method_id"] == mid].sort_values("margin_quintile")
        vals = sub["churn_rate_test_pct"].to_numpy(dtype=float)
        col = METHOD_COLORS[mid]
        bars = ax.bar(np.arange(5), vals, color=[col] * 5, alpha=0.55, edgecolor=col, linewidth=1.2)
        bars[0].set_alpha(0.95)
        bars[-1].set_alpha(0.95)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=3, fontsize=8.0)
        ax.axhline(overall_test_churn, ls="--", lw=1.1, color="#B00020", label=f"Churn Test keseluruhan ({overall_test_churn:.1f}%)")
        ov = borderline_overall.set_index("method_id").loc[mid]
        ax.set_xticks(np.arange(5))
        ax.set_xticklabels(q_labels, fontsize=8.0)
        ax.set_ylabel("Churn rate Test (%)")
        ax.set_ylim(0, max(vals.max() * 1.32, 30))
        ax.set_title(
            f"{METHOD_LABELS[mid]}\n"
            f"Q1 vs Q5: {ov['churn_borderline_q1_pct']:.1f}% vs {ov['churn_core_q5_pct']:.1f}% | "
            f"silhouette<0: {ov['negative_silhouette_share_pct']:.1f}%"
        )
        ax.legend(fontsize=7.8, loc="upper right", framealpha=0.9)
    fig.suptitle("Nasabah di perbatasan klaster (Test, seed 42): margin jarak ke centroid (Q1 = 20% paling dekat batas)", fontsize=12.8, y=1.01)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_hdbscan(
    sweep: pd.DataFrame,
    labels_seed42: np.ndarray,
    umap_train: np.ndarray,
    y_train: np.ndarray,
    selected_mcs: int,
    selected_ms: int,
    path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))
    colors = {5: "#7A5195", 10: "#E45756"}
    for ms in sorted(sweep["min_samples"].unique()):
        sub = sweep[sweep["min_samples"] == ms].sort_values("min_cluster_size")
        for ax, col, ylab, title in [
            (axes[0, 0], "n_clusters", "Jumlah klaster (non-noise)", "Jumlah klaster vs min_cluster_size"),
            (axes[0, 1], "noise_pct", "Noise (%)", "Proporsi noise vs min_cluster_size"),
            (axes[1, 0], "silhouette_non_noise", "Silhouette (non-noise)", "Silhouette klaster non-noise"),
        ]:
            ax.plot(sub["min_cluster_size"], sub[col], marker="o", lw=2, ms=7, color=colors.get(int(ms), "#333333"), label=f"min_samples={int(ms)}")
            ax.set_xlabel("min_cluster_size")
            ax.set_ylabel(ylab)
            ax.set_title(title, fontsize=10.6)
            ax.legend(fontsize=8)
    axes[0, 0].axvline(selected_mcs, color="#555555", ls="--", lw=1)
    axes[0, 1].axvline(selected_mcs, color="#555555", ls="--", lw=1)
    axes[1, 0].axvline(selected_mcs, color="#555555", ls="--", lw=1)
    axes[0, 1].set_ylim(0, 105)

    ax = axes[1, 1]
    noise = labels_seed42 < 0
    ax.scatter(umap_train[noise, 0], umap_train[noise, 1], s=4, color="#C4C4C4", alpha=0.45, label=f"Noise ({noise.sum()})", rasterized=True)
    cmap = plt.get_cmap("tab10")
    for c in sorted(set(labels_seed42.tolist()) - {-1}):
        m = labels_seed42 == c
        ax.scatter(umap_train[m, 0], umap_train[m, 1], s=5, color=cmap(c % 10), alpha=0.8, label=f"Cluster {c} ({(m & (y_train == 1)).sum() / m.sum() * 100:.0f}% churn)", rasterized=True)
    ax.set_title(f"HDBSCAN seed 42 (mcs={selected_mcs}, ms={selected_ms})\npada embedding M1 utama, ditampilkan di UMAP (Train)", fontsize=10.6)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=6.9, markerscale=2.6, loc="best", framealpha=0.9)
    fig.suptitle("Eksplorasi M1 + HDBSCAN: data tabular ini tidak memiliki klaster berdensitas tinggi (noise sangat besar)", fontsize=12.6, y=1.01)
    fig.tight_layout()
    _save_fig(fig, path)


# ---------------------------------------------------------------------------
# Eksperimen utama
# ---------------------------------------------------------------------------
def run_phase4_evaluation(cfg: dict[str, Any]) -> dict[str, Any]:
    """Jalankan evaluasi final Fase 4 dan tulis seluruh artefak."""
    started = pd.Timestamp.utcnow()
    _style()

    root = Path(__file__).resolve().parents[1]
    seed_ref = int(cfg["seed"])
    seeds = [int(s) for s in cfg["seeds"]]
    k_main = int(cfg["protocol"]["k_primary"])
    km_kwargs = {
        "n_init": int(cfg["protocol"]["n_init"]),
        "max_iter": int(cfg["protocol"]["max_iter"]),
        "tol": float(cfg["protocol"]["tol"]),
    }
    probe_cfg = {
        "C": float(cfg["linear_probe"]["C"]),
        "class_weight": cfg["linear_probe"]["class_weight"],
        "max_iter": int(cfg["linear_probe"]["max_iter"]),
        "solver": cfg["linear_probe"]["solver"],
        "threshold": float(cfg["linear_probe"]["threshold"]),
    }

    processed_dir = project_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = project_path(cfg, cfg["paths"]["reports_dir"])
    artifacts_dir = project_path(cfg, cfg["paths"]["artifacts_dir"])
    p2_reports = project_path(cfg, cfg["paths"]["phase2_reports_dir"])
    p2_artifacts = project_path(cfg, cfg["paths"]["phase2_artifacts_dir"])
    p3_reports = project_path(cfg, cfg["paths"]["phase3_reports_dir"])
    p3_artifacts = project_path(cfg, cfg["paths"]["phase3_artifacts_dir"])
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    emb_dir = artifacts_dir / "embeddings"
    clusters_test_dir = artifacts_dir / "clusters_test"
    proba_dir = artifacts_dir / "probe_proba"
    umap_dir = artifacts_dir / "umap"
    hdbscan_dir = artifacts_dir / "hdbscan"
    for d in (tables_dir, figures_dir, emb_dir, clusters_test_dir, proba_dir, umap_dir, hdbscan_dir):
        d.mkdir(parents=True, exist_ok=True)

    with (p2_artifacts / "experiment_metadata.json").open(encoding="utf-8") as fh:
        meta2 = json.load(fh)
    with (p2_artifacts / "pca_metadata.json").open(encoding="utf-8") as fh:
        pca_meta = json.load(fh)
    with (p3_artifacts / "experiment_metadata.json").open(encoding="utf-8") as fh:
        meta3 = json.load(fh)

    main_id = str(cfg["main_config"])
    if main_id != str(meta3["main_config_id"]):
        raise ValueError("main_config Fase 4 harus sama dengan konfigurasi utama Fase 3.")
    ordered_config_ids = list(meta3["ordered_config_ids"])
    config_by_id = {c["id"]: c for c in meta3["configs"]}
    if main_id not in config_by_id:
        raise ValueError("main_config tidak ada di metadata Fase 3.")
    primary_ids = list(cfg["primary_methods"])
    if primary_ids != ["B1", "B2", "B3", main_id]:
        raise ValueError("primary_methods harus [B1, B2, B3, main_config].")

    proc = load_processed_splits(processed_dir)
    X_train = np.asarray(proc["X_train"], dtype=np.float64)
    X_val = np.asarray(proc["X_val"], dtype=np.float64)
    X_test = np.asarray(proc["X_test"], dtype=np.float64)
    y_train = np.asarray(proc["y_train"], dtype=np.int64)
    y_val = np.asarray(proc["y_val"], dtype=np.int64)
    y_test = np.asarray(proc["y_test"], dtype=np.int64)
    feature_names = list(proc["feature_names"])
    if X_train.shape[1] != 18 or X_val.shape != (1500, 18) or X_test.shape != (1500, 18):
        raise ValueError("Bentuk data tidak sesuai protokol Fase 1.")
    if not (np.isfinite(X_train).all() and np.isfinite(X_val).all() and np.isfinite(X_test).all()):
        raise ValueError("Data mengandung NaN/Inf.")
    print(f"Data: Train {X_train.shape}, Val {X_val.shape}, Test {X_test.shape} | churn Test {y_test.mean()*100:.2f}%")

    # ------------------------------------------------------------------ Embedding Test (forward pass model tersimpan)
    print("Menyiapkan embedding Test dari model Fase 2-3 (tanpa fitting pada Test) ...")
    # B1: fitur ter-scale apa adanya
    B1_train = np.load(p2_artifacts / "embeddings" / "B1_train.npy").astype(np.float64)
    B1_val = np.load(p2_artifacts / "embeddings" / "B1_val.npy").astype(np.float64)
    if not (np.allclose(B1_train, X_train, atol=1e-6) and np.allclose(B1_val, X_val, atol=1e-6)):
        raise ValueError("Embedding B1 tersimpan tidak sama dengan X_train/X_val.")
    B1_test = X_test.astype(np.float64)
    np.save(emb_dir / "B1_test.npy", B1_test.astype(np.float32))

    # B2: PCA yang di-fit pada Train (Fase 2)
    pca = joblib.load(p2_artifacts / "pca.joblib")
    n_comp = int(meta2["methods"]["B2"]["pca_n_components"])
    B2_train = np.load(p2_artifacts / "embeddings" / "B2_train.npy").astype(np.float64)
    B2_val = np.load(p2_artifacts / "embeddings" / "B2_val.npy").astype(np.float64)
    B2_tr_live = pca.transform(X_train)[:, :n_comp].astype(np.float64)
    B2_va_live = pca.transform(X_val)[:, :n_comp].astype(np.float64)
    B2_test = pca.transform(X_test)[:, :n_comp].astype(np.float64)
    if not (np.allclose(B2_train, B2_tr_live, atol=1e-5) and np.allclose(B2_val, B2_va_live, atol=1e-5)):
        raise ValueError("Embedding B2 tersimpan tidak cocok dengan transformasi PCA.")
    np.save(emb_dir / "B2_test.npy", B2_test.astype(np.float32))

    # B3: encoder Autoencoder per seed
    b3_meta = meta2["methods"]["B3"]
    b3_tr: dict[int, np.ndarray] = {}
    b3_va: dict[int, np.ndarray] = {}
    b3_te: dict[int, np.ndarray] = {}
    for seed in seeds:
        ae = TabularAutoencoder(
            input_dim=18,
            hidden_dims=b3_meta["hidden_dims"],
            latent_dim=int(b3_meta["representation_dim"]),
        )
        state = torch.load(p2_artifacts / "models" / f"B3_autoencoder_seed{seed}.pt", map_location="cpu", weights_only=True)
        ae.load_state_dict(state)
        ae.eval()
        b3_tr[seed] = np.load(p2_artifacts / "embeddings" / f"B3_seed{seed}_train.npy").astype(np.float64)
        b3_va[seed] = np.load(p2_artifacts / "embeddings" / f"B3_seed{seed}_val.npy").astype(np.float64)
        b3_te[seed] = encode_latent(ae, X_test.astype(np.float32)).astype(np.float64)
        np.save(emb_dir / f"B3_seed{seed}_test.npy", b3_te[seed].astype(np.float32))

    # M1: encoder contrastive untuk semua konfigurasi x seed
    encoder_cfg = meta3["encoder"]
    m1_tr: dict[str, dict[int, np.ndarray]] = {cid: {} for cid in ordered_config_ids}
    m1_va: dict[str, dict[int, np.ndarray]] = {cid: {} for cid in ordered_config_ids}
    m1_te: dict[str, dict[int, np.ndarray]] = {cid: {} for cid in ordered_config_ids}
    for cid in ordered_config_ids:
        for seed in seeds:
            model = ContrastiveEncoder(
                input_dim=len(feature_names),
                hidden_dims=encoder_cfg["hidden_dims"],
                projection_hidden_dims=encoder_cfg["projection_hidden_dims"],
                projection_dim=int(encoder_cfg["projection_dim"]),
                norm=encoder_cfg["norm"],
                activation=encoder_cfg["activation"],
                dropout=float(encoder_cfg["dropout"]),
            )
            state = torch.load(p3_artifacts / "models" / f"M1_{cid}_seed{seed}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            m1_tr[cid][seed] = np.load(p3_artifacts / "embeddings" / f"M1_{cid}_seed{seed}_train.npy").astype(np.float64)
            m1_va[cid][seed] = np.load(p3_artifacts / "embeddings" / f"M1_{cid}_seed{seed}_val.npy").astype(np.float64)
            m1_te[cid][seed] = encode_representation(model, X_test.astype(np.float32)).astype(np.float64)
            np.save(emb_dir / f"M1_{cid}_seed{seed}_test.npy", m1_te[cid][seed].astype(np.float32))
    print(f"Selesai: {len(seeds)} encoder B3 + {len(ordered_config_ids) * len(seeds)} encoder M1 di-forward ke Test.")

    # ------------------------------------------------------------------ Evaluasi semua run
    print("Evaluasi K-Means + linear probe (Train fit -> Val & Test) untuk 40 run ...")
    per_seed_rows: list[dict[str, Any]] = []
    labels_store: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    proba_test_store: dict[tuple[str, int], np.ndarray] = {}
    centroids_store: dict[tuple[str, int], np.ndarray] = {}
    kmeans_models: dict[tuple[str, int], Any] = {}

    def add_run(
        method_id: str,
        family: str,
        label: str,
        role: str,
        p: float | None,
        tau: float | None,
        seed: int,
        Ztr: np.ndarray,
        Zva: np.ndarray,
        Zte: np.ndarray,
        artifact_prefix: str,
        is_primary: bool,
    ) -> None:
        km = fit_kmeans(Ztr, k=k_main, seed=seed, **km_kwargs)
        ltr = km.labels_.astype(np.int64)
        lva = km.predict(Zva).astype(np.int64)
        lte = km.predict(Zte).astype(np.int64)
        labels_store.setdefault(method_id, {})[seed] = {"train": ltr, "val": lva, "test": lte}
        kmeans_models[(method_id, seed)] = km
        centroids_store[(method_id, seed)] = np.asarray(km.cluster_centers_, dtype=np.float64)

        np.save(clusters_test_dir / f"{artifact_prefix}_seed{seed}_test.npy", lte.astype(np.int16))
        met_tr = clustering_metrics(Ztr, ltr, inertia=km.inertia_)
        met_te = clustering_metrics(Zte, lte)

        probe_val, _ = _probe_with_proba(Ztr, y_train, Zva, y_val, seed, probe_cfg)
        probe_te, proba_te = _probe_with_proba(Ztr, y_train, Zte, y_test, seed, probe_cfg)
        proba_test_store[(method_id, seed)] = proba_te
        if is_primary:
            np.save(proba_dir / f"{method_id}_seed{seed}_test_proba.npy", proba_te.astype(np.float32))

        churn_test_clusters = [float(y_test[lte == j].mean() * 100.0) for j in range(k_main)]
        per_seed_rows.append(
            {
                "method_id": method_id,
                "family": family,
                "label": label,
                "role": role,
                "is_primary": bool(is_primary),
                "p": np.nan if p is None else float(p),
                "tau": np.nan if tau is None else float(tau),
                "seed": int(seed),
                "k": k_main,
                "representation_dim": int(Ztr.shape[1]),
                "effective_rank_train": float(effective_rank(Ztr)),
                "silhouette_train": met_tr["silhouette"],
                "davies_bouldin_train": met_tr["davies_bouldin"],
                "inertia_train": float(met_tr["inertia"]),
                "silhouette_test": met_te["silhouette"],
                "davies_bouldin_test": met_te["davies_bouldin"],
                "min_cluster_size_test": met_te["min_cluster_size"],
                "max_cluster_size_test": met_te["max_cluster_size"],
                "probe_roc_auc_val": probe_val["roc_auc"],
                "probe_f1_val": probe_val["f1"],
                "probe_precision_val": probe_val["precision"],
                "probe_recall_val": probe_val["recall"],
                "probe_accuracy_val": probe_val["accuracy"],
                "probe_roc_auc_test": probe_te["roc_auc"],
                "probe_f1_test": probe_te["f1"],
                "probe_precision_test": probe_te["precision"],
                "probe_recall_test": probe_te["recall"],
                "probe_accuracy_test": probe_te["accuracy"],
                "test_churn_rate_min_pct": float(min(churn_test_clusters)),
                "test_churn_rate_max_pct": float(max(churn_test_clusters)),
                "test_churn_rate_gap_pct": float(max(churn_test_clusters) - min(churn_test_clusters)),
            }
        )
        print(
            f"  [{method_id}] seed {seed}: AUC Val {probe_val['roc_auc']:.4f} -> Test {probe_te['roc_auc']:.4f} | "
            f"F1 Val {probe_val['f1']:.4f} -> Test {probe_te['f1']:.4f} | Sil Test {met_te['silhouette']:.4f}"
        )

    # B1, B2 (representasi deterministik; seed hanya memvariasikan K-Means & probe)
    for seed in seeds:
        add_run("B1", "Baseline", "B1 Raw scaled + K-Means", "baseline", None, None, seed, B1_train, B1_val, B1_test, "B1", True)
    for seed in seeds:
        add_run("B2", "Baseline", f"B2 PCA({n_comp}) + K-Means", "baseline", None, None, seed, B2_train, B2_val, B2_test, "B2", True)
    for seed in seeds:
        add_run("B3", "Baseline", "B3 Autoencoder + K-Means", "baseline", None, None, seed, b3_tr[seed], b3_va[seed], b3_te[seed], "B3", True)
    for cid in ordered_config_ids:
        c = config_by_id[cid]
        for seed in seeds:
            add_run(
                cid, "Contrastive", str(c["label"]), str(c["role"]), float(c["p"]), float(c["tau"]), seed,
                m1_tr[cid][seed], m1_va[cid][seed], m1_te[cid][seed], f"M1_{cid}", cid == main_id,
            )

    per_seed = pd.DataFrame(per_seed_rows)
    method_order = ["B1", "B2", "B3"] + ordered_config_ids
    per_seed["method_id"] = pd.Categorical(per_seed["method_id"], categories=method_order, ordered=True)
    per_seed = per_seed.sort_values(["method_id", "seed"]).reset_index(drop=True)
    per_seed["method_id"] = per_seed["method_id"].astype(str)
    per_seed.to_csv(tables_dir / "test_per_seed.csv", index=False)

    # ------------------------------------------------------------------ ARI Train & Test
    ari_rows: list[dict[str, Any]] = []
    ari_store: dict[str, dict[str, Any]] = {}
    for mid in method_order:
        ari_tr = pairwise_ari({s: labels_store[mid][s]["train"] for s in seeds})
        ari_te = pairwise_ari({s: labels_store[mid][s]["test"] for s in seeds})
        ari_store[mid] = {"train": ari_tr, "test": ari_te}
        ari_rows.append(
            {
                "method_id": mid,
                "ari_train_mean": ari_tr["mean"],
                "ari_train_std": ari_tr["std"],
                "ari_train_min": ari_tr["min"],
                "ari_train_max": ari_tr["max"],
                "ari_test_mean": ari_te["mean"],
                "ari_test_std": ari_te["std"],
                "ari_test_min": ari_te["min"],
                "ari_test_max": ari_te["max"],
            }
        )
    ari_df = pd.DataFrame(ari_rows)
    ari_df.to_csv(tables_dir / "ari_stability_train_test.csv", index=False)

    # ------------------------------------------------------------------ Ringkasan metode primer
    print("Menyusun ringkasan, acceptance Test, dan perbandingan Val vs Test ...")
    summary_rows: list[dict[str, Any]] = []
    for mid in primary_ids:
        sub = per_seed[per_seed["method_id"] == mid]
        ari_tr, ari_te = ari_store[mid]["train"], ari_store[mid]["test"]
        labels_ref = labels_store[mid][seed_ref]
        churn_val_ref = [float(y_val[labels_ref["val"] == j].mean() * 100.0) for j in range(k_main)]
        churn_test_ref = [float(y_test[labels_ref["test"] == j].mean() * 100.0) for j in range(k_main)]
        first = sub.iloc[0]
        summary_rows.append(
            {
                "family": str(first["family"]),
                "method_id": mid,
                "label": str(first["label"]),
                "role": str(first["role"]),
                "representation_dim": int(first["representation_dim"]),
                "k": k_main,
                "silhouette_train_mean": _mean(sub["silhouette_train"].tolist()),
                "silhouette_train_std": _std(sub["silhouette_train"].tolist()),
                "davies_bouldin_train_mean": _mean(sub["davies_bouldin_train"].tolist()),
                "davies_bouldin_train_std": _std(sub["davies_bouldin_train"].tolist()),
                "silhouette_test_mean": _mean(sub["silhouette_test"].tolist()),
                "silhouette_test_std": _std(sub["silhouette_test"].tolist()),
                "davies_bouldin_test_mean": _mean(sub["davies_bouldin_test"].tolist()),
                "davies_bouldin_test_std": _std(sub["davies_bouldin_test"].tolist()),
                "ari_train_mean": ari_tr["mean"],
                "ari_train_std": ari_tr["std"],
                "ari_train_min": ari_tr["min"],
                "ari_train_max": ari_tr["max"],
                "ari_test_mean": ari_te["mean"],
                "ari_test_std": ari_te["std"],
                "ari_test_min": ari_te["min"],
                "ari_test_max": ari_te["max"],
                "roc_auc_val_mean": _mean(sub["probe_roc_auc_val"].tolist()),
                "roc_auc_val_std": _std(sub["probe_roc_auc_val"].tolist()),
                "f1_val_mean": _mean(sub["probe_f1_val"].tolist()),
                "f1_val_std": _std(sub["probe_f1_val"].tolist()),
                "roc_auc_test_mean": _mean(sub["probe_roc_auc_test"].tolist()),
                "roc_auc_test_std": _std(sub["probe_roc_auc_test"].tolist()),
                "f1_test_mean": _mean(sub["probe_f1_test"].tolist()),
                "f1_test_std": _std(sub["probe_f1_test"].tolist()),
                "precision_test_mean": _mean(sub["probe_precision_test"].tolist()),
                "recall_test_mean": _mean(sub["probe_recall_test"].tolist()),
                "accuracy_test_mean": _mean(sub["probe_accuracy_test"].tolist()),
                "delta_roc_auc_test_minus_val": _mean(sub["probe_roc_auc_test"].tolist()) - _mean(sub["probe_roc_auc_val"].tolist()),
                "delta_f1_test_minus_val": _mean(sub["probe_f1_test"].tolist()) - _mean(sub["probe_f1_val"].tolist()),
                "val_churn_rate_gap_pct": float(max(churn_val_ref) - min(churn_val_ref)),
                "test_churn_rate_min_pct": float(min(churn_test_ref)),
                "test_churn_rate_max_pct": float(max(churn_test_ref)),
                "test_churn_rate_gap_pct": float(max(churn_test_ref) - min(churn_test_ref)),
                "test_churn_rate_gap_mean_pct": _mean(sub["test_churn_rate_gap_pct"].tolist()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(tables_dir / "test_summary.csv", index=False)

    delta_df = per_seed[per_seed["method_id"].isin(primary_ids)][
        ["method_id", "family", "seed", "probe_roc_auc_val", "probe_roc_auc_test", "probe_f1_val", "probe_f1_test"]
    ].copy()
    delta_df["delta_roc_auc"] = delta_df["probe_roc_auc_test"] - delta_df["probe_roc_auc_val"]
    delta_df["delta_f1"] = delta_df["probe_f1_test"] - delta_df["probe_f1_val"]
    delta_df.to_csv(tables_dir / "val_test_delta.csv", index=False)

    # ------------------------------------------------------------------ Konfirmasi ablasi di Test
    baseline_summary = pd.read_csv(p2_reports / "tables" / "baseline_summary.csv")
    baseline_summary["method_id"] = baseline_summary["method_id"].astype(str)
    base_val = baseline_summary.set_index("method_id")
    b1 = summary.set_index("method_id").loc["B1"]
    b2 = summary.set_index("method_id").loc["B2"]
    b1_test_auc, b1_test_f1 = float(b1["roc_auc_test_mean"]), float(b1["f1_test_mean"])
    b2_test_auc, b2_test_f1 = float(b2["roc_auc_test_mean"]), float(b2["f1_test_mean"])
    b1_val_auc, b1_val_f1, b1_val_ari = (
        float(base_val.loc["B1", "probe_roc_auc_mean"]),
        float(base_val.loc["B1", "probe_f1_mean"]),
        float(base_val.loc["B1", "ari_mean"]),
    )
    b2_val_auc, b2_val_f1, b2_val_ari = (
        float(base_val.loc["B2", "probe_roc_auc_mean"]),
        float(base_val.loc["B2", "probe_f1_mean"]),
        float(base_val.loc["B2", "ari_mean"]),
    )

    ablation_rows: list[dict[str, Any]] = []
    acceptance_rows: list[dict[str, Any]] = []
    for cid in ordered_config_ids:
        c = config_by_id[cid]
        sub = per_seed[per_seed["method_id"] == cid]
        val_auc = _mean(sub["probe_roc_auc_val"].tolist())
        val_f1 = _mean(sub["probe_f1_val"].tolist())
        test_auc = _mean(sub["probe_roc_auc_test"].tolist())
        test_f1 = _mean(sub["probe_f1_test"].tolist())
        test_ari = ari_store[cid]["test"]["mean"]
        val_ari = ari_store[cid]["train"]["mean"]

        # Flag Test (mean 5 seed vs baseline Test)
        t_auc_b1, t_auc_b2 = test_auc > b1_test_auc, test_auc > b2_test_auc
        t_f1_b1, t_f1_b2 = test_f1 > b1_test_f1, test_f1 > b2_test_f1
        t_any = (t_auc_b1 and t_auc_b2) or (t_f1_b1 and t_f1_b2)
        t_both = t_auc_b1 and t_auc_b2 and t_f1_b1 and t_f1_b2
        t_stab = test_ari > max(float(b1["ari_test_mean"]), float(b2["ari_test_mean"]))
        t_pass = t_any or t_stab

        # Flag Validation (sumber: ringkasan Fase 2 & 3)
        v_auc_b1, v_auc_b2 = val_auc > b1_val_auc, val_auc > b2_val_auc
        v_f1_b1, v_f1_b2 = val_f1 > b1_val_f1, val_f1 > b2_val_f1
        v_any = (v_auc_b1 and v_auc_b2) or (v_f1_b1 and v_f1_b2)
        v_both = v_auc_b1 and v_auc_b2 and v_f1_b1 and v_f1_b2
        v_stab = val_ari > max(b1_val_ari, b2_val_ari)
        v_pass = v_any or v_stab

        ablation_rows.append(
            {
                "config_id": cid,
                "label": str(c["label"]),
                "role": str(c["role"]),
                "p": float(c["p"]),
                "tau": float(c["tau"]),
                "val_roc_auc_mean": val_auc,
                "val_roc_auc_std": _std(sub["probe_roc_auc_val"].tolist()),
                "val_f1_mean": val_f1,
                "val_f1_std": _std(sub["probe_f1_val"].tolist()),
                "test_roc_auc_mean": test_auc,
                "test_roc_auc_std": _std(sub["probe_roc_auc_test"].tolist()),
                "test_f1_mean": test_f1,
                "test_f1_std": _std(sub["probe_f1_test"].tolist()),
                "delta_roc_auc_test_minus_val": test_auc - val_auc,
                "delta_f1_test_minus_val": test_f1 - val_f1,
                "test_ari_mean": test_ari,
                "test_ari_std": ari_store[cid]["test"]["std"],
                "test_roc_auc_gt_B1": bool(t_auc_b1),
                "test_roc_auc_gt_B2": bool(t_auc_b2),
                "test_f1_gt_B1": bool(t_f1_b1),
                "test_f1_gt_B2": bool(t_f1_b2),
                "test_acceptance_pass": bool(t_pass),
                "val_acceptance_pass": bool(v_pass),
            }
        )
        acceptance_rows.append(
            {
                "config_id": cid,
                "label": str(c["label"]),
                "role": str(c["role"]),
                "p": float(c["p"]),
                "tau": float(c["tau"]),
                "val_roc_auc_mean": val_auc,
                "val_f1_mean": val_f1,
                "val_ari_mean": val_ari,
                "delta_roc_auc_vs_B1_val": val_auc - b1_val_auc,
                "delta_f1_vs_B1_val": val_f1 - b1_val_f1,
                "val_roc_auc_gt_B1": bool(v_auc_b1),
                "val_roc_auc_gt_B2": bool(v_auc_b2),
                "val_f1_gt_B1": bool(v_f1_b1),
                "val_f1_gt_B2": bool(v_f1_b2),
                "val_downstream_any_beats_b1_b2": bool(v_any),
                "val_downstream_both_beats_b1_b2": bool(v_both),
                "val_stability_beats_b1_b2": bool(v_stab),
                "val_acceptance_pass": bool(v_pass),
                "test_roc_auc_mean": test_auc,
                "test_roc_auc_std": _std(sub["probe_roc_auc_test"].tolist()),
                "test_f1_mean": test_f1,
                "test_f1_std": _std(sub["probe_f1_test"].tolist()),
                "test_ari_mean": test_ari,
                "test_ari_std": ari_store[cid]["test"]["std"],
                "delta_roc_auc_vs_B1_test": test_auc - b1_test_auc,
                "delta_f1_vs_B1_test": test_f1 - b1_test_f1,
                "delta_roc_auc_vs_B2_test": test_auc - b2_test_auc,
                "delta_f1_vs_B2_test": test_f1 - b2_test_f1,
                "delta_ari_vs_B2_test": test_ari - float(b2["ari_test_mean"]),
                "test_roc_auc_gt_B1": bool(t_auc_b1),
                "test_roc_auc_gt_B2": bool(t_auc_b2),
                "test_f1_gt_B1": bool(t_f1_b1),
                "test_f1_gt_B2": bool(t_f1_b2),
                "n_seeds_auc_gt_B1_test": int((sub["probe_roc_auc_test"].to_numpy() > b1_test_auc).sum()),
                "n_seeds_f1_gt_B1_test": int((sub["probe_f1_test"].to_numpy() > b1_test_f1).sum()),
                "n_seeds_auc_gt_B2_test": int((sub["probe_roc_auc_test"].to_numpy() > b2_test_auc).sum()),
                "n_seeds_f1_gt_B2_test": int((sub["probe_f1_test"].to_numpy() > b2_test_f1).sum()),
                "test_downstream_any_beats_b1_b2": bool(t_any),
                "test_downstream_both_beats_b1_b2": bool(t_both),
                "test_stability_beats_b1_b2": bool(t_stab),
                "test_acceptance_pass": bool(t_pass),
            }
        )
    ablation_conf = pd.DataFrame(ablation_rows)
    ablation_conf.to_csv(tables_dir / "test_ablation_confirmation.csv", index=False)
    acceptance = pd.DataFrame(acceptance_rows)
    acceptance.to_csv(tables_dir / "test_acceptance_summary.csv", index=False)

    # ------------------------------------------------------------------ Profil segmen (seed 42)
    print("Membangun profil segmen Test (median/IQR fitur Test, churn Train/Val/Test) ...")
    split_train_raw = pd.read_csv(processed_dir / "splits" / "train.csv")
    split_val_raw = pd.read_csv(processed_dir / "splits" / "val.csv")
    split_test_raw = pd.read_csv(processed_dir / "splits" / "test.csv")
    target = str(cfg["data"]["target"])
    profile_rows: list[dict[str, Any]] = []
    for mid in primary_ids:
        first = summary.set_index("method_id").loc[mid]
        profile_rows.extend(
            _build_profile_rows_test(
                split_train_raw,
                split_val_raw,
                split_test_raw,
                target,
                labels_store[mid][seed_ref]["train"],
                labels_store[mid][seed_ref]["val"],
                labels_store[mid][seed_ref]["test"],
                k_main,
                {
                    "method_id": mid,
                    "family": str(first["family"]),
                    "label": str(first["label"]),
                },
            )
        )
    profiles = pd.DataFrame(profile_rows)
    profiles["method_id"] = pd.Categorical(profiles["method_id"], categories=primary_ids, ordered=True)
    profiles = profiles.sort_values(["method_id", "risk_order"]).reset_index(drop=True)
    profiles["method_id"] = profiles["method_id"].astype(str)
    profiles.to_csv(tables_dir / "cluster_profiles_test.csv", index=False)

    # ------------------------------------------------------------------ Borderline customers (Test)
    print("Analisis nasabah di perbatasan klaster (margin centroid, kuintil) ...")
    n_q = int(cfg["borderline"]["n_quantiles"])
    q_labels = [f"Q{i}" for i in range(1, n_q + 1)]
    borderline_rows: list[dict[str, Any]] = []
    borderline_overall_rows: list[dict[str, Any]] = []
    for mid in primary_ids:
        lte = labels_store[mid][seed_ref]["test"]
        ltr = labels_store[mid][seed_ref]["train"]
        Zte = {"B1": B1_test, "B2": B2_test, "B3": b3_te[seed_ref]}.get(mid, m1_te.get(mid, {}).get(seed_ref))
        if Zte is None:
            raise KeyError(mid)
        centers = centroids_store[(mid, seed_ref)]
        dists = np.sort(np.linalg.norm(Zte[:, None, :] - centers[None, :, :], axis=2), axis=1)
        margin = dists[:, 1] - dists[:, 0]
        edges = np.quantile(margin, np.linspace(0, 1, n_q + 1))
        bins = np.clip(np.digitize(margin, edges[1:-1]), 0, n_q - 1)
        sil_samples = silhouette_samples(Zte, lte)
        proba = proba_test_store[(mid, seed_ref)]
        for q in range(n_q):
            m = bins == q
            sub_t = split_test_raw.loc[m]
            borderline_rows.append(
                {
                    "method_id": mid,
                    "label": METHOD_LABELS[mid],
                    "margin_quintile": q + 1,
                    "quintile_label": q_labels[q],
                    "n_test": int(m.sum()),
                    "share_test_pct": float(m.mean() * 100.0),
                    "margin_min": float(margin[m].min()),
                    "margin_max": float(margin[m].max()),
                    "margin_mean": float(margin[m].mean()),
                    "churn_rate_test_pct": float(y_test[m].mean() * 100.0),
                    "silhouette_sample_mean": float(sil_samples[m].mean()),
                    "probe_proba_mean": float(proba[m].mean()),
                    "share_probe_positive_pct": float((proba[m] >= float(probe_cfg["threshold"])).mean() * 100.0),
                    "median_Age": float(sub_t["Age"].median()),
                    "mean_NumOfProducts": float(sub_t["NumOfProducts"].mean()),
                    "share_Germany_pct": float((sub_t["Geography"] == "Germany").mean() * 100.0),
                    "share_Inactive_pct": float((sub_t["IsActiveMember"] == 0).mean() * 100.0),
                }
            )
        churn_q1 = float(y_test[bins == 0].mean() * 100.0)
        churn_q5 = float(y_test[bins == n_q - 1].mean() * 100.0)
        neg = sil_samples < 0
        borderline_overall_rows.append(
            {
                "method_id": mid,
                "label": METHOD_LABELS[mid],
                "n_test": int(len(y_test)),
                "negative_silhouette_share_pct": float(neg.mean() * 100.0),
                "churn_negative_silhouette_pct": float(y_test[neg].mean() * 100.0) if neg.any() else float("nan"),
                "churn_nonnegative_silhouette_pct": float(y_test[~neg].mean() * 100.0) if (~neg).any() else float("nan"),
                "churn_borderline_q1_pct": churn_q1,
                "churn_core_q5_pct": churn_q5,
                "borderline_minus_core_pp": churn_q1 - churn_q5,
                "overall_test_churn_pct": float(y_test.mean() * 100.0),
                "train_silhouette_neg_share_pct": float((silhouette_samples(
                    {"B1": B1_train, "B2": B2_train, "B3": b3_tr[seed_ref]}.get(mid, m1_tr.get(mid, {}).get(seed_ref)),
                    ltr,
                ) < 0).mean() * 100.0),
            }
        )
    borderline_summary = pd.DataFrame(borderline_rows)
    borderline_overall = pd.DataFrame(borderline_overall_rows)
    borderline_summary.to_csv(tables_dir / "borderline_summary_test.csv", index=False)
    borderline_overall.to_csv(tables_dir / "borderline_overall.csv", index=False)

    # ------------------------------------------------------------------ HDBSCAN eksploratif (M1 utama, Train)
    print("Eksplorasi HDBSCAN pada embedding M1 utama (Train) ...")
    hcfg = cfg["hdbscan"]
    mcs_grid = [int(v) for v in hcfg["min_cluster_size_grid"]]
    ms_grid = [int(v) for v in hcfg["min_samples_grid"]]
    sel_mcs = int(hcfg["selected_min_cluster_size"])
    sel_ms = int(hcfg["selected_min_samples"])
    if sel_mcs not in mcs_grid or sel_ms not in ms_grid:
        raise ValueError("Konfigurasi HDBSCAN terpilih harus ada di grid.")

    def hdbscan_metrics(Z: np.ndarray, y: np.ndarray, mcs: int, ms: int) -> tuple[dict[str, Any], np.ndarray]:
        h = HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric="euclidean", cluster_selection_method="eom", copy=True)
        lab = h.fit_predict(Z)
        mask = lab >= 0
        clusters = sorted(set(lab.tolist()) - {-1})
        k_found = len(clusters)
        n_clustered = int(mask.sum())
        sil = float("nan")
        dbi = float("nan")
        if k_found > 1 and n_clustered > k_found:
            sil = float(silhouette_score(Z[mask], lab[mask]))
            dbi = float(davies_bouldin_score(Z[mask], lab[mask]))
        churns = [float(y[lab == c].mean() * 100.0) for c in clusters]
        return (
            {
                "min_cluster_size": mcs,
                "min_samples": ms,
                "n_clusters": k_found,
                "n_clustered": n_clustered,
                "noise_n": int((~mask).sum()),
                "noise_pct": float((~mask).mean() * 100.0),
                "silhouette_non_noise": sil,
                "davies_bouldin_non_noise": dbi,
                "clustered_churn_pct": float(y[mask].mean() * 100.0) if mask.any() else float("nan"),
                "noise_churn_pct": float(y[~mask].mean() * 100.0) if (~mask).any() else float("nan"),
                "churn_min_pct": float(min(churns)) if churns else float("nan"),
                "churn_max_pct": float(max(churns)) if churns else float("nan"),
                "churn_gap_pct": float(max(churns) - min(churns)) if churns else float("nan"),
                "largest_cluster_size": int(max((lab == c).sum() for c in clusters)) if clusters else 0,
            },
            lab.astype(np.int64),
        )

    hdbscan_rows: list[dict[str, Any]] = []
    hdbscan_labels_sel: np.ndarray | None = None
    for ms in ms_grid:
        for mcs in mcs_grid:
            row, lab = hdbscan_metrics(m1_tr[main_id][seed_ref], y_train, mcs, ms)
            hdbscan_rows.append(row)
            if mcs == sel_mcs and ms == sel_ms:
                hdbscan_labels_sel = lab
                np.save(hdbscan_dir / f"hdbscan_{main_id}_seed{seed_ref}_train.npy", lab.astype(np.int16))
    if hdbscan_labels_sel is None:
        raise RuntimeError("Label HDBSCAN terpilih tidak dihitung.")
    hdbscan_sweep = pd.DataFrame(hdbscan_rows).sort_values(["min_samples", "min_cluster_size"]).reset_index(drop=True)
    hdbscan_sweep.to_csv(tables_dir / "hdbscan_sweep.csv", index=False)

    hdbscan_seed_rows: list[dict[str, Any]] = []
    hdbscan_labels_by_seed: dict[int, np.ndarray] = {}
    for seed in seeds:
        row, lab = hdbscan_metrics(m1_tr[main_id][seed], y_train, sel_mcs, sel_ms)
        row = {"seed": seed, **row}
        hdbscan_seed_rows.append(row)
        hdbscan_labels_by_seed[seed] = lab
        if seed != seed_ref:
            np.save(hdbscan_dir / f"hdbscan_{main_id}_seed{seed}_train.npy", lab.astype(np.int16))
    hdbscan_seed_df = pd.DataFrame(hdbscan_seed_rows)
    hdbscan_seed_df.to_csv(tables_dir / "hdbscan_seed_stability.csv", index=False)
    hdbscan_ari = pairwise_ari(hdbscan_labels_by_seed)
    hdbscan_ari_df = pd.DataFrame(
        [
            {
                "method_id": f"M1_HDBSCAN",
                "config_id": main_id,
                "min_cluster_size": sel_mcs,
                "min_samples": sel_ms,
                "ari_mean": hdbscan_ari["mean"],
                "ari_std": hdbscan_ari["std"],
                "ari_min": hdbscan_ari["min"],
                "ari_max": hdbscan_ari["max"],
                "n_pairs": hdbscan_ari["n_pairs"],
            }
        ]
    )
    hdbscan_ari_df.to_csv(tables_dir / "hdbscan_ari_summary.csv", index=False)

    # ------------------------------------------------------------------ UMAP (fit Train, transform Val/Test)
    print("Menghitung UMAP 2D untuk B1, B2, B3, M1 utama (fit pada Train) ...")
    umap_cfg = cfg["umap"]
    umap_fit_emb: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "B1": (B1_train, B1_val, B1_test),
        "B2": (B2_train, B2_val, B2_test),
        "B3": (b3_tr[seed_ref], b3_va[seed_ref], b3_te[seed_ref]),
        main_id: (m1_tr[main_id][seed_ref], m1_va[main_id][seed_ref], m1_te[main_id][seed_ref]),
    }
    umap_coords: dict[str, dict[str, np.ndarray]] = {}
    umap_summary_rows: list[dict[str, Any]] = []
    for mid in primary_ids:
        Ztr, Zva, Zte = umap_fit_emb[mid]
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
            reducer.fit(Ztr.astype(np.float32))
            xy_tr = reducer.embedding_.astype(np.float32)
            xy_va = reducer.transform(Zva.astype(np.float32)).astype(np.float32)
            xy_te = reducer.transform(Zte.astype(np.float32)).astype(np.float32)
        if xy_tr.shape != (len(Ztr), 2) or xy_va.shape != (len(Zva), 2) or xy_te.shape != (len(Zte), 2):
            raise RuntimeError(f"Bentuk UMAP tidak sesuai untuk {mid}.")
        if not (np.isfinite(xy_tr).all() and np.isfinite(xy_va).all() and np.isfinite(xy_te).all()):
            raise RuntimeError(f"UMAP menghasilkan nilai non-finite untuk {mid}.")
        umap_coords[mid] = {"train": xy_tr, "val": xy_va, "test": xy_te}
        for split_name, arr in (("train", xy_tr), ("val", xy_va), ("test", xy_te)):
            np.save(umap_dir / f"umap_{mid}_{split_name}.npy", arr.astype(np.float32))
        lab_tr = labels_store[mid][seed_ref]["train"]
        umap_summary_rows.append(
            {
                "method_id": mid,
                "label": METHOD_LABELS[mid],
                "fit_on": str(umap_cfg["fit_on"]),
                "n_neighbors": int(umap_cfg["n_neighbors"]),
                "min_dist": float(umap_cfg["min_dist"]),
                "metric": str(umap_cfg["metric"]),
                "random_state": int(umap_cfg["random_state"]),
                "n_train": int(len(xy_tr)),
                "n_val": int(len(xy_va)),
                "n_test": int(len(xy_te)),
                "silhouette_2d_cluster_train": float(silhouette_score(xy_tr.astype(np.float64), lab_tr)),
                "silhouette_2d_churn_train": float(silhouette_score(xy_tr.astype(np.float64), y_train)),
                "umap_axis1_train_std": float(xy_tr[:, 0].std()),
                "umap_axis2_train_std": float(xy_tr[:, 1].std()),
            }
        )
        print(f"  UMAP {mid}: train {xy_tr.shape}, val {xy_va.shape}, test {xy_te.shape}")
    umap_summary = pd.DataFrame(umap_summary_rows)
    umap_summary.to_csv(tables_dir / "umap_summary.csv", index=False)

    # ------------------------------------------------------------------ Gambar
    print("Membuat 10 gambar Fase 4 ...")
    labels_primary_tr = {mid: labels_store[mid][seed_ref]["train"] for mid in primary_ids}
    _plot_umap_clusters(
        {mid: umap_coords[mid]["train"] for mid in primary_ids}, labels_primary_tr, summary, primary_ids,
        figures_dir / "01_umap_clusters.png",
    )
    _plot_umap_churn(
        {mid: umap_coords[mid]["train"] for mid in primary_ids}, labels_primary_tr, y_train, primary_ids,
        figures_dir / "02_umap_churn.png",
    )
    _plot_umap_m1_splits(umap_coords[main_id], y_val, y_test, figures_dir / "03_umap_m1_splits.png")
    _plot_val_vs_test(summary, primary_ids, figures_dir / "04_val_vs_test_metrics.png")

    fpr_grid = np.linspace(0.0, 1.0, 201)
    roc_data = {
        mid: _roc_summary(y_test, [proba_test_store[(mid, s)] for s in seeds], fpr_grid) for mid in primary_ids
    }
    _plot_test_roc(roc_data, primary_ids, figures_dir / "05_test_roc_curves.png")
    _plot_seed_stability(per_seed, ari_df, primary_ids, figures_dir / "06_test_seed_stability.png")
    overall_test_churn = float(y_test.mean() * 100.0)
    _plot_cluster_profiles(profiles, primary_ids, overall_test_churn, figures_dir / "07_cluster_profiles_test.png")
    _plot_profile_heatmap(profiles, main_id, figures_dir / "08_profile_heatmap_m1_test.png")
    _plot_borderline(borderline_summary, borderline_overall, primary_ids, overall_test_churn, figures_dir / "09_borderline_analysis.png")
    _plot_hdbscan(
        hdbscan_sweep, hdbscan_labels_sel, umap_coords[main_id]["train"], y_train, sel_mcs, sel_ms,
        figures_dir / "10_hdbscan_exploration.png",
    )

    # ------------------------------------------------------------------ Metadata
    passed_test = acceptance[acceptance["test_acceptance_pass"]]["config_id"].tolist()
    strict_test = acceptance[acceptance["test_downstream_both_beats_b1_b2"]]["config_id"].tolist()
    main_acc = acceptance.set_index("config_id").loc[main_id].to_dict()
    passed_val = acceptance[acceptance["val_acceptance_pass"]]["config_id"].tolist()
    strict_val = acceptance[acceptance["val_downstream_both_beats_b1_b2"]]["config_id"].tolist()

    finished = pd.Timestamp.utcnow()
    metadata = {
        "phase": 4,
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "duration_seconds": float((finished - started).total_seconds()),
        "test_set_used": True,
        "test_unlocked": True,
        "test_usage": str(cfg["protocol"]["test_usage"]),
        "fit_on_test": False,
        "evaluate_on": list(cfg["protocol"]["evaluate_on"]),
        "seeds": seeds,
        "seed_reference": seed_ref,
        "k_primary": k_main,
        "kmeans": km_kwargs,
        "linear_probe": probe_cfg,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "n_features": int(X_train.shape[1]),
        "feature_names": feature_names,
        "overall_train_churn_pct": float(y_train.mean() * 100.0),
        "overall_val_churn_pct": float(y_val.mean() * 100.0),
        "overall_test_churn_pct": overall_test_churn,
        "main_config_id": main_id,
        "ordered_config_ids": ordered_config_ids,
        "primary_methods": primary_ids,
        "protocol_notes": {
            "geometry": "Silhouette & Davies-Bouldin dihitung pada Train (protokol) dan dicek pada Test.",
            "stability": "ARI pairwise 5 seed dihitung pada label Train dan label Test (hasil predict K-Means Train).",
            "linear_probe": "LogisticRegression di-fit pada Train; ROC-AUC/F1 dilaporkan pada Validation dan Test.",
            "profiles": "Median/IQR fitur dihitung pada Test; risk_order diurutkan dari churn Train.",
            "umap": "UMAP di-fit pada Train saja (seed 42); Val/Test ditransformasi.",
            "hdbscan": "Eksploratif pada embedding M1 utama Train; bukan bagian acceptance.",
        },
        "acceptance": {
            "definition": (
                "Pass bila rata-rata 5 seed mengalahkan B1 dan B2 pada minimal satu metrik downstream "
                "(ROC-AUC atau F1), ATAU pada stabilitas (ARI > B1 dan B2). "
                "downstream_both = ROC-AUC dan F1 keduanya mengalahkan B1 dan B2."
            ),
            "validation": {
                "source": "Phase 3 acceptance_summary.csv (recomputed flags)",
                "baselines": {
                    "B1": {"roc_auc": b1_val_auc, "f1": b1_val_f1, "ari": b1_val_ari},
                    "B2": {"roc_auc": b2_val_auc, "f1": b2_val_f1, "ari": b2_val_ari},
                },
                "passed_configs": passed_val,
                "downstream_both_passed_configs": strict_val,
                "any_config_passed": bool(passed_val),
                "main_config_passed": bool(main_acc["val_acceptance_pass"]),
                "main_config_downstream_both": bool(main_acc["val_downstream_both_beats_b1_b2"]),
            },
            "test": {
                "baselines": {
                    "B1": {"roc_auc": b1_test_auc, "f1": b1_test_f1, "ari": float(b1["ari_test_mean"])},
                    "B2": {"roc_auc": b2_test_auc, "f1": b2_test_f1, "ari": float(b2["ari_test_mean"])},
                },
                "passed_configs": passed_test,
                "downstream_both_passed_configs": strict_test,
                "any_config_passed": bool(passed_test),
                "main_config_passed": bool(main_acc["test_acceptance_pass"]),
                "main_config_downstream_both": bool(main_acc["test_downstream_both_beats_b1_b2"]),
                "main_config_auc_gt_b1": bool(main_acc["test_roc_auc_gt_B1"]),
                "main_config_f1_gt_b1": bool(main_acc["test_f1_gt_B1"]),
                "main_config_n_seeds_auc_gt_b1": int(main_acc["n_seeds_auc_gt_B1_test"]),
                "main_config_n_seeds_f1_gt_b1": int(main_acc["n_seeds_f1_gt_B1_test"]),
                "best_by_roc_auc": str(ablation_conf.loc[ablation_conf["test_roc_auc_mean"].idxmax(), "config_id"]),
                "best_by_f1": str(ablation_conf.loc[ablation_conf["test_f1_mean"].idxmax(), "config_id"]),
                "best_by_ari": str(ablation_conf.loc[ablation_conf["test_ari_mean"].idxmax(), "config_id"]),
            },
        },
        "borderline": {
            "definition": "margin = jarak centroid terdekat kedua - terdekat pertama (embedding Test, K-Means Train seed 42); Q1 = 20% paling dekat batas.",
            "n_quantiles": n_q,
        },
        "hdbscan": {
            "grid_min_cluster_size": mcs_grid,
            "grid_min_samples": ms_grid,
            "selected_min_cluster_size": sel_mcs,
            "selected_min_samples": sel_ms,
            "selected_seed42": hdbscan_sweep[(hdbscan_sweep["min_cluster_size"] == sel_mcs) & (hdbscan_sweep["min_samples"] == sel_ms)].iloc[0].to_dict(),
            "seed_stability_ari": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in hdbscan_ari.items() if k not in ("matrix", "pairwise")},
        },
        "umap": umap_cfg,
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "umap_learn": umap.__version__,
        },
    }
    with (artifacts_dir / "experiment_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False, default=lambda o: float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else str(o))

    return {
        "per_seed": per_seed,
        "summary": summary,
        "ari": ari_df,
        "delta": delta_df,
        "ablation_confirmation": ablation_conf,
        "acceptance": acceptance,
        "profiles": profiles,
        "borderline_summary": borderline_summary,
        "borderline_overall": borderline_overall,
        "hdbscan_sweep": hdbscan_sweep,
        "hdbscan_seed_stability": hdbscan_seed_df,
        "hdbscan_ari": hdbscan_ari_df,
        "umap_summary": umap_summary,
        "metadata": metadata,
    }
