"""Eksperimen Fase 2: baseline B1 (raw scaled), B2 (PCA), B3 (Autoencoder) + K-Means.

Protokol singkat:
- Semua metode memakai split Train/Validation dari Fase 1 dan K utama yang sama.
- K-Means di-fit pada Train; label Validation diperoleh dengan predict.
- Silhouette/DBI dihitung pada Train; stabilitas = rata-rata ARI pairwise antar 5 seed.
- Linear probe di-fit pada Train dan dievaluasi pada Validation (Test tidak disentuh).
- B1/B2: variasi seed hanya pada K-Means. B3: variasi seed pada pelatihan AE + K-Means.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from src.autoencoder import (  # noqa: E402
    TabularAutoencoder,
    encode_latent,
    reconstruction_mse_per_feature,
    train_autoencoder,
)
from src.config import project_path  # noqa: E402
from src.evaluation import (  # noqa: E402
    clustering_metrics,
    effective_rank,
    fit_kmeans,
    fit_linear_probe,
    pairwise_ari,
)
from src.preprocessing import load_processed_splits  # noqa: E402

METHOD_ORDER = ["B1", "B2", "B3"]
METHOD_COLORS = {"B1": "#4C78A8", "B2": "#54A24B", "B3": "#F58518"}
PALETTE = {0: "#4C78A8", 1: "#E45756"}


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


def _std(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _save_fig(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path)
    plt.close(fig)


def _plot_k_selection(
    k_sens: pd.DataFrame,
    k_main: int,
    method_id: str,
    method_name: str,
    path: Path,
) -> None:
    sub = k_sens[k_sens["method_id"] == method_id].sort_values("k")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    axes[0].plot(sub["k"], sub["silhouette_train"], marker="o", color=METHOD_COLORS[method_id], lw=2)
    axes[0].axvline(k_main, color="#E45756", ls="--", lw=1.2, label=f"k utama = {k_main}")
    axes[0].set_title(f"Silhouette vs k — {method_id} (Train, seed 42)")
    axes[0].set_xlabel("Jumlah klaster k")
    axes[0].set_ylabel("Silhouette (lebih tinggi lebih baik)")
    axes[0].set_xticks(sub["k"].astype(int))
    axes[0].legend()
    axes[1].plot(sub["k"], sub["davies_bouldin_train"], marker="o", color=METHOD_COLORS[method_id], lw=2)
    axes[1].axvline(k_main, color="#E45756", ls="--", lw=1.2, label=f"k utama = {k_main}")
    axes[1].set_title(f"Davies-Bouldin vs k — {method_id} (Train, seed 42)")
    axes[1].set_xlabel("Jumlah klaster k")
    axes[1].set_ylabel("Davies-Bouldin (lebih rendah lebih baik)")
    axes[1].set_xticks(sub["k"].astype(int))
    axes[1].legend()
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_pca_sensitivity(pca_sens: pd.DataFrame, n_primary: int, path: Path) -> None:
    sub = pca_sens.sort_values("n_components")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, metric, title, ylabel in [
        (axes[0], "silhouette_train", "Silhouette vs komponen PCA", "Silhouette (↑)"),
        (axes[1], "davies_bouldin_train", "Davies-Bouldin vs komponen PCA", "Davies-Bouldin (↓)"),
    ]:
        ax.plot(sub["n_components"], sub[metric], marker="o", color=METHOD_COLORS["B2"], lw=2)
        ax.axvline(n_primary, color="#E45756", ls="--", lw=1.2, label=f"utama = {n_primary} komponen (95% varians)")
        ax.set_title(title)
        ax.set_xlabel("Jumlah komponen PCA")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sub["n_components"].astype(int))
        ax.legend(fontsize=8)
    axes[2].plot(sub["n_components"], sub["probe_roc_auc"], marker="o", color="#4C78A8", lw=2, label="ROC-AUC")
    axes[2].plot(sub["n_components"], sub["probe_f1"], marker="s", color="#E45756", lw=2, label="F1")
    axes[2].axvline(n_primary, color="#E45756", ls="--", lw=1.2)
    axes[2].set_title("Linear probe vs komponen PCA")
    axes[2].set_xlabel("Jumlah komponen PCA")
    axes[2].set_ylabel("Skor (Val)")
    axes[2].set_xticks(sub["n_components"].astype(int))
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_ae_curves(histories: dict[int, pd.DataFrame], ae_summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
    for seed, hist in sorted(histories.items()):
        axes[0].plot(hist["epoch"], hist["train_mse"], lw=1.7, label=f"seed {seed}")
        axes[1].plot(hist["epoch"], hist["val_mse"], lw=1.7, label=f"seed {seed}")
        best = ae_summary.loc[ae_summary["seed"] == seed].iloc[0]
        axes[1].scatter([best["best_epoch"]], [best["best_val_mse"]], s=30, zorder=5)
    axes[0].set_title("Autoencoder — training MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE (fitur terproses)")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Autoencoder — validation MSE (early stopping)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE (fitur terproses)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_recon_by_feature(recon: pd.DataFrame, path: Path) -> None:
    sub = recon.sort_values("val_mse", ascending=True)
    colors = ["#4C78A8" if g == "numerik" else "#F58518" for g in sub["group"]]
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    ax.barh(sub["feature"], sub["val_mse"], color=colors)
    ax.set_title("MSE rekonstruksi per fitur — Autoencoder (seed 42, Validation)")
    ax.set_xlabel("MSE per fitur (lebih rendah lebih baik)")
    ax.set_ylabel("")
    from matplotlib.patches import Patch

    ax.legend(
        handles=[Patch(color="#4C78A8", label="numerik"), Patch(color="#F58518", label="kategorikal (one-hot)")],
        loc="lower right",
    )
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_metric_comparison(summary: pd.DataFrame, path: Path) -> None:
    order = [m for m in METHOD_ORDER if m in set(summary["method_id"])]
    summary = summary.set_index("method_id").loc[order].reset_index()
    labels = [f"{r.method_id}\n{r.method}" for r in summary.itertuples()]
    colors = [METHOD_COLORS[m] for m in summary["method_id"]]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))

    ax = axes[0, 0]
    vals = summary["silhouette_mean"].to_numpy()
    errs = summary["silhouette_std"].to_numpy()
    bars = ax.bar(labels, vals, yerr=errs, capsize=4, color=colors, alpha=0.9)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=6, fontsize=9)
    ax.set_title("Silhouette (Train, ↑ lebih baik)")
    ax.set_ylabel("Silhouette")
    ax.set_ylim(0, max(vals + errs) * 1.25 + 0.02)

    ax = axes[0, 1]
    vals = summary["davies_bouldin_mean"].to_numpy()
    errs = summary["davies_bouldin_std"].to_numpy()
    bars = ax.bar(labels, vals, yerr=errs, capsize=4, color=colors, alpha=0.9)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=6, fontsize=9)
    ax.set_title("Davies-Bouldin (Train, ↓ lebih baik)")
    ax.set_ylabel("Davies-Bouldin")
    ax.set_ylim(0, max(vals + errs) * 1.25 + 0.1)

    ax = axes[1, 0]
    vals = summary["ari_mean"].to_numpy()
    errs = summary["ari_std"].to_numpy()
    bars = ax.bar(labels, vals, yerr=errs, capsize=4, color=colors, alpha=0.9)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=6, fontsize=9)
    ax.set_title("Stabilitas klaster: ARI pairwise antar 5 seed (↑)")
    ax.set_ylabel("ARI rata-rata")
    lo = max(0.0, min(vals - errs) - 0.08)
    ax.set_ylim(lo, 1.02)

    ax = axes[1, 1]
    x = np.arange(len(summary))
    width = 0.36
    auc = summary["probe_roc_auc_mean"].to_numpy()
    auc_std = summary["probe_roc_auc_std"].to_numpy()
    f1 = summary["probe_f1_mean"].to_numpy()
    f1_std = summary["probe_f1_std"].to_numpy()
    bars1 = ax.bar(x - width / 2, auc, width, yerr=auc_std, capsize=3, color="#4C78A8", label="ROC-AUC")
    bars2 = ax.bar(x + width / 2, f1, width, yerr=f1_std, capsize=3, color="#E45756", label="F1")
    ax.bar_label(bars1, labels=[f"{v:.3f}" for v in auc], padding=4, fontsize=8)
    ax.bar_label(bars2, labels=[f"{v:.3f}" for v in f1], padding=4, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Linear probe (Val, ↑ lebih baik)")
    ax.set_ylabel("Skor")
    ax.set_ylim(0, min(1.0, max(auc.max(), f1.max()) + 0.18))
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Perbandingan baseline B1 / B2 / B3 (k = 5)", fontsize=14, y=1.01)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_k_sensitivity(k_sens: pd.DataFrame, k_main: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5))
    for mid in METHOD_ORDER:
        sub = k_sens[k_sens["method_id"] == mid].sort_values("k")
        if sub.empty:
            continue
        c = METHOD_COLORS[mid]
        axes[0].plot(sub["k"], sub["silhouette_train"], marker="o", color=c, lw=2, label=mid)
        axes[1].plot(sub["k"], sub["davies_bouldin_train"], marker="o", color=c, lw=2, label=mid)
        axes[2].plot(sub["k"], sub["ari_mean"], marker="o", color=c, lw=2, label=mid)
        axes[2].fill_between(
            sub["k"], sub["ari_mean"] - sub["ari_std"], sub["ari_mean"] + sub["ari_std"], color=c, alpha=0.12
        )
    for ax, title, ylabel in [
        (axes[0], "Silhouette vs k (Train, seed 42)", "Silhouette (↑)"),
        (axes[1], "Davies-Bouldin vs k (Train, seed 42)", "Davies-Bouldin (↓)"),
        (axes[2], "ARI pairwise antar 5 seed vs k", "ARI rata-rata"),
    ]:
        ax.axvline(k_main, color="#E45756", ls="--", lw=1.2)
        ax.set_title(title)
        ax.set_xlabel("Jumlah klaster k")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(k_sens["k"].unique().astype(int)))
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_cluster_profiles(profiles: pd.DataFrame, overall_churn: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, mid in zip(axes, METHOD_ORDER):
        sub = profiles[profiles["method_id"] == mid].sort_values("risk_order")
        if sub.empty:
            continue
        x = np.arange(1, len(sub) + 1)
        bars = ax.bar(x, sub["churn_rate_val_pct"], color=METHOD_COLORS[mid], alpha=0.9)
        ax.axhline(overall_churn, color="#E45756", ls="--", lw=1.2, label=f"Rata-rata Val ({overall_churn:.1f}%)")
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in sub["churn_rate_val_pct"]], padding=3, fontsize=8.5)
        ax.set_title(f"{mid} — {sub['method'].iloc[0]}")
        ax.set_xlabel("Klaster (urut churn rate Validation)")
        ax.set_xticks(x)
        ax.set_ylabel("Churn rate Validation (%)" if mid == METHOD_ORDER[0] else "")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Profil risiko awal per klaster (k = 5, seed 42, Validation)", fontsize=14, y=1.02)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_ari_heatmaps(ari_by_method: dict[str, dict[str, Any]], path: Path) -> None:
    all_vals = [v for mid in METHOD_ORDER for row in ari_by_method[mid]["matrix"] for v in row]
    vmin = max(0.0, float(np.floor(min(all_vals) * 100) / 100) - 0.01)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, mid in zip(axes, METHOD_ORDER):
        info = ari_by_method[mid]
        mat = pd.DataFrame(info["matrix"], index=info["seeds"], columns=info["seeds"])
        sns.heatmap(
            mat,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            vmin=vmin,
            vmax=1.0,
            square=True,
            ax=ax,
            cbar=ax is axes[-1],
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(f"{mid} — ARI pairwise (mean={info['mean']:.3f})")
        ax.set_xlabel("seed")
        ax.set_ylabel("seed")
    fig.tight_layout()
    _save_fig(fig, path)


def run_phase2_experiment(cfg: dict[str, Any]) -> dict[str, Any]:
    """Jalankan seluruh eksperimen baseline dan tulis semua artefak Fase 2."""
    started = pd.Timestamp.utcnow()
    _style()

    seed_ref = int(cfg["seed"])
    seeds = [int(s) for s in cfg["seeds"]]
    if seed_ref not in seeds:
        raise ValueError("seed referensi harus termasuk dalam seeds")
    if len(seeds) < 2:
        raise ValueError("Minimal 2 seed diperlukan untuk ARI antar-seed.")

    processed_dir = project_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = project_path(cfg, cfg["paths"]["reports_dir"])
    artifacts_dir = project_path(cfg, cfg["paths"]["artifacts_dir"])
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    emb_dir = artifacts_dir / "embeddings"
    clusters_dir = artifacts_dir / "clusters"
    models_dir = artifacts_dir / "models"
    for d in (tables_dir, figures_dir, emb_dir, clusters_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    proc = load_processed_splits(processed_dir)
    X_train = np.asarray(proc["X_train"], dtype=np.float64)
    X_val = np.asarray(proc["X_val"], dtype=np.float64)
    y_train = np.asarray(proc["y_train"], dtype=np.int64)
    y_val = np.asarray(proc["y_val"], dtype=np.int64)
    feature_names = list(proc["feature_names"])
    # Catatan: X_test/y_test sengaja TIDAK dimuat di Fase 2.
    if "X_test" in proc:
        del proc["X_test"], proc["y_test"]

    with (processed_dir / "preprocessing_metadata.json").open(encoding="utf-8") as fh:
        prep_meta = json.load(fh)
    numerical_features = list(prep_meta["features"]["numerical_features"])

    protocol = cfg["protocol"]
    k_main = int(protocol["k_primary"])
    k_candidates = [int(k) for k in protocol["k_candidates"]]
    km_kwargs = {
        "n_init": int(protocol["n_init"]),
        "max_iter": int(protocol["max_iter"]),
        "tol": float(protocol["tol"]),
    }
    probe_kwargs = {
        "C": float(cfg["linear_probe"]["C"]),
        "class_weight": cfg["linear_probe"]["class_weight"],
        "max_iter": int(cfg["linear_probe"]["max_iter"]),
        "solver": cfg["linear_probe"]["solver"],
        "threshold": float(cfg["linear_probe"]["threshold"]),
    }

    method_names = {
        "B1": str(cfg["b1"]["name"]),
        "B2": str(cfg["b2"]["name"]),
        "B3": str(cfg["b3"]["name"]),
    }

    per_seed_rows: list[dict[str, Any]] = []
    labels_store: dict[str, dict[int, dict[str, np.ndarray]]] = {m: {} for m in METHOD_ORDER}
    k_sens_rows: list[dict[str, Any]] = []

    def record_run(
        mid: str,
        seed: int,
        Z_train: np.ndarray,
        Z_val: np.ndarray,
        save_embeddings: bool = False,
        embedding_suffix: str | None = None,
    ) -> None:
        km = fit_kmeans(Z_train, k=k_main, seed=seed, **km_kwargs)
        labels_train = km.labels_.astype(np.int64)
        labels_val = km.predict(Z_val).astype(np.int64)
        labels_store[mid][seed] = {"train": labels_train, "val": labels_val}

        met = clustering_metrics(Z_train, labels_train, inertia=km.inertia_)
        probe = fit_linear_probe(Z_train, y_train, Z_val, y_val, seed=seed, **probe_kwargs)
        stds = np.asarray(Z_train, dtype=np.float64).std(axis=0)
        churn_train_per_cluster = [float(y_train[labels_train == j].mean()) for j in range(k_main)]
        row = {
            "method_id": mid,
            "method": method_names[mid],
            "seed": seed,
            "k": k_main,
            "representation_dim": int(Z_train.shape[1]),
            "effective_rank": float(effective_rank(Z_train)),
            "min_dim_std": float(stds.min()),
            "mean_dim_std": float(stds.mean()),
            "silhouette_train": met["silhouette"],
            "davies_bouldin_train": met["davies_bouldin"],
            "inertia_train": met["inertia"],
            "min_cluster_size_train": met["min_cluster_size"],
            "max_cluster_size_train": met["max_cluster_size"],
            "churn_rate_train_min": float(np.min(churn_train_per_cluster)),
            "churn_rate_train_max": float(np.max(churn_train_per_cluster)),
            "probe_roc_auc": probe["roc_auc"],
            "probe_f1": probe["f1"],
            "probe_precision": probe["precision"],
            "probe_recall": probe["recall"],
            "probe_accuracy": probe["accuracy"],
            "probe_n_iter": probe["n_iter"],
        }
        per_seed_rows.append(row)

        np.save(clusters_dir / f"{mid}_seed{seed}_train.npy", labels_train.astype(np.int16))
        np.save(clusters_dir / f"{mid}_seed{seed}_val.npy", labels_val.astype(np.int16))
        if save_embeddings:
            emb_suffix = f"_seed{seed}" if embedding_suffix is None else embedding_suffix
            np.save(emb_dir / f"{mid}{emb_suffix}_train.npy", np.asarray(Z_train, dtype=np.float32))
            np.save(emb_dir / f"{mid}{emb_suffix}_val.npy", np.asarray(Z_val, dtype=np.float32))

    def run_k_sweep(mid: str, get_rep: Callable[[int], tuple[np.ndarray, np.ndarray]]) -> None:
        for k in k_candidates:
            Ztr_ref, _ = get_rep(seed_ref)
            km_ref = fit_kmeans(Ztr_ref, k=k, seed=seed_ref, **km_kwargs)
            met = clustering_metrics(Ztr_ref, km_ref.labels_, inertia=km_ref.inertia_)
            labels_k = {
                s: fit_kmeans(get_rep(s)[0], k=k, seed=s, **km_kwargs).labels_
                for s in seeds
            }
            ari = pairwise_ari(labels_k)
            k_sens_rows.append(
                {
                    "method_id": mid,
                    "method": method_names[mid],
                    "k": k,
                    "silhouette_train": met["silhouette"],
                    "davies_bouldin_train": met["davies_bouldin"],
                    "ari_mean": ari["mean"],
                    "ari_std": ari["std"],
                    "ari_min": ari["min"],
                    "ari_max": ari["max"],
                }
            )

    # ------------------------------------------------------------------ B1
    for seed in seeds:
        record_run("B1", seed, X_train, X_val, save_embeddings=(seed == seed_ref), embedding_suffix="")
    run_k_sweep("B1", lambda _seed: (X_train, X_val))

    # ------------------------------------------------------------------ B2
    pca_full = PCA(random_state=seed_ref).fit(X_train)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    threshold = float(cfg["b2"]["variance_threshold"])
    n_components = int(np.searchsorted(cum_var, threshold) + 1)
    n_components = min(n_components, X_train.shape[1])
    explained_pct = float(cum_var[n_components - 1] * 100.0)
    pca_meta = {
        "fit_on": "X_train only",
        "seed": seed_ref,
        "variance_threshold": threshold,
        "n_components": n_components,
        "cumulative_variance_pct": explained_pct,
        "explained_variance_ratio": [float(v) for v in pca_full.explained_variance_ratio_],
        "cumulative_variance_ratio": [float(v) for v in cum_var],
        "n_components_for_90pct": int(np.searchsorted(cum_var, 0.90) + 1),
        "n_components_for_95pct": int(np.searchsorted(cum_var, 0.95) + 1),
    }
    with (artifacts_dir / "pca_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(pca_meta, fh, indent=2, ensure_ascii=False)
    joblib.dump(pca_full, artifacts_dir / "pca.joblib")

    Z_train_pca_full = pca_full.transform(X_train)
    Z_val_pca_full = pca_full.transform(X_val)
    Z_train_b2 = Z_train_pca_full[:, :n_components]
    Z_val_b2 = Z_val_pca_full[:, :n_components]

    for seed in seeds:
        record_run("B2", seed, Z_train_b2, Z_val_b2, save_embeddings=(seed == seed_ref), embedding_suffix="")
    run_k_sweep("B2", lambda _seed: (Z_train_b2, Z_val_b2))

    pca_sens_rows: list[dict[str, Any]] = []
    pca_components = sorted(set([int(v) for v in cfg["b2"]["sensitivity_components"]] + [n_components]))
    for n_comp in pca_components:
        Ztr_c = Z_train_pca_full[:, :n_comp]
        Zva_c = Z_val_pca_full[:, :n_comp]
        km_c = fit_kmeans(Ztr_c, k=k_main, seed=seed_ref, **km_kwargs)
        met_c = clustering_metrics(Ztr_c, km_c.labels_, inertia=km_c.inertia_)
        probe_c = fit_linear_probe(Ztr_c, y_train, Zva_c, y_val, seed=seed_ref, **probe_kwargs)
        pca_sens_rows.append(
            {
                "method_id": "B2",
                "n_components": n_comp,
                "cumulative_variance_pct": float(cum_var[n_comp - 1] * 100.0),
                "silhouette_train": met_c["silhouette"],
                "davies_bouldin_train": met_c["davies_bouldin"],
                "probe_roc_auc": probe_c["roc_auc"],
                "probe_f1": probe_c["f1"],
                "is_primary": n_comp == n_components,
            }
        )
    pca_sens = pd.DataFrame(pca_sens_rows).sort_values("n_components").reset_index(drop=True)

    # ------------------------------------------------------------------ B3
    b3_cfg = cfg["b3"]
    b3_latents: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    b3_models: dict[int, TabularAutoencoder] = {}
    histories: dict[int, pd.DataFrame] = {}
    ae_summary_rows: list[dict[str, Any]] = []

    for seed in seeds:
        model, history, info = train_autoencoder(X_train.astype(np.float32), X_val.astype(np.float32), b3_cfg, seed=seed)
        Ztr_lat = encode_latent(model, X_train.astype(np.float32)).astype(np.float64)
        Zva_lat = encode_latent(model, X_val.astype(np.float32)).astype(np.float64)
        b3_latents[seed] = (Ztr_lat, Zva_lat)
        b3_models[seed] = model
        histories[seed] = history.copy()
        ae_summary_rows.append(info)
        torch.save(model.state_dict(), models_dir / f"B3_autoencoder_seed{seed}.pt")
        history.assign(seed=seed)[["seed", "epoch", "train_mse", "val_mse"]].to_csv(
            tables_dir / f"ae_training_history_seed{seed}.csv", index=False
        )
        record_run("B3", seed, Ztr_lat, Zva_lat, save_embeddings=True, embedding_suffix=None)

    # Salinan referensi (seed 42) dengan nama seragam B3_{train,val}.npy
    np.save(emb_dir / "B3_train.npy", b3_latents[seed_ref][0].astype(np.float32))
    np.save(emb_dir / "B3_val.npy", b3_latents[seed_ref][1].astype(np.float32))
    run_k_sweep("B3", lambda s: b3_latents[s])

    ae_summary = pd.DataFrame(ae_summary_rows).sort_values("seed").reset_index(drop=True)
    ae_summary.to_csv(tables_dir / "ae_training_summary.csv", index=False)

    recon_val = reconstruction_mse_per_feature(b3_models[seed_ref], X_val.astype(np.float32))
    recon_train = reconstruction_mse_per_feature(b3_models[seed_ref], X_train.astype(np.float32))
    recon_df = pd.DataFrame(
        {
            "feature": feature_names,
            "group": ["numerik" if f in numerical_features else "kategorikal (one-hot)" for f in feature_names],
            "train_mse": recon_train,
            "val_mse": recon_val,
        }
    ).sort_values("val_mse", ascending=False).reset_index(drop=True)
    recon_df.to_csv(tables_dir / "ae_reconstruction_by_feature.csv", index=False)

    # ------------------------------------------------------------------ ARI
    ari_by_method: dict[str, dict[str, Any]] = {}
    for mid in METHOD_ORDER:
        labels_by_seed = {s: labels_store[mid][s]["train"] for s in seeds}
        ari = pairwise_ari(labels_by_seed)
        ari_by_method[mid] = ari
        mat = pd.DataFrame(ari["matrix"], index=ari["seeds"], columns=ari["seeds"])
        mat.index.name = "seed"
        mat.to_csv(tables_dir / f"ari_pairwise_{mid}.csv")
        pd.DataFrame(ari["pairwise"]).to_csv(tables_dir / f"ari_pairs_{mid}.csv", index=False)

    # ------------------------------------------------------------------ Tabel utama
    per_seed = pd.DataFrame(per_seed_rows)
    per_seed["method_id"] = pd.Categorical(per_seed["method_id"], categories=METHOD_ORDER, ordered=True)
    per_seed = per_seed.sort_values(["method_id", "seed"]).reset_index(drop=True)
    per_seed.to_csv(tables_dir / "baseline_per_seed.csv", index=False)

    profile_rows: list[dict[str, Any]] = []
    split_train_raw = pd.read_csv(processed_dir / "splits" / "train.csv")
    split_val_raw = pd.read_csv(processed_dir / "splits" / "val.csv")
    target = cfg["data"]["target"]
    overall_val_churn = float(y_val.mean() * 100.0)
    summary_rows: list[dict[str, Any]] = []

    for mid in METHOD_ORDER:
        sub = per_seed[per_seed["method_id"] == mid]
        train_labels_ref = labels_store[mid][seed_ref]["train"]
        val_labels_ref = labels_store[mid][seed_ref]["val"]
        churn_val_per_cluster = [float(y_val[val_labels_ref == j].mean()) for j in range(k_main)]

        summary_row = {
            "method_id": mid,
            "method": method_names[mid],
            "representation_dim": int(sub["representation_dim"].iloc[0]),
            "k": k_main,
            "silhouette_mean": _mean(sub["silhouette_train"].tolist()),
            "silhouette_std": _std(sub["silhouette_train"].tolist()),
            "davies_bouldin_mean": _mean(sub["davies_bouldin_train"].tolist()),
            "davies_bouldin_std": _std(sub["davies_bouldin_train"].tolist()),
            "ari_mean": ari_by_method[mid]["mean"],
            "ari_std": ari_by_method[mid]["std"],
            "ari_min": ari_by_method[mid]["min"],
            "ari_max": ari_by_method[mid]["max"],
            "probe_roc_auc_mean": _mean(sub["probe_roc_auc"].tolist()),
            "probe_roc_auc_std": _std(sub["probe_roc_auc"].tolist()),
            "probe_f1_mean": _mean(sub["probe_f1"].tolist()),
            "probe_f1_std": _std(sub["probe_f1"].tolist()),
            "probe_precision_mean": _mean(sub["probe_precision"].tolist()),
            "probe_recall_mean": _mean(sub["probe_recall"].tolist()),
            "effective_rank_mean": _mean(sub["effective_rank"].tolist()),
            "effective_rank_std": _std(sub["effective_rank"].tolist()),
            "probe_n_iter_mean": _mean(sub["probe_n_iter"].tolist()),
            "min_cluster_size_ref": int(sub[sub["seed"] == seed_ref]["min_cluster_size_train"].iloc[0]),
            "max_cluster_size_ref": int(sub[sub["seed"] == seed_ref]["max_cluster_size_train"].iloc[0]),
            "val_churn_rate_min_pct": float(np.min(churn_val_per_cluster) * 100.0),
            "val_churn_rate_max_pct": float(np.max(churn_val_per_cluster) * 100.0),
            "val_churn_rate_gap_pct": float((np.max(churn_val_per_cluster) - np.min(churn_val_per_cluster)) * 100.0),
        }
        summary_rows.append(summary_row)

        # Profil klaster pada seed referensi (data Validation, model di-fit pada Train)
        tmp_val = split_val_raw.copy()
        tmp_val["_cluster"] = val_labels_ref
        tmp_train = split_train_raw.copy()
        tmp_train["_cluster"] = train_labels_ref
        rows_this_method: list[dict[str, Any]] = []
        for cluster_id in range(k_main):
            v = tmp_val[tmp_val["_cluster"] == cluster_id]
            t = tmp_train[tmp_train["_cluster"] == cluster_id]
            rows_this_method.append(
                {
                    "method_id": mid,
                    "method": method_names[mid],
                    "kmeans_cluster": int(cluster_id),
                    "n_train": int(len(t)),
                    "share_train_pct": float(len(t) / len(tmp_train) * 100.0),
                    "n_val": int(len(v)),
                    "churn_rate_train_pct": float(t[target].mean() * 100.0),
                    "churn_rate_val_pct": float(v[target].mean() * 100.0),
                    "median_Age": float(v["Age"].median()),
                    "median_Balance": float(v["Balance"].median()),
                    "median_CreditScore": float(v["CreditScore"].median()),
                    "median_Tenure": float(v["Tenure"].median()),
                    "median_EstimatedSalary": float(v["EstimatedSalary"].median()),
                    "mean_NumOfProducts": float(v["NumOfProducts"].mean()),
                    "share_NumOfProducts_3plus_pct": float((v["NumOfProducts"] >= 3).mean() * 100.0),
                    "share_Germany_pct": float((v["Geography"] == "Germany").mean() * 100.0),
                    "share_Female_pct": float((v["Gender"] == "Female").mean() * 100.0),
                    "share_Inactive_pct": float((v["IsActiveMember"] == 0).mean() * 100.0),
                    "share_HasCrCard_pct": float((v["HasCrCard"] == 1).mean() * 100.0),
                    "share_BalanceZero_pct": float((v["Balance"] == 0).mean() * 100.0),
                }
            )
        rows_this_method = sorted(rows_this_method, key=lambda r: r["churn_rate_val_pct"])
        for rank, r in enumerate(rows_this_method, start=1):
            r["risk_order"] = rank
            profile_rows.append(r)

    summary = pd.DataFrame(summary_rows)
    summary["method_id"] = pd.Categorical(summary["method_id"], categories=METHOD_ORDER, ordered=True)
    summary = summary.sort_values("method_id").reset_index(drop=True)
    summary["method_id"] = summary["method_id"].astype(str)
    summary.to_csv(tables_dir / "baseline_summary.csv", index=False)

    profiles = pd.DataFrame(profile_rows)
    profiles["method_id"] = pd.Categorical(profiles["method_id"], categories=METHOD_ORDER, ordered=True)
    profiles = profiles.sort_values(["method_id", "risk_order"]).reset_index(drop=True)
    profiles["method_id"] = profiles["method_id"].astype(str)
    profiles.to_csv(tables_dir / "cluster_profiles.csv", index=False)

    k_sens = pd.DataFrame(k_sens_rows)
    k_sens["method_id"] = pd.Categorical(k_sens["method_id"], categories=METHOD_ORDER, ordered=True)
    k_sens = k_sens.sort_values(["method_id", "k"]).reset_index(drop=True)
    k_sens["method_id"] = k_sens["method_id"].astype(str)
    k_sens.to_csv(tables_dir / "k_sensitivity.csv", index=False)
    pca_sens.to_csv(tables_dir / "pca_sensitivity.csv", index=False)

    # ------------------------------------------------------------------ Gambar
    _plot_k_selection(k_sens, k_main, "B1", method_names["B1"], figures_dir / "01_k_selection_b1.png")
    _plot_pca_sensitivity(pca_sens, n_components, figures_dir / "02_pca_sensitivity.png")
    _plot_ae_curves(histories, ae_summary, figures_dir / "03_ae_training_curves.png")
    _plot_recon_by_feature(recon_df, figures_dir / "04_ae_reconstruction_by_feature.png")
    _plot_metric_comparison(summary, figures_dir / "05_baseline_metric_comparison.png")
    _plot_k_sensitivity(k_sens, k_main, figures_dir / "06_k_sensitivity.png")
    _plot_cluster_profiles(profiles, overall_val_churn, figures_dir / "07_cluster_churn_profiles.png")
    _plot_ari_heatmaps(ari_by_method, figures_dir / "08_ari_pairwise_heatmaps.png")

    finished = pd.Timestamp.utcnow()
    metadata = {
        "phase": 2,
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "duration_seconds": float((finished - started).total_seconds()),
        "test_set_used": False,
        "evaluate_on": protocol["evaluate_on"],
        "seeds": seeds,
        "seed_reference": seed_ref,
        "k_primary": k_main,
        "k_candidates": k_candidates,
        "kmeans": km_kwargs,
        "linear_probe": probe_kwargs,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_features": int(X_train.shape[1]),
        "feature_names": feature_names,
        "methods": {
            "B1": {"name": method_names["B1"], "representation_dim": int(X_train.shape[1])},
            "B2": {
                "name": method_names["B2"],
                "representation_dim": int(n_components),
                "pca_n_components": int(n_components),
                "pca_cumulative_variance_pct": explained_pct,
            },
            "B3": {
                "name": method_names["B3"],
                "representation_dim": int(b3_cfg["latent_dim"]),
                "hidden_dims": [int(h) for h in b3_cfg["hidden_dims"]],
                "n_params": int(ae_summary["n_params"].iloc[0]),
                "best_epochs": {str(int(r.seed)): int(r.best_epoch) for r in ae_summary.itertuples()},
                "best_val_mse": {str(int(r.seed)): float(r.best_val_mse) for r in ae_summary.itertuples()},
            },
        },
        "overall_val_churn_pct": overall_val_churn,
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
    }
    with (artifacts_dir / "experiment_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    return {
        "summary": summary,
        "per_seed": per_seed,
        "profiles": profiles,
        "k_sensitivity": k_sens,
        "pca_sensitivity": pca_sens,
        "ae_summary": ae_summary,
        "ae_reconstruction": recon_df,
        "ari_by_method": ari_by_method,
        "pca_metadata": pca_meta,
        "metadata": metadata,
    }
