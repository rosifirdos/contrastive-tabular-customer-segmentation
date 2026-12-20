"""Eksperimen Fase 3: M1 Contrastive Encoder (SCARF + NT-Xent) + K-Means + ablasi.

Protokol:
- Semua konfigurasi M1 dilatih self-supervised pada X_train saja (tanpa label/Val).
- 5 seed yang sama dengan Fase 2; setiap seed melatih ulang encoder lalu K-Means.
- Metrik geometri & stabilitas (ARI pairwise antar-seed) pada Train; linear probe
  dan profil risiko pada Validation. Test tidak dimuat/dipakai di Fase 3.
- Konfigurasi utama ditetapkan a priori (p=0.4, tau=0.2); ablasi satu faktor:
  p in {0.2,0.4,0.6} pada tau=0.2 dan tau in {0.1,0.2,0.5} pada p=0.4.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from src.config import project_path  # noqa: E402
from src.contrastive import (  # noqa: E402
    ContrastiveEncoder,
    build_feature_groups,
    encode_representation,
    nt_xent_loss,
    parameter_breakdown,
    scarf_augment,
    train_contrastive_encoder,
    validate_onehot_groups,
)
from src.evaluation import (  # noqa: E402
    clustering_metrics,
    effective_rank,
    fit_kmeans,
    fit_linear_probe,
    pairwise_ari,
)
from src.preprocessing import load_processed_splits  # noqa: E402

BASELINES = ["B1", "B2", "B3"]
BASE_COLORS = {"B1": "#4C78A8", "B2": "#54A24B", "B3": "#F58518"}
M1_MAIN_COLOR = "#7A5195"
M1_COLORS = {
    "M1_p02_t02": "#9C755F",
    "M1_p04_t01": "#E45756",
    "M1_p04_t02": M1_MAIN_COLOR,
    "M1_p04_t05": "#F2A541",
    "M1_p06_t02": "#5B8C5A",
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


def _std(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _save_fig(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Visualisasi
# ---------------------------------------------------------------------------
def _plot_training_loss(
    history: pd.DataFrame,
    configs: list[dict[str, Any]],
    p_main: float,
    tau_main: float,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), sharey=False)
    panels = [
        (
            axes[0],
            sorted([c for c in configs if abs(float(c["tau"]) - tau_main) < 1e-12], key=lambda c: float(c["p"])),
            "p",
            f"Ablasi p (tau={tau_main:g})",
        ),
        (
            axes[1],
            sorted([c for c in configs if abs(float(c["p"]) - p_main) < 1e-12], key=lambda c: float(c["tau"])),
            "tau",
            f"Ablasi tau (p={p_main:g})",
        ),
    ]
    for ax, subset, key, title in panels:
        for c in subset:
            cid = c["id"]
            sub = history[history["config_id"] == cid]
            grp = sub.groupby("epoch")["train_loss"]
            mean = grp.mean()
            std = grp.std(ddof=1).fillna(0.0)
            color = M1_COLORS.get(cid, "#333333")
            is_main = cid == configs[0]["id"]
            label = f"{key}={float(c[key]):g}" + (" (utama)" if is_main else "")
            ax.plot(mean.index, mean.values, lw=2.6 if is_main else 1.8, color=color, label=label, zorder=4 if is_main else 3)
            ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.10, linewidth=0)
        ax.set_title(f"Kurva loss NT-Xent - {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Train loss (mean ± std 5 seed)")
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_ablation(
    summary: pd.DataFrame,
    configs: list[dict[str, Any]],
    main_config_id: str,
    varied_key: str,
    fixed_key: str,
    fixed_value: float,
    path: Path,
) -> None:
    subset = sorted(
        [c for c in configs if abs(float(c[fixed_key]) - fixed_value) < 1e-12],
        key=lambda c: float(c[varied_key]),
    )
    ids = [c["id"] for c in subset]
    sub = summary.set_index("config_id").loc[ids].reset_index()
    x = np.arange(len(sub))
    main_pos = ids.index(main_config_id) if main_config_id in ids else None

    metrics = [
        ("silhouette_mean", "silhouette_std", "Silhouette (Train, naik lebih baik)"),
        ("davies_bouldin_mean", "davies_bouldin_std", "Davies-Bouldin (Train, turun lebih baik)"),
        ("ari_mean", "ari_std", "ARI antar-seed (naik lebih baik)"),
        ("probe_roc_auc_mean", "probe_roc_auc_std", "Linear probe ROC-AUC (Val)"),
        ("probe_f1_mean", "probe_f1_std", "Linear probe F1 (Val)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(21.0, 4.3))
    xs = [float(c[varied_key]) for c in subset]
    for ax, (mcol, scol, title) in zip(axes, metrics):
        means = sub[mcol].to_numpy(dtype=float)
        stds = sub[scol].to_numpy(dtype=float)
        ax.errorbar(x, means, yerr=stds, marker="o", capsize=4, lw=2, ms=7, color=M1_MAIN_COLOR)
        for xi, ci in zip(x, ids):
            if ci == main_config_id:
                ax.scatter([xi], [means[list(ids).index(ci)]], s=120, facecolor="none", edgecolor="#E45756", linewidth=1.8, zorder=5)
        if main_pos is not None:
            ax.axvline(main_pos, color="#E45756", ls="--", lw=1.1, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in xs])
        ax.set_xlabel(varied_key)
        ax.set_title(title, fontsize=10.5)
        pad = (max(means + stds) - min(means - stds)) * 0.18 + 1e-4
        if mcol == "ari_mean":
            ax.set_ylim(0.0, 1.05)
        elif mcol in ("probe_roc_auc_mean", "probe_f1_mean"):
            lo = max(0.0, float(np.min(means - stds)) - max(0.015, pad * 0.6))
            hi = min(1.0, float(np.max(means + stds)) + max(0.015, pad * 0.6))
            ax.set_ylim(lo, hi)
        else:
            ax.set_ylim(max(0.0, float(np.min(means - stds)) - pad), float(np.max(means + stds)) + pad)
    fig.suptitle(f"Ablasi {varied_key} pada {fixed_key}={fixed_value:g} — mean ± std 5 seed", fontsize=13.5, y=1.02)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_baseline_vs_main(
    comparison: pd.DataFrame,
    main_config_id: str,
    main_label: str,
    path: Path,
) -> None:
    ids = ["B1", "B2", "B3", main_config_id]
    sub = comparison.set_index("method_id").loc[ids].reset_index()
    labels = ["B1\nRaw+KMeans", "B2\nPCA+KMeans", "B3\nAE+KMeans", "M1 utama\n" + main_label.replace("M1 ", "")]
    colors = [BASE_COLORS["B1"], BASE_COLORS["B2"], BASE_COLORS["B3"], M1_MAIN_COLOR]

    metrics = [
        ("silhouette_mean", "silhouette_std", "Silhouette (Train, naik)", "Silhouette"),
        ("davies_bouldin_mean", "davies_bouldin_std", "Davies-Bouldin (Train, turun)", "Davies-Bouldin"),
        ("ari_mean", "ari_std", "ARI antar-seed (naik)", "ARI"),
        ("probe_roc_auc_mean", "probe_roc_auc_std", "ROC-AUC linear probe (Val, naik)", "ROC-AUC"),
        ("probe_f1_mean", "probe_f1_std", "F1 linear probe (Val, naik)", "F1"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(21.0, 4.5))
    x = np.arange(len(sub))
    for ax, (mcol, scol, title, ylabel) in zip(axes, metrics):
        vals = sub[mcol].to_numpy(dtype=float)
        errs = sub[scol].to_numpy(dtype=float)
        bars = ax.bar(x, vals, yerr=errs, capsize=4, color=colors, alpha=0.92)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=5, fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel(ylabel)
        if mcol == "ari_mean":
            ax.set_ylim(0, 1.12)
        elif mcol in ("probe_roc_auc_mean", "probe_f1_mean"):
            ax.set_ylim(0, 1.0)
        else:
            ax.set_ylim(0, max(vals + errs) * 1.25 + 0.02)
    fig.suptitle("M1 utama (p=0.4, tau=0.2) vs baseline B1/B2/B3 — k=5", fontsize=13.5, y=1.02)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_embedding_health(
    per_seed: pd.DataFrame,
    configs: list[dict[str, Any]],
    ordered_ids: list[str],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.6))
    rng = np.random.default_rng(123)
    for ax, metric, title, ylabel in [
        (axes[0], "min_dim_std", "Stabilitas dimensi: std minimum embedding (Train)", "min std dimensi (per seed)"),
        (axes[1], "effective_rank", "Pemanfaatan ruang: effective rank (Train)", "effective rank (64D)"),
    ]:
        for i, cid in enumerate(ordered_ids):
            sub = per_seed[per_seed["config_id"] == cid]
            vals = sub[metric].to_numpy(dtype=float)
            color = M1_COLORS.get(cid, M1_MAIN_COLOR)
            ax.scatter(i + rng.uniform(-0.12, 0.12, size=len(vals)), vals, s=42, color=color, alpha=0.85, zorder=4)
            mean = float(vals.mean())
            std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            ax.errorbar(i, mean, yerr=std, fmt="D", ms=6, color="#222222", capsize=4, zorder=5)
        ax.set_xticks(np.arange(len(ordered_ids)))
        ax.set_xticklabels([cid.replace("_", "\n", 1) for cid in ordered_ids], fontsize=8.2)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_cluster_profiles(
    baseline_profiles: pd.DataFrame,
    m1_profiles: pd.DataFrame,
    main_config_id: str,
    main_label: str,
    overall_val_churn: float,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(19.5, 4.6), sharey=True)
    panels = []
    for mid in BASELINES:
        sub = baseline_profiles[baseline_profiles["method_id"] == mid].sort_values("risk_order")
        panels.append((axes[len(panels)], sub, f"{mid} — baseline", BASE_COLORS[mid]))
    sub_m1 = m1_profiles[m1_profiles["config_id"] == main_config_id].sort_values("risk_order")
    panels.append((axes[len(panels)], sub_m1, f"M1 utama — {main_label}", M1_MAIN_COLOR))

    for ax, sub, title, color in panels:
        x = np.arange(1, len(sub) + 1)
        bars = ax.bar(x, sub["churn_rate_val_pct"], color=color, alpha=0.9)
        ax.axhline(overall_val_churn, color="#E45756", ls="--", lw=1.2, label=f"Rata-rata Val ({overall_val_churn:.1f}%)")
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in sub["churn_rate_val_pct"]], padding=3, fontsize=8.5)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Klaster (urut churn Validation)")
        ax.set_xticks(x)
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("Churn rate Validation (%)")
    fig.suptitle("Profil risiko per klaster (k=5, seed 42, Validation): baseline vs M1 utama", fontsize=13.5, y=1.02)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_k_sensitivity(
    k_main: pd.DataFrame,
    k_b1: pd.DataFrame,
    k_primary: int,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.5))
    specs = [
        ("silhouette_train", "Silhouette vs k (Train, seed 42)", "Silhouette (naik lebih baik)"),
        ("davies_bouldin_train", "Davies-Bouldin vs k (Train, seed 42)", "Davies-Bouldin (turun lebih baik)"),
        ("ari_mean", "ARI pairwise antar 5 seed vs k", "ARI rata-rata"),
    ]
    for ax, (col, title, ylabel) in zip(axes, specs):
        ax.plot(
            k_main["k"], k_main[col], marker="o", color=M1_MAIN_COLOR, lw=2.2, label="M1 utama (p=0.4, tau=0.2)"
        )
        ax.fill_between(
            k_main["k"],
            k_main[col] - (k_main["ari_std"] if col == "ari_mean" else 0.0),
            k_main[col] + (k_main["ari_std"] if col == "ari_mean" else 0.0),
            color=M1_MAIN_COLOR,
            alpha=0.10,
            linewidth=0,
        )
        ax.plot(k_b1["k"], k_b1[col], marker="s", color="#7F7F7F", ls=":", lw=1.7, label="B1 — fitur ter-scale")
        ax.axvline(k_primary, color="#E45756", ls="--", lw=1.1, label=f"k utama = {k_primary}")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Jumlah klaster k")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(k_main["k"].astype(int).unique()))
        if col == "ari_mean":
            ax.set_ylim(0.0, 1.05)
        ax.legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_probe_roc(
    baseline_dir: Path,
    artifacts_dir: Path,
    main_config_id: str,
    seeds: list[int],
    seed_ref: int,
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    probe_kwargs: dict[str, Any],
    main_label: str,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    datasets = [
        ("B1", baseline_dir / "embeddings" / "B1_train.npy", baseline_dir / "embeddings" / "B1_val.npy", "#4C78A8"),
        ("B2", baseline_dir / "embeddings" / "B2_train.npy", baseline_dir / "embeddings" / "B2_val.npy", "#54A24B"),
        ("B3", baseline_dir / "embeddings" / "B3_train.npy", baseline_dir / "embeddings" / "B3_val.npy", "#F58518"),
        (
            f"M1 utama",
            artifacts_dir / "embeddings" / f"M1_{main_config_id}_seed{seed_ref}_train.npy",
            artifacts_dir / "embeddings" / f"M1_{main_config_id}_seed{seed_ref}_val.npy",
            M1_MAIN_COLOR,
        ),
    ]
    for label, tr_path, va_path, color in datasets:
        Ztr = np.load(tr_path).astype(np.float64)
        Zva = np.load(va_path).astype(np.float64)
        clf = LogisticRegression(
            C=float(probe_kwargs["C"]),
            class_weight=probe_kwargs["class_weight"],
            max_iter=int(probe_kwargs["max_iter"]),
            solver=probe_kwargs["solver"],
            random_state=seed_ref,
        )
        clf.fit(Ztr, y_train)
        proba = clf.predict_proba(Zva)[:, 1]
        fpr, tpr, _ = roc_curve(y_val, proba)
        auc = roc_auc_score(y_val, proba)
        lw = 2.6 if label.startswith("M1") else 1.9
        ax.plot(fpr, tpr, lw=lw, color=color, label=f"{label} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="#999999", label="Acak (AUC=0.500)")
    ax.set_title("ROC linear probe pada Validation (seed 42, embedding beku)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.legend(loc="lower right", fontsize=8.6)
    fig.tight_layout()
    _save_fig(fig, path)


def _plot_ari_heatmaps(
    ari_by_config: dict[str, dict[str, Any]],
    ordered_ids: list[str],
    path: Path,
) -> None:
    all_vals = [v for cid in ordered_ids for row in ari_by_config[cid]["matrix"] for v in row]
    vmin = max(0.0, float(np.floor(min(all_vals) * 100) / 100) - 0.01)
    fig, axes = plt.subplots(1, len(ordered_ids), figsize=(4.5 * len(ordered_ids), 4.4))
    if len(ordered_ids) == 1:
        axes = [axes]
    for ax, cid in zip(axes, ordered_ids):
        info = ari_by_config[cid]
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
            annot_kws={"fontsize": 8},
        )
        short = cid.replace("M1_", "").replace("_", " ")
        ax.set_title(f"{short}\nARI mean={info['mean']:.3f}", fontsize=10)
        ax.set_xlabel("seed")
        ax.set_ylabel("seed")
    fig.tight_layout()
    _save_fig(fig, path)


# ---------------------------------------------------------------------------
# Tabel profil klaster
# ---------------------------------------------------------------------------
def _build_profile_rows(
    split_train_raw: pd.DataFrame,
    split_val_raw: pd.DataFrame,
    target: str,
    labels_train: np.ndarray,
    labels_val: np.ndarray,
    k: int,
    base: dict[str, Any],
) -> list[dict[str, Any]]:
    tmp_train = split_train_raw.copy()
    tmp_val = split_val_raw.copy()
    tmp_train["_cluster"] = labels_train
    tmp_val["_cluster"] = labels_val
    rows: list[dict[str, Any]] = []
    for cluster_id in range(k):
        t = tmp_train[tmp_train["_cluster"] == cluster_id]
        v = tmp_val[tmp_val["_cluster"] == cluster_id]
        row: dict[str, Any] = {
            **base,
            "kmeans_cluster": int(cluster_id),
            "n_train": int(len(t)),
            "share_train_pct": float(len(t) / len(tmp_train) * 100.0),
            "n_val": int(len(v)),
            "churn_rate_train_pct": float(t[target].mean() * 100.0),
            "churn_rate_val_pct": float(v[target].mean() * 100.0),
            "mean_NumOfProducts": float(v["NumOfProducts"].mean()),
            "median_NumOfProducts": float(v["NumOfProducts"].median()),
            "share_NumOfProducts_3plus_pct": float((v["NumOfProducts"] >= 3).mean() * 100.0),
            "share_Germany_pct": float((v["Geography"] == "Germany").mean() * 100.0),
            "share_Female_pct": float((v["Gender"] == "Female").mean() * 100.0),
            "share_Inactive_pct": float((v["IsActiveMember"] == 0).mean() * 100.0),
            "share_HasCrCard_pct": float((v["HasCrCard"] == 1).mean() * 100.0),
            "share_BalanceZero_pct": float((v["Balance"] == 0).mean() * 100.0),
        }
        for col in ["Age", "Balance", "CreditScore", "Tenure", "EstimatedSalary"]:
            row[f"median_{col}"] = float(v[col].median())
            row[f"q1_{col}"] = float(v[col].quantile(0.25))
            row[f"q3_{col}"] = float(v[col].quantile(0.75))
            row[f"iqr_{col}"] = float(v[col].quantile(0.75) - v[col].quantile(0.25))
        rows.append(row)
    rows = sorted(rows, key=lambda r: r["churn_rate_val_pct"])
    for rank, r in enumerate(rows, start=1):
        r["risk_order"] = rank
    return rows


# ---------------------------------------------------------------------------
# Eksperimen utama
# ---------------------------------------------------------------------------
def run_phase3_experiment(cfg: dict[str, Any]) -> dict[str, Any]:
    """Jalankan seluruh eksperimen contrastive + ablasi dan tulis artefak."""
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
    phase2_reports_dir = project_path(cfg, cfg["paths"]["phase2_reports_dir"])
    phase2_artifacts_dir = project_path(cfg, cfg["paths"]["phase2_artifacts_dir"])
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"
    emb_dir = artifacts_dir / "embeddings"
    clusters_dir = artifacts_dir / "clusters"
    models_dir = artifacts_dir / "models"
    for d in (tables_dir, figures_dir, emb_dir, clusters_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)
    if not (phase2_artifacts_dir / "embeddings" / "B1_train.npy").exists():
        raise FileNotFoundError("Artefak Fase 2 tidak ditemukan; jalankan Phase 2 lebih dulu.")

    proc = load_processed_splits(processed_dir)
    X_train = np.asarray(proc["X_train"], dtype=np.float64)
    X_val = np.asarray(proc["X_val"], dtype=np.float64)
    y_train = np.asarray(proc["y_train"], dtype=np.int64)
    y_val = np.asarray(proc["y_val"], dtype=np.int64)
    feature_names = list(proc["feature_names"])
    # Catatan: X_test/y_test sengaja TIDAK dimuat di Fase 3.
    if "X_test" in proc:
        del proc["X_test"], proc["y_test"]

    with (processed_dir / "preprocessing_metadata.json").open(encoding="utf-8") as fh:
        prep_meta = json.load(fh)
    numerical_features = list(prep_meta["features"]["numerical_features"])
    categorical_features = list(prep_meta["features"]["categorical_features"])
    groups = build_feature_groups(feature_names, numerical_features, categorical_features)
    if not validate_onehot_groups(X_train, groups):
        raise ValueError("Blok one-hot X_train tidak valid sebelum augmentasi.")
    if not validate_onehot_groups(X_val, groups):
        raise ValueError("Blok one-hot X_val tidak valid.")

    protocol = cfg["protocol"]
    k_main = int(protocol["k_primary"])
    k_candidates = [int(k) for k in protocol.get("k_candidates", [2, 3, 4, 5, 6, 7, 8])]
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

    configs = [dict(c) for c in cfg["configs"]]
    config_by_id = {c["id"]: c for c in configs}
    if len(config_by_id) != len(configs):
        raise ValueError("ID konfigurasi M1 harus unik.")
    main_config_id = str(cfg["method"]["main_config"]) if "main_config" in cfg["method"] else str(cfg["main_config"])
    if main_config_id not in config_by_id:
        raise ValueError(f"main_config {main_config_id!r} tidak ada di configs.")
    main_cfg = config_by_id[main_config_id]
    p_main, tau_main = float(main_cfg["p"]), float(main_cfg["tau"])
    ordered_config_ids = [main_config_id] + [c["id"] for c in configs if c["id"] != main_config_id]
    method_name = str(cfg["method"]["name"])
    encoder_cfg = dict(cfg["encoder"])

    # ------------------------------------------------------------------ Training
    per_seed_rows: list[dict[str, Any]] = []
    labels_store: dict[str, dict[int, dict[str, np.ndarray]]] = {cid: {} for cid in ordered_config_ids}
    training_rows: list[dict[str, Any]] = []
    history_frames: list[pd.DataFrame] = []
    n_params_reference: int | None = None

    for cid in ordered_config_ids:
        c = config_by_id[cid]
        p, tau = float(c["p"]), float(c["tau"])
        for seed in seeds:
            model, history, info = train_contrastive_encoder(
                X_train.astype(np.float32),
                groups,
                encoder_cfg,
                seed=seed,
                p=p,
                tau=tau,
            )
            n_params_reference = int(info["n_params"])
            Z_train = encode_representation(model, X_train.astype(np.float32)).astype(np.float64)
            Z_val = encode_representation(model, X_val.astype(np.float32)).astype(np.float64)

            np.save(emb_dir / f"M1_{cid}_seed{seed}_train.npy", Z_train.astype(np.float32))
            np.save(emb_dir / f"M1_{cid}_seed{seed}_val.npy", Z_val.astype(np.float32))
            torch.save(model.state_dict(), models_dir / f"M1_{cid}_seed{seed}.pt")

            km = fit_kmeans(Z_train, k=k_main, seed=seed, **km_kwargs)
            labels_train = km.labels_.astype(np.int64)
            labels_val = km.predict(Z_val).astype(np.int64)
            labels_store[cid][seed] = {"train": labels_train, "val": labels_val}
            np.save(clusters_dir / f"M1_{cid}_seed{seed}_train.npy", labels_train.astype(np.int16))
            np.save(clusters_dir / f"M1_{cid}_seed{seed}_val.npy", labels_val.astype(np.int16))

            met = clustering_metrics(Z_train, labels_train, inertia=km.inertia_)
            probe = fit_linear_probe(Z_train, y_train, Z_val, y_val, seed=seed, **probe_kwargs)
            stds = Z_train.std(axis=0)
            churn_train = [float(y_train[labels_train == j].mean()) for j in range(k_main)]
            loss_reduction_pct = (
                float((info["initial_loss"] - info["final_loss"]) / info["initial_loss"] * 100.0)
                if info["initial_loss"] > 0
                else 0.0
            )
            per_seed_rows.append(
                {
                    "config_id": cid,
                    "method_id": "M1",
                    "label": str(c["label"]),
                    "role": str(c["role"]),
                    "p": p,
                    "tau": tau,
                    "seed": seed,
                    "k": k_main,
                    "representation_dim": int(Z_train.shape[1]),
                    "projection_dim": int(info["projection_dim"]),
                    "effective_rank": float(effective_rank(Z_train)),
                    "min_dim_std": float(stds.min()),
                    "mean_dim_std": float(stds.mean()),
                    "silhouette_train": met["silhouette"],
                    "davies_bouldin_train": met["davies_bouldin"],
                    "inertia_train": met["inertia"],
                    "min_cluster_size_train": met["min_cluster_size"],
                    "max_cluster_size_train": met["max_cluster_size"],
                    "churn_rate_train_min": float(np.min(churn_train)),
                    "churn_rate_train_max": float(np.max(churn_train)),
                    "probe_roc_auc": probe["roc_auc"],
                    "probe_f1": probe["f1"],
                    "probe_precision": probe["precision"],
                    "probe_recall": probe["recall"],
                    "probe_accuracy": probe["accuracy"],
                    "probe_n_iter": probe["n_iter"],
                    "train_loss_initial": float(info["initial_loss"]),
                    "train_loss_final": float(info["final_loss"]),
                    "train_loss_min": float(info["min_loss"]),
                    "train_loss_reduction_pct": loss_reduction_pct,
                    "train_duration_seconds": float(info["duration_seconds"]),
                }
            )
            training_rows.append(
                {
                    "config_id": cid,
                    "label": str(c["label"]),
                    "role": str(c["role"]),
                    "p": p,
                    "tau": tau,
                    "seed": seed,
                    "epochs": int(info["epochs"]),
                    "batch_size": int(info["batch_size"]),
                    "learning_rate": float(info["learning_rate"]),
                    "weight_decay": float(info["weight_decay"]),
                    "torch_threads": int(info["torch_threads"]),
                    "n_params": int(info["n_params"]),
                    "encoder_params": int(info["encoder_params"]),
                    "projection_params": int(info["projection_params"]),
                    "initial_loss": float(info["initial_loss"]),
                    "final_loss": float(info["final_loss"]),
                    "min_loss": float(info["min_loss"]),
                    "loss_reduction_pct": loss_reduction_pct,
                    "final_learning_rate": float(info["final_learning_rate"]),
                    "duration_seconds": float(info["duration_seconds"]),
                }
            )
            hist = history.copy()
            hist.insert(0, "seed", seed)
            hist.insert(0, "tau", tau)
            hist.insert(0, "p", p)
            hist.insert(0, "config_id", cid)
            history_frames.append(hist)
            print(
                f"  [{cid}] seed {seed}: loss {info['initial_loss']:.3f}->{info['final_loss']:.3f} "
                f"({info['duration_seconds']:.1f}s) | sil {met['silhouette']:.4f} dbi {met['davies_bouldin']:.4f} "
                f"| AUC {probe['roc_auc']:.4f} F1 {probe['f1']:.4f}"
            )

    training_history = pd.concat(history_frames, ignore_index=True)
    training_history.to_csv(tables_dir / "training_history.csv", index=False)
    training_summary = pd.DataFrame(training_rows)
    training_summary["config_id"] = pd.Categorical(
        training_summary["config_id"], categories=ordered_config_ids, ordered=True
    )
    training_summary = training_summary.sort_values(["config_id", "seed"]).reset_index(drop=True)
    training_summary["config_id"] = training_summary["config_id"].astype(str)
    training_summary.to_csv(tables_dir / "training_summary.csv", index=False)

    # ------------------------------------------------------------------ ARI
    ari_by_config: dict[str, dict[str, Any]] = {}
    for cid in ordered_config_ids:
        ari = pairwise_ari({s: labels_store[cid][s]["train"] for s in seeds})
        ari_by_config[cid] = ari
        mat = pd.DataFrame(ari["matrix"], index=ari["seeds"], columns=ari["seeds"])
        mat.index.name = "seed"
        mat.to_csv(tables_dir / f"ari_pairwise_{cid}.csv")
        pd.DataFrame(ari["pairwise"]).to_csv(tables_dir / f"ari_pairs_{cid}.csv", index=False)

    # ------------------------------------------------------------------ Profil
    split_train_raw = pd.read_csv(processed_dir / "splits" / "train.csv")
    split_val_raw = pd.read_csv(processed_dir / "splits" / "val.csv")
    target = str(cfg["data"]["target"])
    overall_val_churn = float(y_val.mean() * 100.0)
    profile_rows: list[dict[str, Any]] = []
    for cid in ordered_config_ids:
        c = config_by_id[cid]
        profile_rows.extend(
            _build_profile_rows(
                split_train_raw,
                split_val_raw,
                target,
                labels_store[cid][seed_ref]["train"],
                labels_store[cid][seed_ref]["val"],
                k_main,
                {"config_id": cid, "method_id": "M1", "label": str(c["label"]), "role": str(c["role"]), "p": float(c["p"]), "tau": float(c["tau"])},
            )
        )
    profiles = pd.DataFrame(profile_rows)
    profiles["config_id"] = pd.Categorical(profiles["config_id"], categories=ordered_config_ids, ordered=True)
    profiles = profiles.sort_values(["config_id", "risk_order"]).reset_index(drop=True)
    profiles["config_id"] = profiles["config_id"].astype(str)
    profiles.to_csv(tables_dir / "cluster_profiles.csv", index=False)

    # ------------------------------------------------------------------ Ringkasan
    per_seed = pd.DataFrame(per_seed_rows)
    per_seed["config_id"] = pd.Categorical(per_seed["config_id"], categories=ordered_config_ids, ordered=True)
    per_seed = per_seed.sort_values(["config_id", "seed"]).reset_index(drop=True)
    per_seed["config_id"] = per_seed["config_id"].astype(str)
    per_seed.to_csv(tables_dir / "contrastive_per_seed.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    for cid in ordered_config_ids:
        c = config_by_id[cid]
        sub = per_seed[per_seed["config_id"] == cid]
        tsub = training_summary[training_summary["config_id"] == cid]
        val_labels_ref = labels_store[cid][seed_ref]["val"]
        churn_val = [float(y_val[val_labels_ref == j].mean()) for j in range(k_main)]
        summary_rows.append(
            {
                "config_id": cid,
                "method_id": "M1",
                "label": str(c["label"]),
                "role": str(c["role"]),
                "p": float(c["p"]),
                "tau": float(c["tau"]),
                "representation_dim": int(sub["representation_dim"].iloc[0]),
                "projection_dim": int(sub["projection_dim"].iloc[0]),
                "k": k_main,
                "silhouette_mean": _mean(sub["silhouette_train"].tolist()),
                "silhouette_std": _std(sub["silhouette_train"].tolist()),
                "davies_bouldin_mean": _mean(sub["davies_bouldin_train"].tolist()),
                "davies_bouldin_std": _std(sub["davies_bouldin_train"].tolist()),
                "ari_mean": ari_by_config[cid]["mean"],
                "ari_std": ari_by_config[cid]["std"],
                "ari_min": ari_by_config[cid]["min"],
                "ari_max": ari_by_config[cid]["max"],
                "probe_roc_auc_mean": _mean(sub["probe_roc_auc"].tolist()),
                "probe_roc_auc_std": _std(sub["probe_roc_auc"].tolist()),
                "probe_f1_mean": _mean(sub["probe_f1"].tolist()),
                "probe_f1_std": _std(sub["probe_f1"].tolist()),
                "probe_precision_mean": _mean(sub["probe_precision"].tolist()),
                "probe_recall_mean": _mean(sub["probe_recall"].tolist()),
                "effective_rank_mean": _mean(sub["effective_rank"].tolist()),
                "effective_rank_std": _std(sub["effective_rank"].tolist()),
                "min_dim_std_mean": _mean(sub["min_dim_std"].tolist()),
                "min_dim_std_min": float(sub["min_dim_std"].min()),
                "min_dim_std_max": float(sub["min_dim_std"].max()),
                "n_params": int(tsub["n_params"].iloc[0]),
                "train_duration_mean_seconds": _mean(tsub["duration_seconds"].tolist()),
                "train_duration_total_seconds": float(tsub["duration_seconds"].sum()),
                "train_loss_initial_mean": _mean(sub["train_loss_initial"].tolist()),
                "train_loss_final_mean": _mean(sub["train_loss_final"].tolist()),
                "train_loss_reduction_mean_pct": _mean(sub["train_loss_reduction_pct"].tolist()),
                "val_churn_rate_min_pct": float(np.min(churn_val) * 100.0),
                "val_churn_rate_max_pct": float(np.max(churn_val) * 100.0),
                "val_churn_rate_gap_pct": float((np.max(churn_val) - np.min(churn_val)) * 100.0),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["config_id"] = pd.Categorical(summary["config_id"], categories=ordered_config_ids, ordered=True)
    summary = summary.sort_values("config_id").reset_index(drop=True)
    summary["config_id"] = summary["config_id"].astype(str)
    summary.to_csv(tables_dir / "contrastive_summary.csv", index=False)

    # Tabel ablasi satu faktor
    ablation_p = summary[(summary["tau"] == tau_main) & (summary["p"].isin([0.2, 0.4, 0.6]))].sort_values("p")
    ablation_p = ablation_p[
        [
            "config_id", "label", "role", "p", "tau", "silhouette_mean", "silhouette_std",
            "davies_bouldin_mean", "davies_bouldin_std", "ari_mean", "ari_std",
            "probe_roc_auc_mean", "probe_roc_auc_std", "probe_f1_mean", "probe_f1_std",
        ]
    ].reset_index(drop=True)
    ablation_p.to_csv(tables_dir / "ablation_p.csv", index=False)
    ablation_tau = summary[(summary["p"] == p_main) & (summary["tau"].isin([0.1, 0.2, 0.5]))].sort_values("tau")
    ablation_tau = ablation_tau[
        [
            "config_id", "label", "role", "p", "tau", "silhouette_mean", "silhouette_std",
            "davies_bouldin_mean", "davies_bouldin_std", "ari_mean", "ari_std",
            "probe_roc_auc_mean", "probe_roc_auc_std", "probe_f1_mean", "probe_f1_std",
        ]
    ].reset_index(drop=True)
    ablation_tau.to_csv(tables_dir / "ablation_tau.csv", index=False)

    # ------------------------------------------------------------------ Perbandingan baseline
    baseline_summary = pd.read_csv(phase2_reports_dir / "tables" / "baseline_summary.csv")
    baseline_summary["method_id"] = baseline_summary["method_id"].astype(str)
    baseline_summary = baseline_summary.set_index("method_id").loc[BASELINES].reset_index()
    comparison_rows: list[dict[str, Any]] = []
    for _, r in baseline_summary.iterrows():
        comparison_rows.append(
            {
                "family": "Baseline",
                "method_id": str(r["method_id"]),
                "label": str(r["method"]),
                "role": "baseline",
                "p": np.nan,
                "tau": np.nan,
                "representation_dim": int(r["representation_dim"]),
                "k": int(r["k"]),
                "silhouette_mean": float(r["silhouette_mean"]),
                "silhouette_std": float(r["silhouette_std"]),
                "davies_bouldin_mean": float(r["davies_bouldin_mean"]),
                "davies_bouldin_std": float(r["davies_bouldin_std"]),
                "ari_mean": float(r["ari_mean"]),
                "ari_std": float(r["ari_std"]),
                "probe_roc_auc_mean": float(r["probe_roc_auc_mean"]),
                "probe_roc_auc_std": float(r["probe_roc_auc_std"]),
                "probe_f1_mean": float(r["probe_f1_mean"]),
                "probe_f1_std": float(r["probe_f1_std"]),
                "effective_rank_mean": float(r["effective_rank_mean"]),
                "val_churn_rate_gap_pct": float(r["val_churn_rate_gap_pct"]),
            }
        )
    for _, r in summary.iterrows():
        comparison_rows.append(
            {
                "family": "Contrastive",
                "method_id": str(r["config_id"]),
                "label": str(r["label"]),
                "role": str(r["role"]),
                "p": float(r["p"]),
                "tau": float(r["tau"]),
                "representation_dim": int(r["representation_dim"]),
                "k": int(r["k"]),
                "silhouette_mean": float(r["silhouette_mean"]),
                "silhouette_std": float(r["silhouette_std"]),
                "davies_bouldin_mean": float(r["davies_bouldin_mean"]),
                "davies_bouldin_std": float(r["davies_bouldin_std"]),
                "ari_mean": float(r["ari_mean"]),
                "ari_std": float(r["ari_std"]),
                "probe_roc_auc_mean": float(r["probe_roc_auc_mean"]),
                "probe_roc_auc_std": float(r["probe_roc_auc_std"]),
                "probe_f1_mean": float(r["probe_f1_mean"]),
                "probe_f1_std": float(r["probe_f1_std"]),
                "effective_rank_mean": float(r["effective_rank_mean"]),
                "val_churn_rate_gap_pct": float(r["val_churn_rate_gap_pct"]),
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(tables_dir / "baseline_vs_m1.csv", index=False)

    # ------------------------------------------------------------------ Acceptance
    base = baseline_summary.set_index("method_id")
    b1_auc, b1_f1, b1_ari = float(base.loc["B1", "probe_roc_auc_mean"]), float(base.loc["B1", "probe_f1_mean"]), float(base.loc["B1", "ari_mean"])
    b2_auc, b2_f1, b2_ari = float(base.loc["B2", "probe_roc_auc_mean"]), float(base.loc["B2", "probe_f1_mean"]), float(base.loc["B2", "ari_mean"])
    acc_rows: list[dict[str, Any]] = []
    for _, r in summary.iterrows():
        cid = str(r["config_id"])
        sub = per_seed[per_seed["config_id"] == cid]
        auc, f1, ari = float(r["probe_roc_auc_mean"]), float(r["probe_f1_mean"]), float(r["ari_mean"])
        auc_gt_b1, auc_gt_b2 = auc > b1_auc, auc > b2_auc
        f1_gt_b1, f1_gt_b2 = f1 > b1_f1, f1 > b2_f1
        downstream_any = (auc_gt_b1 and auc_gt_b2) or (f1_gt_b1 and f1_gt_b2)
        downstream_both = auc_gt_b1 and auc_gt_b2 and f1_gt_b1 and f1_gt_b2
        stability = ari > max(b1_ari, b2_ari)
        acc_rows.append(
            {
                "config_id": cid,
                "label": str(r["label"]),
                "role": str(r["role"]),
                "p": float(r["p"]),
                "tau": float(r["tau"]),
                "probe_roc_auc_mean": auc,
                "probe_f1_mean": f1,
                "ari_mean": ari,
                "delta_roc_auc_vs_B1": auc - b1_auc,
                "delta_f1_vs_B1": f1 - b1_f1,
                "delta_ari_vs_B2": ari - b2_ari,
                "roc_auc_gt_B1": bool(auc_gt_b1),
                "roc_auc_gt_B2": bool(auc_gt_b2),
                "f1_gt_B1": bool(f1_gt_b1),
                "f1_gt_B2": bool(f1_gt_b2),
                "downstream_any_beats_b1_b2": bool(downstream_any),
                "downstream_both_beats_b1_b2": bool(downstream_both),
                "stability_beats_b1_b2": bool(stability),
                "acceptance_pass": bool(downstream_any or stability),
                "n_seeds_auc_gt_B1": int((sub["probe_roc_auc"].to_numpy() > b1_auc).sum()),
                "n_seeds_f1_gt_B1": int((sub["probe_f1"].to_numpy() > b1_f1).sum()),
                "n_seeds_auc_gt_B2": int((sub["probe_roc_auc"].to_numpy() > b2_auc).sum()),
                "n_seeds_f1_gt_B2": int((sub["probe_f1"].to_numpy() > b2_f1).sum()),
            }
        )
    acceptance = pd.DataFrame(acc_rows)
    acceptance["config_id"] = pd.Categorical(acceptance["config_id"], categories=ordered_config_ids, ordered=True)
    acceptance = acceptance.sort_values("config_id").reset_index(drop=True)
    acceptance["config_id"] = acceptance["config_id"].astype(str)
    acceptance.to_csv(tables_dir / "acceptance_summary.csv", index=False)

    # ------------------------------------------------------------------ Sensitivitas k (konfigurasi utama)
    main_emb_train = {
        s: np.load(emb_dir / f"M1_{main_config_id}_seed{s}_train.npy").astype(np.float64) for s in seeds
    }
    k_rows: list[dict[str, Any]] = []
    for k in k_candidates:
        km_ref = fit_kmeans(main_emb_train[seed_ref], k=k, seed=seed_ref, **km_kwargs)
        met = clustering_metrics(main_emb_train[seed_ref], km_ref.labels_, inertia=km_ref.inertia_)
        labels_k = {s: fit_kmeans(main_emb_train[s], k=k, seed=s, **km_kwargs).labels_ for s in seeds}
        ari_k = pairwise_ari(labels_k)
        k_rows.append(
            {
                "method_id": "M1_main",
                "config_id": main_config_id,
                "k": k,
                "silhouette_train": met["silhouette"],
                "davies_bouldin_train": met["davies_bouldin"],
                "ari_mean": ari_k["mean"],
                "ari_std": ari_k["std"],
                "ari_min": ari_k["min"],
                "ari_max": ari_k["max"],
            }
        )
    k_sensitivity = pd.DataFrame(k_rows)
    k_sensitivity.to_csv(tables_dir / "k_sensitivity_main.csv", index=False)

    # ------------------------------------------------------------------ Gambar
    _plot_training_loss(
        training_history, [config_by_id[cid] for cid in ordered_config_ids], p_main, tau_main,
        figures_dir / "01_training_loss_curves.png",
    )
    _plot_ablation(
        summary, configs, main_config_id, "p", "tau", tau_main, figures_dir / "02_ablation_p.png"
    )
    _plot_ablation(
        summary, configs, main_config_id, "tau", "p", p_main, figures_dir / "03_ablation_tau.png"
    )
    _plot_baseline_vs_main(
        comparison, main_config_id, str(main_cfg["label"]), figures_dir / "04_baseline_vs_m1.png"
    )
    _plot_embedding_health(
        per_seed, configs, ordered_config_ids, figures_dir / "05_embedding_health.png"
    )
    baseline_profiles_path = phase2_reports_dir / "tables" / "cluster_profiles.csv"
    baseline_profiles = pd.read_csv(baseline_profiles_path)
    _plot_cluster_profiles(
        baseline_profiles, profiles, main_config_id, str(main_cfg["label"]), overall_val_churn,
        figures_dir / "06_cluster_profiles.png",
    )
    phase2_ksens = pd.read_csv(phase2_reports_dir / "tables" / "k_sensitivity.csv")
    _plot_k_sensitivity(
        k_sensitivity, phase2_ksens[phase2_ksens["method_id"] == "B1"].sort_values("k"), k_main,
        figures_dir / "07_k_sensitivity_main.png",
    )
    _plot_probe_roc(
        phase2_artifacts_dir, artifacts_dir, main_config_id, seeds, seed_ref, X_train, X_val, y_train, y_val,
        probe_kwargs, str(main_cfg["label"]), figures_dir / "08_probe_roc_curves.png",
    )
    _plot_ari_heatmaps(ari_by_config, ordered_config_ids, figures_dir / "09_ari_pairwise_heatmaps.png")

    # ------------------------------------------------------------------ Metadata
    passed = acceptance[acceptance["acceptance_pass"]]["config_id"].tolist()
    passed_both = acceptance[acceptance["downstream_both_beats_b1_b2"]]["config_id"].tolist()
    best_auc_id = str(summary.loc[summary["probe_roc_auc_mean"].idxmax(), "config_id"])
    best_f1_id = str(summary.loc[summary["probe_f1_mean"].idxmax(), "config_id"])
    best_ari_id = str(summary.loc[summary["ari_mean"].idxmax(), "config_id"])
    best_sil_id = str(summary.loc[summary["silhouette_mean"].idxmax(), "config_id"])
    main_acc = acceptance.set_index("config_id").loc[main_config_id].to_dict()
    finished = pd.Timestamp.utcnow()
    metadata = {
        "phase": 3,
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
        "feature_groups": groups,
        "method": {"method_id": "M1", "name": method_name},
        "main_config_id": main_config_id,
        "main_config": {"id": main_config_id, "p": p_main, "tau": tau_main, "label": str(main_cfg["label"])},
        "configs": [
            {"id": str(c["id"]), "p": float(c["p"]), "tau": float(c["tau"]), "role": str(c["role"]), "label": str(c["label"])}
            for c in configs
        ],
        "ordered_config_ids": ordered_config_ids,
        "encoder": {**encoder_cfg, "representation_dim": int(encoder_cfg["hidden_dims"][-1]), "projection_dim": int(encoder_cfg.get("projection_dim", 32)), "n_params": int(n_params_reference)},
        "overall_val_churn_pct": overall_val_churn,
        "acceptance": {
            "definition": (
                "Pass bila rata-rata 5 seed mengalahkan B1 dan B2 pada minimal satu metrik downstream "
                "(ROC-AUC atau F1), ATAU pada stabilitas (ARI > B1 dan B2). "
                "downstream_both_beats_b1_b2 = kedua metrik (ROC-AUC dan F1) mengalahkan B1 dan B2."
            ),
            "baselines": {"B1": {"roc_auc": b1_auc, "f1": b1_f1, "ari": b1_ari}, "B2": {"roc_auc": b2_auc, "f1": b2_f1, "ari": b2_ari}},
            "passed_configs": passed,
            "downstream_both_passed_configs": passed_both,
            "any_config_passed": bool(len(passed) > 0),
            "main_config_passed": bool(main_acc["acceptance_pass"]),
            "main_config_downstream_both": bool(main_acc["downstream_both_beats_b1_b2"]),
            "best_by_roc_auc": best_auc_id,
            "best_by_f1": best_f1_id,
            "best_by_ari": best_ari_id,
            "best_by_silhouette": best_sil_id,
        },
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
        "training_summary": training_summary,
        "training_history": training_history,
        "profiles": profiles,
        "k_sensitivity": k_sensitivity,
        "ari_by_config": ari_by_config,
        "comparison": comparison,
        "acceptance": acceptance,
        "ablation_p": ablation_p,
        "ablation_tau": ablation_tau,
        "metadata": metadata,
    }
