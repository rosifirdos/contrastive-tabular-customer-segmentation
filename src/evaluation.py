"""Metrik evaluasi klaster, stabilitas, dan linear probe.

Modul ini dipakai bersama oleh baseline (Fase 2) dan metode contrastive
(Fase 3-4) agar protokol evaluasi identik.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)


def fit_kmeans(
    Z: np.ndarray,
    k: int,
    seed: int,
    n_init: int = 20,
    max_iter: int = 300,
    tol: float = 1e-4,
) -> KMeans:
    """Fit K-Means dengan protokol tetap (Lloyd, k-means++, multi-start)."""
    return KMeans(
        n_clusters=int(k),
        init="k-means++",
        n_init=int(n_init),
        max_iter=int(max_iter),
        tol=float(tol),
        random_state=int(seed),
        algorithm="lloyd",
    ).fit(np.asarray(Z, dtype=np.float64))


def clustering_metrics(Z: np.ndarray, labels: np.ndarray, inertia: float | None = None) -> dict[str, Any]:
    """Silhouette, Davies-Bouldin, ukuran klaster, dan (opsional) inertia."""
    Z = np.asarray(Z, dtype=np.float64)
    labels = np.asarray(labels)
    sizes = np.bincount(labels)
    result: dict[str, Any] = {
        "silhouette": float(silhouette_score(Z, labels)),
        "davies_bouldin": float(davies_bouldin_score(Z, labels)),
        "n_clusters": int(len(sizes)),
        "min_cluster_size": int(sizes.min()),
        "max_cluster_size": int(sizes.max()),
    }
    if inertia is not None:
        result["inertia"] = float(inertia)
    return result


def effective_rank(Z: np.ndarray) -> float:
    """Effective rank (entropy numerik) dari matriks representasi terpusat."""
    Z = np.asarray(Z, dtype=np.float64)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(Zc, compute_uv=False)
    total = singular.sum()
    if total <= 0:
        return 0.0
    p = singular / total
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def pairwise_ari(labels_by_seed: dict[int, np.ndarray]) -> dict[str, Any]:
    """ARI untuk semua pasangan run (seed) yang berbeda.

    Mengembalikan rata-rata, standar deviasi sampel, min, max, dan matriks ARI.
    ARI invarian terhadap permutasi label klaster.
    """
    seeds = sorted(labels_by_seed)
    n = len(seeds)
    matrix = np.ones((n, n), dtype=np.float64)
    values: list[float] = []
    pairs: list[dict[str, Any]] = []
    for i, j in combinations(range(n), 2):
        ari = float(adjusted_rand_score(labels_by_seed[seeds[i]], labels_by_seed[seeds[j]]))
        matrix[i, j] = matrix[j, i] = ari
        values.append(ari)
        pairs.append({"seed_a": seeds[i], "seed_b": seeds[j], "ari": ari})
    arr = np.asarray(values, dtype=np.float64)
    return {
        "seeds": seeds,
        "n_pairs": len(values),
        "mean": float(arr.mean()) if len(arr) else float("nan"),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()) if len(arr) else float("nan"),
        "max": float(arr.max()) if len(arr) else float("nan"),
        "pairwise": pairs,
        "matrix": matrix.tolist(),
    }


def fit_linear_probe(
    Z_train: np.ndarray,
    y_train: np.ndarray,
    Z_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    C: float = 1.0,
    class_weight: str | dict | None = "balanced",
    max_iter: int = 5000,
    solver: str = "lbfgs",
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Logistic Regression pada embedding beku; evaluasi ROC-AUC dan F1."""
    clf = LogisticRegression(
        C=float(C),
        class_weight=class_weight,
        max_iter=int(max_iter),
        solver=solver,
        random_state=int(seed),
    )
    clf.fit(np.asarray(Z_train, dtype=np.float64), np.asarray(y_train).astype(int))
    proba = clf.predict_proba(np.asarray(Z_val, dtype=np.float64))[:, 1]
    pred = (proba >= float(threshold)).astype(int)
    y_val = np.asarray(y_val).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_val, proba)),
        "f1": float(f1_score(y_val, pred, zero_division=0)),
        "precision": float(precision_score(y_val, pred, zero_division=0)),
        "recall": float(recall_score(y_val, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_val, pred)),
        "n_iter": int(clf.n_iter_[0]),
        "threshold": float(threshold),
    }
