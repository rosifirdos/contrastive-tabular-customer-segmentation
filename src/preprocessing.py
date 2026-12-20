"""Pra-pemrosesan data tabular campuran untuk Fase 1.

Prinsip utama:
- Split stratified Train / Validation / Test dilakukan sebelum fit apa pun.
- Imputer, scaler, dan one-hot encoder di-fit HANYA pada data Train.
- Kolom ID/PII dan target tidak pernah masuk ke matriks fitur.
- Preprocessor disimpan sebagai artefak agar split dan transformasi Fase 2-4
  identik dan bebas leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, RobustScaler

from src.config import project_path


# ---------------------------------------------------------------------------
# Validasi skema & split
# ---------------------------------------------------------------------------

def validate_schema(df: pd.DataFrame, cfg: dict[str, Any]) -> None:
    """Pastikan kolom yang dibutuhkan ada dan tidak ada kebocoran kolom."""
    data_cfg = cfg["data"]
    target = data_cfg["target"]
    num = list(data_cfg["numerical_features"])
    cat = list(data_cfg["categorical_features"])
    drop = list(data_cfg["drop_columns"])
    features = num + cat

    missing = [c for c in features + [target] + drop if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom tidak ditemukan pada dataset: {missing}")

    overlap = set(features) & set(drop)
    if overlap:
        raise ValueError(f"Kolom drop_columns tidak boleh menjadi fitur: {sorted(overlap)}")
    if target in features or target in drop:
        raise ValueError("Target tidak boleh menjadi fitur atau termasuk drop_columns.")
    if len(features) != len(set(features)):
        raise ValueError("Ada nama fitur duplikat di numerical_features/categorical_features.")


def make_splits(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Bagi data menjadi Train / Validation / Test secara stratified.

    Ukuran: Train = 1 - val_size - test_size; Validation = val_size;
    Test = test_size. Split pertama memisahkan Train dari (Val + Test),
    split kedua membagi (Val + Test) menjadi Val dan Test.
    """
    validate_schema(df, cfg)

    data_cfg = cfg["data"]
    seed = int(cfg["seed"])
    target = data_cfg["target"]
    features = list(data_cfg["numerical_features"]) + list(data_cfg["categorical_features"])
    val_size = float(data_cfg["val_size"])
    test_size = float(data_cfg["test_size"])
    holdout = val_size + test_size
    if not (0 < holdout < 1) or val_size <= 0 or test_size <= 0:
        raise ValueError("val_size dan test_size harus positif dan totalnya < 1.")

    y = df[target].astype(int)
    indices = np.arange(len(df))

    idx_train, idx_tmp, _, y_tmp = train_test_split(
        indices,
        y,
        test_size=holdout,
        random_state=seed,
        stratify=y,
    )
    idx_val, idx_test, _, _ = train_test_split(
        idx_tmp,
        y_tmp,
        test_size=test_size / holdout,
        random_state=seed,
        stratify=y_tmp,
    )

    cols = features + [target]
    splits: dict[str, pd.DataFrame] = {}
    for name, idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
        part = df.iloc[idx][cols].copy().reset_index(drop=True)
        part.insert(0, "original_index", idx)
        splits[name] = part

    # Sanity checks: disjoint, lengkap, dan tidak ada NaN pada target.
    all_idx = np.concatenate([splits["train"]["original_index"].to_numpy(),
                              splits["val"]["original_index"].to_numpy(),
                              splits["test"]["original_index"].to_numpy()])
    if len(all_idx) != len(df) or len(np.unique(all_idx)) != len(df):
        raise AssertionError("Split tidak disjoint atau tidak mencakup seluruh baris.")
    return splits


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------

def build_preprocessor(cfg: dict[str, Any], n_train: int) -> ColumnTransformer:
    """Bangun ColumnTransformer: numerik (impute + scale), kategorikal (impute + OHE)."""
    pre_cfg = cfg["preprocessing"]
    seed = int(cfg["seed"])
    num = list(cfg["data"]["numerical_features"])
    cat = list(cfg["data"]["categorical_features"])

    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy=pre_cfg["numeric_imputer_strategy"])),
    ]
    transform = pre_cfg["numeric_transform"]
    if transform == "robust":
        numeric_steps.append(
            ("scaler", RobustScaler(quantile_range=(25.0, 75.0), with_centering=True, with_scaling=True))
        )
    elif transform == "quantile_normal":
        n_quantiles = min(int(pre_cfg["quantile_n_quantiles"]), n_train)
        numeric_steps.append(
            (
                "scaler",
                QuantileTransformer(
                    n_quantiles=n_quantiles,
                    output_distribution="normal",
                    subsample=max(n_quantiles, 10_000),
                    random_state=seed,
                ),
            )
        )
    else:
        raise ValueError(f"numeric_transform tidak dikenal: {transform!r}")

    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy=pre_cfg["categorical_imputer_strategy"])),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown=pre_cfg["one_hot_handle_unknown"],
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num),
            ("cat", categorical_pipe, cat),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
        sparse_threshold=0.0,
    )


def _transform(preprocessor: ColumnTransformer, X: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    X_t = preprocessor.transform(X)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    X_t = np.asarray(X_t, dtype=np.float32)
    if X_t.shape[1] != len(feature_names):
        raise AssertionError("Jumlah kolom hasil transformasi tidak sesuai feature_names.")
    if not np.isfinite(X_t).all():
        raise AssertionError("Matriks hasil transformasi mengandung NaN/Inf.")
    return X_t


def _feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return [str(name) for name in preprocessor.get_feature_names_out().tolist()]


def run_preprocessing(cfg: dict[str, Any]) -> dict[str, Any]:
    """Jalankan split + fit preprocessor pada Train + simpan semua artefak."""
    raw_csv = project_path(cfg, cfg["paths"]["raw_csv"])
    processed_dir = project_path(cfg, cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = processed_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_csv)
    splits = make_splits(df, cfg)

    data_cfg = cfg["data"]
    target = data_cfg["target"]
    num = list(data_cfg["numerical_features"])
    cat = list(data_cfg["categorical_features"])
    features = num + cat
    seed = int(cfg["seed"])

    # Simpan split mentah (tanpa ID/PII) untuk reproduksi & audit.
    for name, part in splits.items():
        part.to_csv(splits_dir / f"{name}.csv", index=False)

    X_train_raw = splits["train"][features]
    y_train = splits["train"][target].astype(int).to_numpy()

    preprocessor = build_preprocessor(cfg, n_train=len(X_train_raw))
    # TITIK KRITIS ANTI-LEAKAGE: hanya X_train (tanpa target) yang di-fit.
    preprocessor.fit(X_train_raw)
    feature_names = _feature_names(preprocessor)

    arrays: dict[str, np.ndarray] = {}
    for name in ("train", "val", "test"):
        X_raw = splits[name][features]
        arrays[f"X_{name}"] = _transform(preprocessor, X_raw, feature_names)
        arrays[f"y_{name}"] = splits[name][target].astype(int).to_numpy(dtype=np.int64)
        np.save(processed_dir / f"X_{name}.npy", arrays[f"X_{name}"])
        np.save(processed_dir / f"y_{name}.npy", arrays[f"y_{name}"])

    # Cek anti-leakage eksplisit pada nama fitur.
    forbidden = set(data_cfg["drop_columns"]) | {target}
    leaked = sorted({f.split("_", 1)[0] for f in feature_names} & forbidden)
    if leaked:
        raise AssertionError(f"Kolom terlarang muncul pada fitur hasil transformasi: {leaked}")

    split_summary: dict[str, Any] = {}
    for name in ("train", "val", "test"):
        y_part = arrays[f"y_{name}"]
        split_summary[name] = {
            "n": int(len(y_part)),
            "churn_count": int(y_part.sum()),
            "churn_rate": float(y_part.mean()),
            "share_of_total": float(len(y_part) / len(df)),
        }

    # Statistik ringkas fitur hasil transformasi (train) untuk audit.
    X_train_t = arrays["X_train"]
    transformed_stats = {
        name: {
            "mean": float(X_train_t[:, j].mean()),
            "std": float(X_train_t[:, j].std()),
            "min": float(X_train_t[:, j].min()),
            "max": float(X_train_t[:, j].max()),
        }
        for j, name in enumerate(feature_names)
    }

    metadata: dict[str, Any] = {
        "dataset": {
            "name": data_cfg["dataset_name"],
            "raw_csv": cfg["paths"]["raw_csv"],
            "n_rows": int(len(df)),
            "n_columns": int(df.shape[1]),
            "target": target,
        },
        "features": {
            "input_features": features,
            "dropped_columns": list(data_cfg["drop_columns"]),
            "numerical_features": num,
            "categorical_features": cat,
            "n_input_features": len(features),
            "n_output_dimensions": len(feature_names),
            "output_feature_names": feature_names,
        },
        "split": {
            "seed": seed,
            "val_size": float(data_cfg["val_size"]),
            "test_size": float(data_cfg["test_size"]),
            "stratified_on": target,
            "summary": split_summary,
        },
        "preprocessing": {
            "numeric_imputer": cfg["preprocessing"]["numeric_imputer_strategy"],
            "numeric_transform": cfg["preprocessing"]["numeric_transform"],
            "categorical_imputer": cfg["preprocessing"]["categorical_imputer_strategy"],
            "categorical_encoder": "OneHotEncoder(handle_unknown=ignore, sparse_output=False)",
            "fit_on": "train only (X_train, tanpa target)",
        },
        "transformed_train_stats": transformed_stats,
        "checks": {
            "all_finite": bool(all(np.isfinite(arrays[f"X_{n}"]).all() for n in ("train", "val", "test"))),
            "feature_dtype": "float32",
            "split_sizes": {n: int(len(arrays[f"X_{n}"])) for n in ("train", "val", "test")},
            "target_absent_from_features": bool(target not in feature_names),
            "pii_columns_absent_from_features": bool(
                not any(f.startswith(tuple(data_cfg["drop_columns"])) for f in feature_names)
            ),
        },
    }

    joblib.dump(preprocessor, processed_dir / "preprocessor.joblib")
    with (processed_dir / "feature_names.json").open("w", encoding="utf-8") as fh:
        json.dump(feature_names, fh, indent=2, ensure_ascii=False)
    with (processed_dir / "preprocessing_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    return metadata


def load_processed_splits(
    processed_dir: str | Path,
) -> dict[str, Any]:
    """Muat kembali array dan nama fitur hasil pra-pemrosesan."""
    processed_dir = Path(processed_dir)
    with (processed_dir / "feature_names.json").open("r", encoding="utf-8") as fh:
        feature_names = json.load(fh)
    data: dict[str, Any] = {"feature_names": feature_names}
    for name in ("train", "val", "test"):
        data[f"X_{name}"] = np.load(processed_dir / f"X_{name}.npy")
        data[f"y_{name}"] = np.load(processed_dir / f"y_{name}.npy")
    return data
