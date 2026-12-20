"""Unduh dan verifikasi dataset mentah (Bank Customer Churn Modelling)."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import project_path

RAW_FILENAME = "Churn_Modelling.csv"
KAGGLE_URL = "https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling"
MIRROR_URL = (
    "https://raw.githubusercontent.com/sharmaroshan/"
    "Churn-Modelling-Dataset/master/Churn_Modelling.csv"
)
EXPECTED_SHA256 = "3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_raw_data(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Pastikan file mentah tersedia, cocok dengan SHA-256, lalu tulis metadata."""
    raw_csv = project_path(cfg, cfg["paths"]["raw_csv"])
    raw_meta = project_path(cfg, cfg["paths"]["raw_metadata"])
    raw_csv.parent.mkdir(parents=True, exist_ok=True)

    if force or not raw_csv.exists():
        print(f"Mengunduh dataset dari mirror: {MIRROR_URL}")
        with urllib.request.urlopen(MIRROR_URL, timeout=60) as response:
            raw_csv.write_bytes(response.read())

    actual_sha = sha256_file(raw_csv)
    if actual_sha.lower() != EXPECTED_SHA256.lower():
        raise ValueError(
            "SHA-256 dataset tidak cocok. Hapus file atau jalankan ulang dengan --force. "
            f"Expected={EXPECTED_SHA256}, actual={actual_sha}"
        )

    metadata = {
        "dataset_name": "Bank Customer Churn Modelling",
        "file": cfg["paths"]["raw_csv"],
        "source_kaggle": KAGGLE_URL,
        "download_mirror": MIRROR_URL,
        "license_note": (
            "Dataset publik untuk tujuan edukasi/riset; bukan data nasabah asli. "
            "Kolom identitas (RowNumber, CustomerId, Surname) dibuang sebelum pemodelan."
        ),
        "sha256": actual_sha,
        "size_bytes": raw_csv.stat().st_size,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with raw_meta.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)
    return metadata


if __name__ == "__main__":
    from src.config import load_config

    info = download_raw_data(load_config(), force=False)
    print(json.dumps(info, indent=2, ensure_ascii=False))
