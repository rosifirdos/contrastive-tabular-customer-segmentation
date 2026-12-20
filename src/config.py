"""Utilitas untuk memuat konfigurasi YAML Fase 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path = "configs/phase1.yaml") -> dict[str, Any]:
    """Muat konfigurasi dan tambahkan root proyek yang sudah di-resolve.

    Path di dalam YAML tetap relatif terhadap root proyek. Root ditentukan dari
    lokasi file config (``<root>/configs/phase1.yaml``), bukan dari current
    working directory, agar hasil tidak bergantung pada tempat script dijalankan.
    """
    path = Path(config_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    root = path.parent.parent
    cfg["_config_path"] = str(path)
    cfg["_project_root"] = str(root)
    return cfg


def project_path(cfg: dict[str, Any], relative_path: str | Path) -> Path:
    """Gabungkan root proyek dengan path relatif dari config."""
    return Path(cfg["_project_root"]) / Path(relative_path)
