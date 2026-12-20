"""Unduh / verifikasi dataset mentah Fase 1.

Contoh:
    python scripts/download_data.py
    python scripts/download_data.py --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.download import download_raw_data  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Unduh/verifikasi dataset mentah.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "phase1.yaml"))
    parser.add_argument("--force", action="store_true", help="Unduh ulang walau file sudah ada.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    info = download_raw_data(cfg, force=args.force)
    print("Dataset siap:")
    print(f"  file   : {info['file']}")
    print(f"  sha256 : {info['sha256']}")
    print(f"  ukuran : {info['size_bytes']:,} byte")


if __name__ == "__main__":
    main()
