"""Orkestrasi Fase 1 end-to-end.

Langkah:
1. Unduh/verifikasi dataset mentah (SHA-256).
2. Jalankan split + preprocessing anti-leakage dan simpan artefak.
3. Bangun ulang notebook EDA dari generator.
4. Eksekusi notebook sehingga tabel, gambar, dan output tersimpan di dalamnya.

Contoh:
    python scripts/run_phase1.py
    python scripts/run_phase1.py --force-download
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import nbformat  # noqa: E402
from nbclient import NotebookClient  # noqa: E402

from build_eda_notebook import NOTEBOOK_PATH, build_notebook  # noqa: E402
from src.config import load_config  # noqa: E402
from src.download import download_raw_data  # noqa: E402
from src.preprocessing import run_preprocessing  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan seluruh pipeline Fase 1.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "phase1.yaml"))
    parser.add_argument("--force-download", action="store_true", help="Unduh ulang dataset mentah.")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)

    print("[1/4] Unduh/verifikasi dataset mentah ...")
    raw_info = download_raw_data(cfg, force=args.force_download)
    print(f"      sha256={raw_info['sha256']}")

    print("[2/4] Split + fit preprocessing pada Train + simpan artefak ...")
    metadata = run_preprocessing(cfg)
    print(f"      Train/Val/Test = {metadata['checks']['split_sizes']}")
    print(f"      Dimensi fitur   = {metadata['features']['n_output_dimensions']}")

    print("[3/4] Bangun notebook EDA ...")
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    nbformat.write(notebook, NOTEBOOK_PATH)

    print("[4/4] Eksekusi notebook EDA ...")
    # Baca ulang dari disk agar sumber yang dieksekusi identik dengan file final.
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK_PATH.parent)}},
    )
    client.execute()
    nbformat.write(notebook, NOTEBOOK_PATH)

    print(f"Selesai dalam {time.time() - t0:.1f} detik.")
    print(f"Notebook  : {NOTEBOOK_PATH.relative_to(ROOT)}")
    print(f"Laporan   : {Path(cfg['paths']['reports_dir'])}")
    print(f"Artefak   : {Path(cfg['paths']['processed_dir'])}")


if __name__ == "__main__":
    main()
