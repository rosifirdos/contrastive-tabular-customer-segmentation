"""Orkestrasi Fase 3 end-to-end.

Langkah:
1. Jalankan eksperimen M1 (5 konfigurasi x 5 seed) kecuali --skip-experiment.
2. Bangun ulang notebook analisis Fase 3 dari generator.
3. Eksekusi notebook sehingga output tersimpan di dalamnya.

Contoh:
    python scripts/run_phase3.py
    python scripts/run_phase3.py --skip-experiment   # hanya rebuild + eksekusi notebook
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

if os.name == "nt":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import nbformat  # noqa: E402
import pandas as pd  # noqa: E402
from nbclient import NotebookClient  # noqa: E402

from build_phase3_notebook import NOTEBOOK_PATH, build_notebook  # noqa: E402
from src.config import load_config  # noqa: E402
from src.contrastive_experiment import run_phase3_experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan pipeline Fase 3 (M1 contrastive encoder).")
    parser.add_argument("--config", default=str(ROOT / "configs" / "phase3.yaml"))
    parser.add_argument(
        "--skip-experiment",
        action="store_true",
        help="Jangan jalankan ulang eksperimen; hanya bangun & eksekusi notebook dari artefak yang ada.",
    )
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_config(args.config)

    if args.skip_experiment:
        print("[1/3] Eksperimen dilewati (--skip-experiment).")
    else:
        print("[1/3] Menjalankan eksperimen M1 (5 konfigurasi x 5 seed) ...")
        result = run_phase3_experiment(cfg)
        pd.set_option("display.width", 240)
        pd.set_option("display.max_columns", 40)
        cols = [
            "config_id", "p", "tau", "silhouette_mean", "silhouette_std",
            "davies_bouldin_mean", "ari_mean", "probe_roc_auc_mean", "probe_f1_mean",
        ]
        print(result["summary"][cols].round(4).to_string(index=False))
        print("Acceptance:", result["metadata"]["acceptance"]["passed_configs"])

    print("[2/3] Membangun notebook Fase 3 ...")
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    nbformat.write(notebook, NOTEBOOK_PATH)

    print("[3/3] Mengeksekusi notebook Fase 3 ...")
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
    print(f"Notebook : {NOTEBOOK_PATH.relative_to(ROOT)}")
    print(f"Laporan  : {Path(cfg['paths']['reports_dir'])}")
    print(f"Artefak  : {Path(cfg['paths']['artifacts_dir'])}")


if __name__ == "__main__":
    main()
