"""Bangun notebook analisis Fase 4 (evaluasi final Test holdout) secara terprogram.

Notebook yang dihasilkan: notebooks/04_evaluation_phase4.ipynb
Runner `scripts/run_phase4.py` menjalankan evaluasi lebih dulu, lalu
membangun dan mengeksekusi notebook ini.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "04_evaluation_phase4.ipynb"


def build_notebook() -> nbf.NotebookNode:
    cells: list[nbf.NotebookNode] = []
    md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))  # noqa: E731
    code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))  # noqa: E731

    # ------------------------------------------------------------------ Judul
    md(
        r"""
# Fase 4 — Evaluasi Final Test Holdout, UMAP, Profil Segmen, dan Failure Modes

Notebook ini merangkum **Fase 4** PRD, yaitu evaluasi final satu kali pada **Test holdout** setelah seluruh model dan hyperparameter dibekukan pada Fase 1–3:

- **Metode primer:** B1 (fitur ter-scale), B2 (PCA 10), B3 (Autoencoder 8D), dan M1 utama `M1_p04_t02` ($p=0,4;\ \tau=0,2$), semuanya dengan K-Means `k = 5` dan 5 seed `[42–46]`.
- **Konfirmasi ablasi:** kelima konfigurasi M1 dari Fase 3 dievaluasi pada Test tanpa tuning tambahan.
- **Metrik:** Silhouette/DBI (Train dan Test), ARI pairwise antar-seed (Train dan Test), linear probe ROC-AUC/F1/precision/recall (fit Train → evaluasi Val dan Test), profil segmen (median/IQR fitur Test + churn Train/Val/Test), analisis nasabah *borderline*, UMAP 2D (fit pada Train), dan HDBSCAN eksploratif.
- **Anti-leakage:** Test dibuka **sekali** di fase ini untuk evaluasi final. **Tidak ada fitting pada Test**: scaler, PCA, encoder B3/M1, K-Means, linear probe, UMAP (fit Train lalu `transform` Val/Test), dan HDBSCAN semuanya di-fit pada Train. Urutan risiko profil ditentukan dari churn **Train**, bukan Test.

> **Catatan penting:** pada Test, keunggulan M1 utama **tereplikasi pada ROC-AUC** (0,8557 vs B1 0,8533; menang 5/5 seed) tetapi **tidak pada F1** (0,5778 vs B1 0,5935; kalah 0/5 seed). Acceptance ketat (ROC-AUC **dan** F1 di atas B1/B2) yang terpenuhi di Validation tidak bereplikasi di Test; acceptance longgar (minimal satu metrik downstream) lulus melalui ROC-AUC. Notebook dan laporan membahas nuansa ini secara eksplisit.
"""
    )

    # ------------------------------------------------------------------ Setup
    md("## 0. Setup & protokol\n\nSemua nilai dibaca dari `configs/phase4.yaml` dan artefak Fase 1–3 yang sudah dibekukan.")
    code(
        r"""
from pathlib import Path
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from IPython.display import Image, display
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import davies_bouldin_score, f1_score, roc_auc_score, silhouette_score

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.preprocessing import load_processed_splits
from src.autoencoder import TabularAutoencoder, encode_latent
from src.contrastive import ContrastiveEncoder, encode_representation
from src.evaluation import clustering_metrics, fit_kmeans

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)

cfg = load_config(ROOT / "configs" / "phase4.yaml")
SEED_REF = int(cfg["seed"])
SEEDS = [int(s) for s in cfg["seeds"]]
K_MAIN = int(cfg["protocol"]["k_primary"])
PROCESSED = ROOT / cfg["paths"]["processed_dir"]
REPORTS = ROOT / cfg["paths"]["reports_dir"]
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"
ARTIFACTS = ROOT / cfg["paths"]["artifacts_dir"]
PHASE2 = ROOT / cfg["paths"]["phase2_artifacts_dir"]
PHASE2_TABLES = ROOT / cfg["paths"]["phase2_reports_dir"] / "tables"
PHASE3 = ROOT / cfg["paths"]["phase3_artifacts_dir"]

proc = load_processed_splits(PROCESSED)
X_train = proc["X_train"].astype(np.float64)
X_val = proc["X_val"].astype(np.float64)
X_test = proc["X_test"].astype(np.float64)
y_train = proc["y_train"].astype(int)
y_val = proc["y_val"].astype(int)
y_test = proc["y_test"].astype(int)
feature_names = list(proc["feature_names"])

with (ARTIFACTS / "experiment_metadata.json").open(encoding="utf-8") as fh:
    meta4 = json.load(fh)
with (PHASE3 / "experiment_metadata.json").open(encoding="utf-8") as fh:
    meta3 = json.load(fh)
with (PHASE2 / "experiment_metadata.json").open(encoding="utf-8") as fh:
    meta2 = json.load(fh)

MAIN_ID = meta4["main_config_id"]
PRIMARY = list(meta4["primary_methods"])
CONFIGS = list(meta3["ordered_config_ids"])
print(f"Train: {X_train.shape} | churn {y_train.mean()*100:.2f}%")
print(f"Val  : {X_val.shape} | churn {y_val.mean()*100:.2f}%")
print(f"Test : {X_test.shape} | churn {y_test.mean()*100:.2f}%  <-- holdout dibuka di Fase 4")
print(f"Metode primer: {PRIMARY} | konfigurasi M1: {CONFIGS}")
print(f"Fase 3 memakai Test? {meta3['test_set_used']} | Fase 4 unlock Test? {meta4['test_unlocked']} | fit_on_test={meta4['fit_on_test']}")
"""
    )
    code(
        r"""
protocol = pd.DataFrame([
    ("Split", "Train 7.000 / Val 1.500 / Test 1.500 (Fase 1); Test dievaluasi sekali sebagai holdout final"),
    ("Klaster utama", f"K-Means Lloyd k-means++, k={K_MAIN}, n_init={meta4['kmeans']['n_init']}, max_iter={meta4['kmeans']['max_iter']}, tol={meta4['kmeans']['tol']}"),
    ("Geometri", "Silhouette (naik) & Davies-Bouldin (turun) pada Train (protokol) dan dicek pada Test; rata-rata 5 seed"),
    ("Stabilitas", "ARI pairwise 10 pasangan seed pada label Train dan label Test (hasil predict K-Means yang di-fit pada Train)"),
    ("Linear probe", f"LogisticRegression(C={meta4['linear_probe']['C']}, class_weight='{meta4['linear_probe']['class_weight']}', max_iter={meta4['linear_probe']['max_iter']}, threshold={meta4['linear_probe']['threshold']}); fit Train, evaluasi Val & Test"),
    ("Profil segmen", "Seed 42: median/IQR fitur Test, churn Train/Val/Test; urutan risiko dari churn Train"),
    ("UMAP", f"{meta4['umap']['n_neighbors']} tetangga, min_dist={meta4['umap']['min_dist']}, metric={meta4['umap']['metric']}, seed={meta4['umap']['random_state']}; fit Train, transform Val/Test"),
    ("HDBSCAN", f"Eksploratif pada embedding M1 utama Train; grid min_cluster_size={meta4['hdbscan']['grid_min_cluster_size']} x min_samples={meta4['hdbscan']['grid_min_samples']}"),
], columns=["Komponen", "Protokol"])
display(protocol)
"""
    )

    # ------------------------------------------------------------------ Reproduksi
    md(
        r"""
## 1. Verifikasi embedding Test & isolasi *fitting*

Semua embedding Test dihitung dari model yang sudah dibekukan di Fase 2–3: B1 = `X_test` ter-scale apa adanya, B2 = `PCA.transform(X_test)` (PCA di-fit pada Train), B3/M1 = forward pass encoder tersimpan. Tidak ada encoder, scaler, PCA, maupun K-Means yang di-fit ulang pada Test.
"""
    )
    code(
        r"""
torch.set_num_threads(1)
max_diff_b1 = float(np.max(np.abs(X_test - np.load(ARTIFACTS / "embeddings" / "B1_test.npy").astype(np.float64))))
assert max_diff_b1 == 0.0

pca = joblib.load(PHASE2 / "pca.joblib")
B2_test_live = pca.transform(X_test)[:, :10]
B2_test_saved = np.load(ARTIFACTS / "embeddings" / "B2_test.npy").astype(np.float64)
max_diff_b2 = float(np.max(np.abs(B2_test_live - B2_test_saved)))
assert max_diff_b2 < 1e-4

b3_cfg = meta2["methods"]["B3"]
max_diff_b3 = 0.0
for seed in SEEDS:
    ae = TabularAutoencoder(input_dim=18, hidden_dims=b3_cfg["hidden_dims"], latent_dim=b3_cfg["representation_dim"])
    ae.load_state_dict(torch.load(PHASE2 / "models" / f"B3_autoencoder_seed{seed}.pt", map_location="cpu", weights_only=True))
    ae.eval()
    live = encode_latent(ae, X_test.astype(np.float32)).astype(np.float64)
    saved = np.load(ARTIFACTS / "embeddings" / f"B3_seed{seed}_test.npy").astype(np.float64)
    max_diff_b3 = max(max_diff_b3, float(np.max(np.abs(live - saved))))
assert max_diff_b3 < 1e-4

enc = meta3["encoder"]
max_diff_m1 = 0.0
for cid in CONFIGS:
    for seed in SEEDS:
        model = ContrastiveEncoder(
            input_dim=len(feature_names),
            hidden_dims=enc["hidden_dims"],
            projection_hidden_dims=enc["projection_hidden_dims"],
            projection_dim=enc["projection_dim"],
            norm=enc["norm"],
            activation=enc["activation"],
            dropout=enc["dropout"],
        )
        model.load_state_dict(torch.load(PHASE3 / "models" / f"M1_{cid}_seed{seed}.pt", map_location="cpu", weights_only=True))
        model.eval()
        live = encode_representation(model, X_test.astype(np.float32)).astype(np.float64)
        saved = np.load(ARTIFACTS / "embeddings" / f"M1_{cid}_seed{seed}_test.npy").astype(np.float64)
        max_diff_m1 = max(max_diff_m1, float(np.max(np.abs(live - saved))))
assert max_diff_m1 < 1e-4

print(f"B1_test == X_test: OK (selisih {max_diff_b1:.1e})")
print(f"B2_test == PCA.transform(X_test)[:, :10]: OK (selisih maks {max_diff_b2:.2e})")
print(f"B3: 5 encoder mereproduksi embedding Test: OK (selisih maks {max_diff_b3:.2e})")
print(f"M1: 25 encoder mereproduksi embedding Test: OK (selisih maks {max_diff_m1:.2e})")
print("Tidak ada fitting pada Test: PCA/encoder/K-Means/probe di-fit pada Train.")
"""
    )
    code(
        r"""
# Reproduksi metrik seed referensi M1 utama langsung dari embedding Train/Test
km_kwargs = {"n_init": int(cfg["protocol"]["n_init"]), "max_iter": int(cfg["protocol"]["max_iter"]), "tol": float(cfg["protocol"]["tol"])}
Ztr_main = np.load(PHASE3 / "embeddings" / f"M1_{MAIN_ID}_seed{SEED_REF}_train.npy").astype(np.float64)
Zva_main = np.load(PHASE3 / "embeddings" / f"M1_{MAIN_ID}_seed{SEED_REF}_val.npy").astype(np.float64)
Zte_main = np.load(ARTIFACTS / "embeddings" / f"M1_{MAIN_ID}_seed{SEED_REF}_test.npy").astype(np.float64)
km = fit_kmeans(Ztr_main, k=K_MAIN, seed=SEED_REF, **km_kwargs)
lva = km.predict(Zva_main)
lte = km.predict(Zte_main)
lab_te_saved = np.load(ARTIFACTS / "clusters_test" / f"M1_{MAIN_ID}_seed{SEED_REF}_test.npy").astype(int)
assert np.array_equal(lte, lab_te_saved)

clf = LogisticRegression(
    C=float(cfg["linear_probe"]["C"]),
    class_weight=cfg["linear_probe"]["class_weight"],
    max_iter=int(cfg["linear_probe"]["max_iter"]),
    solver=cfg["linear_probe"]["solver"],
    random_state=SEED_REF,
)
clf.fit(Ztr_main, y_train)
proba_test = clf.predict_proba(Zte_main)[:, 1]
pred_test = (proba_test >= float(cfg["linear_probe"]["threshold"])).astype(int)
met_test = clustering_metrics(Zte_main, lte)
row_ref = pd.read_csv(TABLES / "test_per_seed.csv")
row_ref = row_ref[(row_ref["method_id"] == MAIN_ID) & (row_ref["seed"] == SEED_REF)].iloc[0]
assert abs(met_test["silhouette"] - row_ref["silhouette_test"]) < 1e-8
assert abs(met_test["davies_bouldin"] - row_ref["davies_bouldin_test"]) < 1e-8
assert abs(roc_auc_score(y_test, proba_test) - row_ref["probe_roc_auc_test"]) < 1e-8
assert abs(f1_score(y_test, pred_test, zero_division=0) - row_ref["probe_f1_test"]) < 1e-8
print(f"M1 utama seed 42 Test: Silhouette={met_test['silhouette']:.4f}, DBI={met_test['davies_bouldin']:.4f}, ROC-AUC={roc_auc_score(y_test, proba_test):.4f}, F1={f1_score(y_test, pred_test, zero_division=0):.4f}")
print("Label Test & metrik seed referensi cocok persis dengan tabel Fase 4.")
"""
    )

    # ------------------------------------------------------------------ Perbandingan
    md(
        r"""
## 2. M1 utama vs baseline B1/B2/B3: Validation vs Test holdout

Tabel berikut adalah ringkasan 5 seed untuk empat metode primer. Kolom Test adalah evaluasi holdout final; geometri/ARI Test bersifat sekunder (protokol utama tetap Train).
"""
    )
    code(
        r"""
summary = pd.read_csv(TABLES / "test_summary.csv")
cols = [
    "method_id", "representation_dim",
    "silhouette_train_mean", "davies_bouldin_train_mean",
    "silhouette_test_mean", "davies_bouldin_test_mean",
    "ari_train_mean", "ari_test_mean",
    "roc_auc_val_mean", "roc_auc_test_mean",
    "f1_val_mean", "f1_test_mean",
    "val_churn_rate_gap_pct", "test_churn_rate_gap_pct", "test_churn_rate_gap_mean_pct",
]
display(summary[cols].round(4))
display(Image(filename=str(FIGURES / "04_val_vs_test_metrics.png"), width=1200))
"""
    )
    md(
        r"""
**Temuan komparasi Val → Test.**

| Metrik (5 seed) | B1 Raw | B2 PCA(10) | B3 AE(8) | **M1 utama** |
| :--- | ---: | ---: | ---: | ---: |
| ROC-AUC Val ↑ | 0,8541 | 0,8226 | 0,8243 | **0,8624 ± 0,0059** |
| ROC-AUC **Test** ↑ | 0,8533 | 0,8250 | 0,8229 | **0,8557 ± 0,0012** |
| F1 Val ↑ | 0,5783 | 0,5347 | 0,5458 | **0,5830 ± 0,0047** |
| F1 **Test** ↑ | **0,5935** | 0,5459 | 0,5463 | 0,5778 ± 0,0069 |
| Silhouette Test ↑ | 0,1191 | 0,1229 | **0,3579 ± 0,0630** | 0,0919 ± 0,0050 |
| Davies-Bouldin Test ↓ | 2,3896 | 2,3368 | **1,1548 ± 0,1940** | 2,2743 ± 0,0666 |
| ARI Test ↑ | **1,0000** | 0,8697 | 0,3622 | 0,2534 ± 0,0885 |
| Gap churn Test (seed 42, pp) | 44,15 | 44,19 | 22,97 | 39,99 |
| Gap churn Test (rata-rata 5 seed, pp) | **44,15** | 44,53 | 23,61 | 30,07 |

- **ROC-AUC tereplikasi.** M1 utama Test 0,8557 > B1 0,8533 (+0,0024) dan > B2 0,8250 (+0,0307); M1 > B1 pada **5/5 seed** Test. Namun margin atas B1 menyusut dari +0,0083 (Val) menjadi +0,0024 (Test), dan rata-rata M1 turun −0,0067 dari Val.
- **F1 tidak tereplikasi.** Di Test, B1 justru naik dari 0,5783 ke **0,5935** (+0,0152), sedangkan M1 utama turun dari 0,5830 ke **0,5778** (−0,0052); selisih M1 − B1 = **−0,0157** dan M1 kalah dari B1 pada **0/5 seed**. Semua konfigurasi M1 juga berada di bawah B1 pada F1 Test (0,5746–0,5804). M1 tetap mengalahkan B2 pada F1 Test (+0,0319).
- **Geometri & stabilitas tidak membaik di Test.** Silhouette Test M1 0,0919 (terendah), DBI 2,2743 (sedikit lebih baik dari B1/B2, jauh di atas B3), ARI Test 0,2534 (jauh di bawah B1 1,0000 dan B2 0,8697). Gejala Train tereplikasi apa adanya di Test.
- **Gap churn seed 42 tampak setara B1/B2 (39,99 pp), tetapi rata-rata 5 seed hanya 30,07 pp** (kisaran 18,8–40,0 pp) karena identitas klaster bergeser antar-seed; B1/B2 stabil di ± 44 pp.
"""
    )

    # ------------------------------------------------------------------ Acceptance
    md(
        r"""
## 3. Acceptance & konfirmasi ablasi pada Test

Kriteria PRD: minimal satu konfigurasi M1 mengungguli **B1 dan B2** pada metrik *downstream* (ROC-AUC atau F1) **atau** stabilitas (ARI), rata-rata 5 seed. Karena ARI B1 = 1,0, jalur stabilitas tidak mungkin; satu-satunya jalur adalah downstream. Varian **ketat** mensyaratkan ROC-AUC **dan** F1 keduanya di atas B1 dan B2. Semua konfigurasi M1 dari Fase 3 dievaluasi pada Test tanpa pemilihan ulang.
"""
    )
    code(
        r"""
acc = pd.read_csv(TABLES / "test_acceptance_summary.csv")
acc_cols = [
    "config_id", "p", "tau", "val_acceptance_pass", "val_downstream_both_beats_b1_b2",
    "test_roc_auc_mean", "test_f1_mean", "test_ari_mean",
    "delta_roc_auc_vs_B1_test", "delta_f1_vs_B1_test",
    "delta_roc_auc_vs_B2_test", "delta_f1_vs_B2_test",
    "n_seeds_auc_gt_B1_test", "n_seeds_f1_gt_B1_test",
    "test_roc_auc_gt_B1", "test_f1_gt_B1", "test_acceptance_pass",
]
display(acc[acc_cols].round(4))
display(Image(filename=str(FIGURES / "05_test_roc_curves.png"), width=700))
print(f"Acceptance Val  (longgar) : {meta4['acceptance']['validation']['passed_configs']}")
print(f"Acceptance Val  (ketat)   : {meta4['acceptance']['validation']['downstream_both_passed_configs']}")
print(f"Acceptance Test (longgar) : {meta4['acceptance']['test']['passed_configs']}")
print(f"Acceptance Test (ketat)   : {meta4['acceptance']['test']['downstream_both_passed_configs']}")
print(f"M1 utama lulus Test? {meta4['acceptance']['test']['main_config_passed']} | lulus ketat? {meta4['acceptance']['test']['main_config_downstream_both']}")
print(f"Terbaik Test -> ROC-AUC: {meta4['acceptance']['test']['best_by_roc_auc']} | F1: {meta4['acceptance']['test']['best_by_f1']} | ARI: {meta4['acceptance']['test']['best_by_ari']}")
"""
    )
    md(
        r"""
**Status acceptance.**

- **Validation (Fase 3) tetap valid:** 4 konfigurasi lulus longgar (`M1_p04_t02`, `M1_p02_t02`, `M1_p04_t01`, `M1_p04_t05`), 3 lulus ketat (`M1_p04_t02`, `M1_p02_t02`, `M1_p04_t01`); `M1_p06_t02` gagal.
- **Test (Fase 4):** hanya **2 konfigurasi lulus longgar** — `M1_p04_t02` (ROC-AUC 0,8557 > B1 0,8533 & B2 0,8250; 5/5 seed > B1) dan `M1_p04_t01` (0,8551 > B1; 3/5 seed > B1). **Tidak ada konfigurasi yang lulus ketat** karena semua F1 Test M1 < B1. `M1_p02_t02` dan `M1_p04_t05` gagal tipis: ROC-AUC 0,8533 vs B1 0,8533 (selisih ≈ −0,0001; hanya 2/5 seed > B1).
- **Konfirmasi ablasi di Test.** Urutan ROC-AUC Test: `M1_p04_t02` 0,8557 > `M1_p04_t01` 0,8551 > `M1_p02_t02` 0,8533 > `M1_p04_t05` 0,8532 > `M1_p06_t02` 0,8488. Setting utama tetap yang terbaik pada ROC-AUC, dan $p=0,6$ tetap terburuk — konsisten dengan Val. F1 Test: `M1_p04_t01` 0,5804 > `M1_p04_t05` 0,5798 > `M1_p02_t02` 0,5797 > `M1_p04_t02` 0,5778 > `M1_p06_t02` 0,5746 (semua < B1). ARI Test tetap lebih tinggi untuk $\tau=0,5$ / $p=0,6$ (0,557 / 0,538), mengulang trade-off stabilitas–downstream.
- **Kesimpulan acceptance:** secara harfiah (satu metrik downstream) M1 utama **lulus** di Test melalui ROC-AUC; secara ketat (ROC-AUC dan F1) **tidak lulus**. Keunggulan M1 di Test adalah kemampuan *ranking* risiko (ROC-AUC), bukan F1 pada threshold 0,5.
"""
    )

    # ------------------------------------------------------------------ Stabilitas
    md(
        r"""
## 4. Stabilitas antar-seed & per-seed di Test

ARI pairwise dihitung dari label Test hasil `predict` K-Means yang di-fit pada Train, dan dibandingkan dengan ARI Train. Tabel per-seed utama memperlihatkan variasi ROC-AUC/F1/geometri.
"""
    )
    code(
        r"""
ari_df = pd.read_csv(TABLES / "ari_stability_train_test.csv")
display(ari_df.round(4))
per_seed = pd.read_csv(TABLES / "test_per_seed.csv")
main_seed = per_seed[per_seed["method_id"] == MAIN_ID]
display(main_seed[[
    "seed", "silhouette_train", "davies_bouldin_train", "silhouette_test", "davies_bouldin_test",
    "probe_roc_auc_val", "probe_roc_auc_test", "probe_f1_val", "probe_f1_test",
    "probe_precision_test", "probe_recall_test", "test_churn_rate_gap_pct",
]].round(4))
display(Image(filename=str(FIGURES / "06_test_seed_stability.png"), width=1250))
print("Gap churn Test per seed (M1 utama):")
gap = per_seed[per_seed["method_id"] == MAIN_ID]["test_churn_rate_gap_pct"].to_numpy()
print("  ", np.round(gap, 2).tolist(), f"| mean={gap.mean():.2f} pp, std={gap.std(ddof=1):.2f} pp")
"""
    )
    md(
        r"""
- **ARI Train vs Test hampir identik** untuk semua metode (M1 utama 0,2655 → 0,2534; B2 0,8761 → 0,8697; B3 0,3623 → 0,3622; B1 1,0000 → 1,0000). Ketidakstabilan M1 bukan artefak split Validation/Train—ia melekat pada partisi K-Means di ruang latent kontrastif.
- **Per-seed M1 utama:** ROC-AUC Test sangat rapat 0,8545–0,8576 (semua di atas B1 0,8533), F1 Test 0,5721–0,5885 (semua di bawah B1 0,5935). Variasi seed terutama muncul pada F1 (± 0,0069) dan gap churn antar klaster (18,8–40,0 pp), bukan pada ROC-AUC (± 0,0012).
- **Pada Val,** M1 utama unggul atas B1 pada 5/5 seed untuk ROC-AUC dan 4/5 seed untuk F1; **pada Test,** ROC-AUC tetap 5/5 tetapi F1 turun menjadi 0/5. Ini adalah *generalization gap* yang nyata pada metrik threshold-dependent.
"""
    )

    # ------------------------------------------------------------------ Profil
    md(
        r"""
## 5. Profil segmen Test (seed 42) & interpretasi bisnis

Profil dihitung dari klaster seed 42: K-Means di-fit pada Train, lalu label Validation/Test diperoleh dengan `predict`. Median/IQR dan share fitur dihitung pada **Test**; churn dilaporkan untuk Train, Validation, dan Test. Peringkat risiko R1–R5 diurutkan dari churn **Train** agar tidak memakai Test untuk penentuan urutan.
"""
    )
    code(
        r"""
profiles = pd.read_csv(TABLES / "cluster_profiles_test.csv")
prof_main = profiles[profiles["method_id"] == MAIN_ID].sort_values("risk_order")
prof_cols = [
    "risk_order", "kmeans_cluster", "n_test", "share_test_pct",
    "churn_rate_train_pct", "churn_rate_val_pct", "churn_rate_test_pct",
    "median_Age", "q1_Age", "q3_Age", "median_Balance", "q1_Balance", "q3_Balance",
    "median_CreditScore", "mean_NumOfProducts", "share_Germany_pct",
    "share_Inactive_pct", "share_BalanceZero_pct", "share_NumOfProducts_3plus_pct",
]
display(prof_main[prof_cols].round(2))
print("Gap churn Test seed 42 per metode (pp):")
print(profiles.groupby("method_id")["churn_rate_test_pct"].agg(lambda s: s.max() - s.min()).round(2).to_dict())
display(Image(filename=str(FIGURES / "07_cluster_profiles_test.png"), width=1250))
display(Image(filename=str(FIGURES / "08_profile_heatmap_m1_test.png"), width=1250))
"""
    )
    md(
        r"""
**Interpretasi profil M1 utama (seed 42, Test).**

Lima segmen M1 utama menunjukkan **gradien risiko yang monoton di ketiga split**:

| Peringkat | Klaster | n Test | Usia median (IQR) | Balance median | Germany | Tidak aktif | Produk ≥ 3 | Churn Train → Val → Test |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 (terendah) | 3 | 393 | 29 (26–30) | 98.684 | 18,3% | 43,3% | 0,8% | 8,8% → 6,5% → **5,1%** |
| R2 | 0 | 266 | 37 (34–40) | 76.804 | 22,2% | 52,6% | 1,9% | 14,4% → 17,4% → **11,7%** |
| R3 | 2 | 339 | 38 (35–41) | 104.948 | 28,3% | 56,1% | 3,5% | 18,5% → 19,5% → **23,0%** |
| R4 | 1 | 258 | 40 (37–45) | 103.508 | 32,2% | 58,5% | 3,1% | 30,1% → 23,6% → **25,6%** |
| R5 (tertinggi) | 4 | 244 | 54 (49–60) | 95.620 | 24,6% | 26,2% | 8,2% | 38,7% → 45,5% → **45,1%** |

- **R1 — nasabah muda berisiko rendah:** median usia 29 tahun, churn Test hanya 5,1% (Train 8,8%). Bukan prioritas retensi; cocok untuk program engagement/up-selling ringan.
- **R2–R4 — gradien usia menengah dengan eskalasi risiko:** usia 37–40, proporsi Jerman dan nasabah tidak aktif meningkat (Germany 22%→28%→32%; tidak aktif 53%→56%→59%), dan **R4 punya median CreditScore terendah (580,5)** walau masih berusia 40. Churn Test naik 11,7% → 23,0% → 25,6%. Dalam bahasa bisnis: prioritas retensi menengah adalah nasabah usia 37–40 tahun di Jerman yang pasif dan ber-skor kredit lebih rendah.
- **R5 — nasabah senior berisiko tinggi:** median usia 54 tahun (IQR 49–60), churn Train/Val/Test konsisten 38,7%/45,5%/**45,1%**; proporsi `NumOfProducts ≥ 3` tertinggi (8,2%) dan justru paling banyak aktif (hanya 26,3% tidak aktif). Prioritas utama program retensi senior—terutama yang memegang ≥ 3 produk.
- **Perbandingan pola dengan B1/B2:** B1/B2 memecah klaster principalmente menurut keaktifan × saldo nol × jumlah produk (klaster R5 juga usia 58, churn Test 46,9%), sedangkan M1 memisahkan **gradien usia** yang lebih halus (29 → 37 → 38 → 40 → 54). Namun keunggulan interpretasi seed 42 ini harus dibaca bersama ARI 0,253: **komposisi klaster tidak identik pada seed lain**, sehingga penugasan segmen individual belum stabil.
"""
    )

    # ------------------------------------------------------------------ Borderline
    md(
        r"""
## 6. Analisis nasabah *borderline* (Test, seed 42)

Untuk setiap nasabah Test dihitung *centroid margin*: jarak ke centroid terdekat kedua dikurangi jarak ke centroid terdekat pertama pada ruang embedding metode, memakai centroid K-Means yang di-fit pada Train. Kuintil Q1 = 20% nasabah paling dekat batas keputusan; Q5 = 20% paling dalam (*core*). Jika klaster sejalan dengan risiko, nasabah batas seharusnya menunjukkan churn berbeda dari *core*.
"""
    )
    code(
        r"""
border_overall = pd.read_csv(TABLES / "borderline_overall.csv")
display(border_overall.round(2))
border_summary = pd.read_csv(TABLES / "borderline_summary_test.csv")
main_border = border_summary[border_summary["method_id"] == MAIN_ID]
display(main_border[["margin_quintile", "n_test", "margin_mean", "churn_rate_test_pct", "silhouette_sample_mean", "probe_proba_mean", "median_Age", "share_Germany_pct", "share_Inactive_pct"]].round(3))
display(Image(filename=str(FIGURES / "09_borderline_analysis.png"), width=1220))
"""
    )
    md(
        r"""
**Temuan nasabah borderline.**

- **B1/B2: batas klaster sangat erat dengan risiko.** Q1 (paling dekat batas) memiliki churn Test **42,7% / 43,0%**, jauh di atas Q5 *core* (17,0% / 18,3%) dan churn keseluruhan (20,3%) — selisih +25,7 / +24,7 pp. Nasabah dengan silhouette sampel negatif (2,3% Test) punya churn **52,9%**. Batas K-Means di ruang fitur mentah/PCA kebetulan memisahkan segmen risiko tinggi (usia senior) dari sisanya.
- **B3: pola serupa tapi terbalik arah** — Q1 28,3% vs Q5 7,0% (+21,3 pp), meski klaster B3 tidak stabil antar-seed dan churn-nya rendah secara keseluruhan.
- **M1 utama: batas klaster tidak memperkaya risiko.** Q1 24,3% vs Q5 17,7% hanya berselisih **+6,7 pp**; sebaran Q1–Q5 tidak monoton (17,3%–22,3% di Q2–Q4), dan 4,9% nasabah bersilhouette negatif justru berchurn 21,9% (≈ keseluruhan 20,3%). Artinya, pada ruang kontrastif risiko **tersebar melintasi batas klaster**; nasabah yang ambigu secara geometris bukan kelompok risiko ekstrem. Ini konsisten dengan manifold halus dan Silhouette rendah—sekaligus *failure mode* operasional: keputusan segmentasi untuk nasabah di perbatasan M1 tidak boleh ditafsirkan sebagai label risiko yang tajam.
"""
    )

    # ------------------------------------------------------------------ UMAP
    md(
        r"""
## 7. UMAP 2D: fit pada Train, transform Val/Test

UMAP (`n_neighbors=15`, `min_dist=0.1`, `metric=euclidean`, `random_state=42`, `n_jobs=1`) di-fit **hanya pada embedding Train** per metode (seed 42), lalu Val dan Test ditransformasikan dengan model yang sama. Karena UMAP adalah proyeksi non-linear untuk inspeksi kualitatif, metrik utama tetap dihitung di ruang asli.
"""
    )
    code(
        r"""
umap_summary = pd.read_csv(TABLES / "umap_summary.csv")
display(umap_summary[["method_id", "fit_on", "n_neighbors", "min_dist", "random_state", "n_train", "n_val", "n_test", "silhouette_2d_cluster_train", "silhouette_2d_churn_train"]].round(4))
for mid in PRIMARY:
    for split in ("train", "val", "test"):
        arr = np.load(ARTIFACTS / "umap" / f"umap_{mid}_{split}.npy")
        assert arr.shape == ({"train": 7000, "val": 1500, "test": 1500}[split], 2)
        assert np.isfinite(arr).all()
assert set(umap_summary["fit_on"]) == {"train"}
print("Semua koordinat UMAP valid (bentuk benar, finite) dan fit_on = train.")
display(Image(filename=str(FIGURES / "01_umap_clusters.png"), width=1200))
display(Image(filename=str(FIGURES / "02_umap_churn.png"), width=1200))
display(Image(filename=str(FIGURES / "03_umap_m1_splits.png"), width=1300))
"""
    )
    md(
        r"""
**Temuan UMAP.**

- **B1/B2:** siluet klaster di 2D ≈ 0/−0,01 dan siluet churn ≈ 0,02—klaster dan churn tidak terpisah tajam pada proyeksi 2D (wajar: K-Means B1/B2 mempartisi ruang 18D/10D yang tidak dapat direpresentasikan sempurna di 2D).
- **B3:** pulau klaster tampak terpisah jelas di UMAP (siluet klaster 2D **0,269**), tetapi pewarnaan churn tidak membentuk pulau (siluet churn −0,004)—klaster padat B3 tidak sejalan dengan risiko.
- **M1 utama:** klaster K-Means **tumpang tindih** di UMAP (siluet klaster 2D −0,056), memperlihatkan partisi yang memotong manifold halus; sebaliknya siluet churn 2D sedikit positif (**0,023**, tertinggi di antara empat metode), mengisyaratkan bahwa ruang kontrastif menyimpan gradient risiko halus meski K-Means tidak memisahkannya.
- **Split M1 (gambar 3):** titik Val dan Test (`transform`) jatuh di dalam amplop Train tanpa pola di luar distribusi; pewarnaan churn Val/Test memperlihatkan kantong risiko yang mirip Train—tidak ada bukti *shift* distribusi besar antara split.
"""
    )

    # ------------------------------------------------------------------ HDBSCAN
    md(
        r"""
## 8. HDBSCAN eksploratif pada embedding M1 utama (Train)

Sebagai tinjauan alternatif klaster non-Euclidean, HDBSCAN dijalankan pada embedding Train M1 utama (64D). Grid eksploratif: `min_cluster_size` ∈ {50, 100, 200, 300} × `min_samples` ∈ {5, 10}; konfigurasi terpilih (100, 10) diuji pada 5 seed. HDBSCAN tidak dipakai untuk acceptance dan tidak di-fit pada Test.
"""
    )
    code(
        r"""
sweep = pd.read_csv(TABLES / "hdbscan_sweep.csv")
display(sweep[["min_cluster_size", "min_samples", "n_clusters", "noise_pct", "silhouette_non_noise", "davies_bouldin_non_noise", "churn_gap_pct", "largest_cluster_size"]].round(3))
seed_stab = pd.read_csv(TABLES / "hdbscan_seed_stability.csv")
display(seed_stab[["seed", "n_clusters", "n_clustered", "noise_pct", "silhouette_non_noise", "churn_gap_pct"]].round(3))
h_ari = pd.read_csv(TABLES / "hdbscan_ari_summary.csv")
display(h_ari.round(4))
print(f"Grid HDBSCAN: noise {sweep['noise_pct'].min():.1f}% - {sweep['noise_pct'].max():.1f}%, klaster {sweep['n_clusters'].min()} - {sweep['n_clusters'].max()}")
print(f"Konfigurasi terpilih (mcs={int(h_ari.loc[0, 'min_cluster_size'])}, ms={int(h_ari.loc[0, 'min_samples'])}): noise seed 42 = {sweep[(sweep['min_cluster_size']==int(h_ari.loc[0, 'min_cluster_size'])) & (sweep['min_samples']==int(h_ari.loc[0, 'min_samples']))]['noise_pct'].iloc[0]:.1f}%")
display(Image(filename=str(FIGURES / "10_hdbscan_exploration.png"), width=1250))
"""
    )
    md(
        r"""
**Temuan HDBSCAN.**

- **Tidak ada klaster berdensitas tinggi:** pada seluruh 8 kombinasi grid, **49,0%–80,1%** nasabah Train menjadi noise; jumlah klaster 2–24 dengan Silhouette non-noise hanya 0,040–0,174 dan DBI 2,13–3,06. Setting terpilih (100, 10) melabeli hanya 1.395 dari 7.000 nasabah (6 klaster, noise **80,1%**).
- **Stabilitas sedikit lebih baik dari KMeans M1 tetapi tetap tidak memadai:** ARI pairwise 5 seed HDBSCAN **0,4540 ± 0,0717** (> KMeans M1 0,2655), namun jumlah klaster berubah drastis antar-seed (2, 3, 4, 6, 13), noise 68,3%–87,7%, dan gap churn berfluktuasi 9,6–47,2 pp. ARI ini masih jauh di bawah B2 (0,8697) dan B1 (1,0000).
- **Implikasi:** data tabular campuran ini tidak membentuk pulau-pulau padat; HDBSCAN bukan solusi praktis untuk segmentasi 5 segmen yang dapat ditindaklanjuti (mayoritas nasabah tak terlabeli). Ini menguatkan diagnosis *smooth manifold / cluster–representation mismatch*: masalahnya bukan semata pilihan algoritma K-Means, melainkan geometri ruang latent yang kontinu.
"""
    )

    # ------------------------------------------------------------------ Penutup
    md(
        r"""
## 9. Failure modes & kesimpulan Fase 4

### Ringkasan hasil
1. **Acceptance:** kriteria PRD terpenuhi di Validation (3 konfigurasi lulus ketat). Di Test, M1 utama **lulus longgar melalui ROC-AUC** (0,8557 > B1 0,8533 & B2 0,8250; 5/5 seed > B1), tetapi **tidak lulus ketat** karena F1 Test 0,5778 < B1 0,5935 (0/5 seed). Hanya `M1_p04_t02` dan `M1_p04_t01` yang lulus longgar di Test.
2. **Generalisasi downstream parsial:** keunggulan M1 adalah *ranking* risiko (ROC-AUC) yang konsisten namun menyusut (+0,0083 → +0,0024 atas B1); pada F1 threshold 0,5, B1 justru menguat di Test (+0,0152) sementara M1 melemah (−0,0052). Threshold tidak di-tuning pada Test (anti-leakage), sehingga ini adalah keterbatasan kalibrasi/threshold, bukan bukti M1 lebih baik secara operasional pada F1.
3. **Stabilitas klaster tetap kegagalan utama:** ARI Test M1 utama 0,2534 (Train 0,2655), jauh di bawah B1 (1,0000) dan B2 (0,8697). Akibatnya gap churn Test seed 42 (39,99 pp) tidak bertahan pada rata-rata 5 seed (30,07 pp).
4. **Geometri & UMAP:** Silhouette Test M1 0,0919 (terendah), DBI 2,2743; klaster K-Means tumpang tindih di UMAP (siluet 2D −0,056), meski gradient churn 2D sedikit positif (0,023). B3 tetap paling kompak secara geometri tetapi tidak sejalan dengan risiko dan tidak stabil.
5. **Nasabah borderline:** pada B1/B2, nasabah dekat batas klaster sangat berisiko (Q1 ≈ 43% churn vs core 17–18%); pada M1 batas klaster tidak memperkaya risiko (Q1 24,3% vs core 17,7%; +6,7 pp) — risiko tersebar melintasi batas klaster.
6. **HDBSCAN tidak menyelamatkan stabilitas:** 49–80% noise, ARI 0,4540, jumlah klaster 2–13 antar-seed. Tidak ada klaster berdensitas tinggi pada embedding ini.
7. **Profil segmen tetap bernilai untuk eksplorasi (seed 42):** gradien usia 29 → 54 tahun dan churn Test 5,1% → 45,1% yang monoton di Train/Val/Test; segmen senior (R5) dan nasabah usia 37–40 Jerman yang tidak aktif (R4) menjadi prioritas retensi.

### Rekomendasi untuk Fase 5 (paper)
- Narasi utama yang jujur: **representasi kontrastif M1 memberikan keunggulan *ranking* risiko yang kecil namun konsisten (ROC-AUC, 5/5 seed) di atas baseline pada Test, tetapi belum memberikan keunggulan F1 yang ketat maupun stabilitas klaster**; K-Means pada manifold kontrastif belum stabil, dan HDBSCAN bukan alternatif yang viable.
- Laporkan acceptance Val dan Test secara terpisah (ketat vs longgar), tampilkan ketidaksesuaian F1 Test sebagai temuan, bukan disembunyikan.
- Keterbatasan: satu dataset publik, split tunggal, threshold tetap 0,5 tanpa tuning, UMAP hanya visual, HDBSCAN hanya eksploratif.
- *Future work:* ensemble/stabilisasi klaster (mis. konsensus K-Means), regularisasi kontrastif yang mendorong struktur klaster, atau probing dengan threshold yang dikalibrasi pada Validation.

### Artefak Fase 4
- Tabel: `reports/phase4/tables/` (per-seed, ringkasan, acceptance, ARI, delta Val–Test, profil, borderline, UMAP, HDBSCAN).
- Gambar: `reports/phase4/figures/` (10 gambar).
- Artefak: `data/phase4/` (`embeddings/` Test, `clusters_test/`, `probe_proba/`, `umap/`, `hdbscan/`, `experiment_metadata.json`).
- Laporan: `reports/phase4/phase4_report.md`.
- Validasi: `python scripts/validate_phase4.py`.
"""
    )

    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "title": "Fase 4 — Evaluasi Final Test Holdout, UMAP, Profil, Failure Modes",
        },
    )
    return notebook


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    nbf.write(notebook, NOTEBOOK_PATH)
    print(f"Notebook dibangun: {NOTEBOOK_PATH} ({len(notebook.cells)} sel)")


if __name__ == "__main__":
    main()
