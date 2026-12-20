"""Bangun notebook analisis Fase 2 (baseline B1/B2/B3) secara terprogram.

Notebook yang dihasilkan: notebooks/02_baselines_phase2.ipynb
Runner `scripts/run_phase2.py` menjalankan eksperimen lebih dulu, lalu
membangun dan mengeksekusi notebook ini.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "02_baselines_phase2.ipynb"


def build_notebook() -> nbf.NotebookNode:
    cells: list[nbf.NotebookNode] = []
    md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))  # noqa: E731
    code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))  # noqa: E731

    # ------------------------------------------------------------------ Judul
    md(
        r"""
# Fase 2 — Baseline B1, B2, B3: Segmentasi Nasabah

Notebook ini merangkum eksekusi **Fase 2** PRD:

| ID | Metode | Representasi untuk K-Means |
| :--- | :--- | :--- |
| **B1** | Fitur mentah ter-scale + K-Means | 18 fitur hasil `RobustScaler` + one-hot Fase 1 |
| **B2** | PCA + K-Means | 10 komponen utama (96,30% varians Train) |
| **B3** | Autoencoder (MSE) + K-Means | latent 8D dari MLP `18→64→32→8→32→64→18` |

**Output Fase 2:** tabel metrik baseline awal (Silhouette, Davies-Bouldin, ARI antar-seed, linear probe ROC-AUC/F1), sensitivitas komponen PCA dan jumlah klaster $k$, profil risiko awal, serta artefak embedding/klaster/model untuk Fase 4.

> **Held-out Test:** seluruh metrik Fase 2 dihitung pada **Train (untuk metrik geometri/stabilitas)** dan **Validation (untuk linear probe dan profil risiko)**. Data **Test tidak dimuat dan tidak disentuh**; Test dievaluasi sekali di Fase 4.
"""
    )

    # ------------------------------------------------------------------ Setup
    md("## 0. Setup & protokol evaluasi\n\nSemua nilai dibaca dari `configs/phase2.yaml` dan artefak Fase 1/2 yang sudah dihasilkan.")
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

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.preprocessing import load_processed_splits
from src.evaluation import clustering_metrics, fit_kmeans
from src.autoencoder import TabularAutoencoder, encode_latent

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

cfg = load_config(ROOT / "configs" / "phase2.yaml")
SEED_REF = int(cfg["seed"])
SEEDS = [int(s) for s in cfg["seeds"]]
K_MAIN = int(cfg["protocol"]["k_primary"])
K_CANDIDATES = [int(k) for k in cfg["protocol"]["k_candidates"]]
PROCESSED = ROOT / cfg["paths"]["processed_dir"]
REPORTS = ROOT / cfg["paths"]["reports_dir"]
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"
ARTIFACTS = ROOT / cfg["paths"]["artifacts_dir"]

proc = load_processed_splits(PROCESSED)
X_train = proc["X_train"].astype(np.float64)
X_val = proc["X_val"].astype(np.float64)
y_train = proc["y_train"].astype(int)
y_val = proc["y_val"].astype(int)
feature_names = proc["feature_names"]
# Sengaja tidak memuat X_test/y_test di Fase 2.

with (ARTIFACTS / "experiment_metadata.json").open(encoding="utf-8") as fh:
    exp_meta = json.load(fh)
with (ARTIFACTS / "pca_metadata.json").open(encoding="utf-8") as fh:
    pca_meta = json.load(fh)

print(f"Train: {X_train.shape} | churn {y_train.mean()*100:.2f}%")
print(f"Val  : {X_val.shape} | churn {y_val.mean()*100:.2f}%")
print(f"k utama = {K_MAIN} | k kandidat = {K_CANDIDATES} | seeds = {SEEDS}")
print(f"Test set dipakai di Fase 2? {exp_meta['test_set_used']} (evaluate_on={exp_meta['evaluate_on']})")
print(f"Library: numpy {exp_meta['library_versions']['numpy']}, pandas {exp_meta['library_versions']['pandas']}, "
      f"scikit-learn {exp_meta['library_versions']['scikit_learn']}, torch {exp_meta['library_versions']['torch']}")
"""
    )
    code(
        r"""
protocol = pd.DataFrame([
    ("Split", "Train 7.000 / Val 1.500 / Test 1.500 (from Fase 1; Test tidak dipakai di Fase 2)"),
    ("Jumlah klaster utama", f"k = {K_MAIN}, sama untuk B1/B2/B3"),
    ("K-Means", f"k-means++, n_init={cfg['protocol']['n_init']}, max_iter={cfg['protocol']['max_iter']}, Lloyd"),
    ("Metrik geometri", "Silhouette (↑) & Davies-Bouldin (↓) pada Train, mean ± std antar 5 seed"),
    ("Stabilitas", "ARI pairwise antar semua pasangan dari 5 seed (10 pasangan), K-Means di-fit ulang per seed"),
    ("Variasi seed", "B1/B2: hanya K-Means. B3: pelatihan Autoencoder + K-Means (representasi ikut berubah)"),
    ("Linear probe", f"LogisticRegression(C={cfg['linear_probe']['C']}, class_weight='{cfg['linear_probe']['class_weight']}', threshold={cfg['linear_probe']['threshold']}); fit Train, evaluasi Val"),
    ("Metrik downstream", "ROC-AUC dan F1 (positif = churn)"),
], columns=["Komponen", "Protokol"])
display(protocol)
"""
    )

    # ------------------------------------------------------------------ B1
    md(
        r"""
## 1. B1 — Fitur ter-scale + K-Means

B1 memakai representasi 18 dimensi dari Fase 1 apa adanya. Pertama kita reproduksi kurva pemilihan $k$ pada Train (seed 42) untuk mendokumentasikan alasan pemilihan **$k = 5$**.
"""
    )
    code(
        r"""
b1_live_rows = []
for k in K_CANDIDATES:
    km = fit_kmeans(
        X_train, k=k, seed=SEED_REF,
        n_init=int(cfg["protocol"]["n_init"]),
        max_iter=int(cfg["protocol"]["max_iter"]),
        tol=float(cfg["protocol"]["tol"]),
    )
    met = clustering_metrics(X_train, km.labels_, inertia=km.inertia_)
    b1_live_rows.append({
        "k": k,
        "silhouette_train": met["silhouette"],
        "davies_bouldin_train": met["davies_bouldin"],
        "min_cluster_size_train": met["min_cluster_size"],
        "max_cluster_size_train": met["max_cluster_size"],
    })
b1_live = pd.DataFrame(b1_live_rows)

k_sens = pd.read_csv(TABLES / "k_sensitivity.csv")
saved_b1 = k_sens[k_sens["method_id"] == "B1"].sort_values("k").reset_index(drop=True)
assert np.allclose(b1_live["silhouette_train"], saved_b1["silhouette_train"], atol=1e-10)
assert np.allclose(b1_live["davies_bouldin_train"], saved_b1["davies_bouldin_train"], atol=1e-10)
print("Kurva B1 live cocok dengan tabel tersimpan.")
display(b1_live.round(4))
display(Image(filename=str(FIGURES / "01_k_selection_b1.png"), width=1050))
"""
    )
    md(
        r"""
**Catatan pemilihan $k$.** Kurva Silhouette B1 sangat datar (0,104–0,122 untuk $k=2\ldots8$); tidak ada “siku” tajam. Dalam rentang yang masih mudah diinterpretasikan ($k \le 6$), **$k=5$ adalah puncak lokal Silhouette (0,1195)** dan DBI tetap kompetitif (2,385), sehingga $k=5$ ditetapkan sebagai protokol utama yang **sama untuk semua metode**. Dengan begitu perbedaan metrik antar metode mencerminkan kualitas representasi, bukan perbedaan jumlah klaster. Sensitivitas $k=2\ldots8$ dilaporkan di Bagian 5.

**B1 pada $k=5$:** Silhouette 0,1195; DBI 2,3847; **ARI 1,000** (K-Means sangat stabil); linear probe **ROC-AUC 0,8541**, **F1 0,5783**. Profil lima klaster B1 (Bagian 6) terpisah rapi menurut kombinasi *keaktifan × saldo nol × jumlah produk × usia* dengan churn rate 5,1%–42,9%.
"""
    )

    # ------------------------------------------------------------------ B2
    md(
        r"""
## 2. B2 — PCA + K-Means

PCA di-fit **hanya pada Train**. Jumlah komponen utama ditentukan dari ambang **95% varians Train** (bukan dari label). Tabel berikut juga menunjukkan sensitivitas terhadap jumlah komponen: inilah bukti empiris untuk peringatan PRD bahwa Silhouette mudah “tertipu” oleh proyeksi berdimensi rendah.
"""
    )
    code(
        r"""
pca = joblib.load(ARTIFACTS / "pca.joblib")
N_COMP = int(pca_meta["n_components"])
Z_train_pca = pca.transform(X_train)
Z_val_pca = pca.transform(X_val)

print(f"PCA fit on     : {pca_meta['fit_on']}")
print(f"Ambang varians : {pca_meta['variance_threshold']*100:.0f}% -> {N_COMP} komponen")
print(f"Varians kumulatif {N_COMP} komponen: {pca_meta['cumulative_variance_pct']:.2f}%")
print(f"Komponen untuk 90% / 95% varians: {pca_meta['n_components_for_90pct']} / {pca_meta['n_components_for_95pct']}")

# Cocokkan dengan embedding B2 yang tersimpan (seed reference, float32)
assert np.allclose(Z_train_pca[:, :N_COMP].astype(np.float32), np.load(ARTIFACTS / "embeddings" / "B2_train.npy"), atol=1e-5)
print("Embedding B2_train.npy cocok dengan transformasi PCA.")

pca_sens = pd.read_csv(TABLES / "pca_sensitivity.csv")
display(pca_sens.round(4))
display(Image(filename=str(FIGURES / "02_pca_sensitivity.png"), width=1150))
"""
    )
    md(
        r"""
**Temuan B2.**

- Proyeksi **2 komponen** (hanya 28,27% varians) memberi Silhouette **0,334** dan DBI **0,944**—jauh “lebih bagus” secara geometri daripada representasi 10 dimensi (Silhouette 0,124; DBI 2,324). Namun linear probe-nya justru **terendah**: ROC-AUC 0,803, F1 0,513. Ini menunjukkan bahwa skor Silhouette/DBI tinggi pada ruang 2D sebagian merupakan artefak dimensi dan tidak otomatis berarti informasi risiko lebih baik.
- Dengan **10 komponen (96,30% varians)** sebagai B2 utama: Silhouette 0,1240 ± 0,0002; DBI 2,3239; **ARI 0,8761 ± 0,1590** (satu seed, 46, konvergen ke optimum lokal berbeda dengan ARI 0,691 terhadap empat seed lain); **ROC-AUC 0,8226; F1 0,5347**.
- Kinerja downstream B2 lebih rendah dari B1 pada ROC-AUC (−0,032) dan F1 (−0,044). Reduksi linear hingga 10 komponen membuang sebagian informasi risiko yang tersebar di fitur one-hot ber-kardinalitas kecil (terutama kategori `NumOfProducts` 3–4).
"""
    )

    # ------------------------------------------------------------------ B3
    md(
        r"""
## 3. B3 — Autoencoder (MSE) + K-Means

Arsitektur: MLP simetris `18 → 64 → 32 → 8 → 32 → 64 → 18` (7.130 parameter), aktivasi ReLU, loss MSE, Adam (`lr=1e-3`, `weight_decay=1e-5`), batch 128, maksimum 400 epoch, early stopping patience 40 pada **validation reconstruction MSE** (tanpa label). Untuk setiap seed, autoencoder dilatih ulang dari awal lalu K-Means dijalankan pada latent 8D.
"""
    )
    code(
        r"""
ae_summary = pd.read_csv(TABLES / "ae_training_summary.csv")
display(ae_summary[["seed", "n_params", "epochs_run", "best_epoch", "best_val_mse", "train_mse_at_best_epoch", "val_mse_after_restore"]].round(5))
print(f"Rentang best validation MSE: {ae_summary['best_val_mse'].min():.5f} – {ae_summary['best_val_mse'].max():.5f}")

histories = {int(s): pd.read_csv(TABLES / f"ae_training_history_seed{s}.csv") for s in SEEDS}
for s, h in histories.items():
    assert int(h["epoch"].iloc[-1]) == int(ae_summary.loc[ae_summary["seed"] == s, "epochs_run"].iloc[0])
print("Riwayat pelatihan lengkap untuk semua seed.")
display(Image(filename=str(FIGURES / "03_ae_training_curves.png"), width=1100))
"""
    )
    code(
        r"""
# Muat ulang model referensi (seed 42) dan verifikasi latent terhadap artefak
b3_cfg = cfg["b3"]
ae_ref = TabularAutoencoder(
    input_dim=len(feature_names),
    hidden_dims=b3_cfg["hidden_dims"],
    latent_dim=b3_cfg["latent_dim"],
)
state = torch.load(ARTIFACTS / "models" / "B3_autoencoder_seed42.pt", map_location="cpu", weights_only=True)
ae_ref.load_state_dict(state)
ae_ref.eval()

Z_val_b3 = encode_latent(ae_ref, X_val.astype(np.float32))
Z_val_b3_saved = np.load(ARTIFACTS / "embeddings" / "B3_val.npy")
assert Z_val_b3.shape == (len(X_val), int(b3_cfg["latent_dim"]))
assert np.allclose(Z_val_b3, Z_val_b3_saved, atol=1e-5)

latent_std = Z_val_b3.std(axis=0)
print(f"Latent Validation seed 42: shape={Z_val_b3.shape}, dtype={Z_val_b3.dtype}")
print("Std per dimensi latent:", np.round(latent_std, 3))
print(f"Std minimum: {latent_std.min():.3f} (tidak ada dimensi yang mati total)")

recon = pd.read_csv(TABLES / "ae_reconstruction_by_feature.csv")
print("\n5 fitur dengan MSE rekonstruksi Validation terbesar:")
display(recon.head(5).round(5))
print(f"Rata-rata MSE rekonstruksi per fitur (Val, seed 42): {recon['val_mse'].mean():.5f}")
display(Image(filename=str(FIGURES / "04_ae_reconstruction_by_feature.png"), width=900))
"""
    )
    md(
        r"""
**Temuan B3.**

- **Kualitas rekonstruksi sangat bergantung seed.** Best validation MSE berkisar **0,00064–0,00804** (lebih dari 12× lipat); seed 44 tertahan di plateau lokal (~0,008) sementara seed 43 mencapai 0,00064. Ini bukan karena label, melainkan sensitivitas optimisasi autoencoder terhadap inisialisasi.
- Kesalahan rekonstruksi terkonsentrasi pada dummy `NumOfProducts_2` (0,0183), `NumOfProducts_3` (0,0167), dan `NumOfProducts_4` (0,0051), diikuti `IsActiveMember`; fitur numerik dan dummy lain hampir sempurna direkonstruksi.
- **Geometri vs stabilitas:** B3 menghasilkan klaster yang tampak sangat padat di ruang latent (Silhouette ref seed 0,4500; DBI 0,8735), tetapi **ARI antar-seed hanya 0,3623 ± 0,3197** dan bahkan ada pasangan seed dengan ARI ≈ 0,0005 (hampir tidak sepakat). Ini contoh langsung *representation collapse* parsial/rotasi latent: K-Means menemukan klaster tajam, tetapi klaster itu tidak konsisten antar pelatihan.
- **Downstream:** ROC-AUC 0,8243 ± 0,0062 dan F1 0,5458 ± 0,0143—lebih tinggi dari B2 tetapi masih **di bawah B1** (0,8541 / 0,5783).
"""
    )

    # ------------------------------------------------------------------ Perbandingan
    md(
        r"""
## 4. Perbandingan baseline utama ($k=5$)

Tabel utama merangkum 5 seed. Untuk B1/B2 representasi deterministik sehingga variasi hanya dari K-Means; untuk B3 variasi mencakup pelatihan autoencoder.
"""
    )
    code(
        r"""
summary = pd.read_csv(TABLES / "baseline_summary.csv")
main_cols = [
    "method_id", "method", "representation_dim",
    "silhouette_mean", "silhouette_std", "davies_bouldin_mean", "davies_bouldin_std",
    "ari_mean", "ari_std", "ari_min",
    "probe_roc_auc_mean", "probe_roc_auc_std", "probe_f1_mean", "probe_f1_std",
    "val_churn_rate_gap_pct",
]
display(summary[main_cols].round(4))
display(Image(filename=str(FIGURES / "05_baseline_metric_comparison.png"), width=1100))
"""
    )
    code(
        r"""
per_seed = pd.read_csv(TABLES / "baseline_per_seed.csv")
print("Metrik per seed (geometri & downstream):")
display(per_seed[["method_id", "seed", "silhouette_train", "davies_bouldin_train", "inertia_train",
                  "probe_roc_auc", "probe_f1", "effective_rank", "min_dim_std"]].round(4))

ari_pairs = []
for mid in ["B1", "B2", "B3"]:
    pairs = pd.read_csv(TABLES / f"ari_pairs_{mid}.csv")
    ari_pairs.append({
        "method_id": mid,
        "ari_mean": pairs["ari"].mean(),
        "ari_std": pairs["ari"].std(ddof=1),
        "ari_min": pairs["ari"].min(),
        "ari_pair_min": f"{pairs.loc[pairs['ari'].idxmin(), 'seed_a']}–{pairs.loc[pairs['ari'].idxmin(), 'seed_b']}",
        "ari_max": pairs["ari"].max(),
    })
display(pd.DataFrame(ari_pairs).round(4))
display(Image(filename=str(FIGURES / "08_ari_pairwise_heatmaps.png"), width=1150))
"""
    )
    md(
        r"""
### Ringkasan perbandingan (sementara, sebelum M1)

| Metrik | B1 Raw + K-Means | B2 PCA(10) + K-Means | B3 AE(8) + K-Means | Pemenang |
| :--- | ---: | ---: | ---: | :--- |
| Silhouette (Train, ↑) | 0,1195 | 0,1240 | **0,3587 ± 0,0644** | B3 |
| Davies-Bouldin (Train, ↓) | 2,3847 | 2,3239 | **1,1538 ± 0,1986** | B3 |
| ARI antar-seed (↑) | **1,0000** | 0,8761 | 0,3623 ± 0,3197 | B1 |
| Linear probe ROC-AUC (Val, ↑) | **0,8541** | 0,8226 | 0,8243 ± 0,0062 | B1 |
| Linear probe F1 (Val, ↑) | **0,5783** | 0,5347 | 0,5458 ± 0,0143 | B1 |
| Selisih churn antar klaster (Val, pp) | **37,73** | 37,53 | 22,78 | B1 |

**Pesan utama:** jika hanya melihat Silhouette/DBI, B3 tampak jauh unggul. Namun keunggulan geometri itu **tidak diikuti stabilitas** (ARI 0,36) maupun **utilitas risiko** (ROC-AUC/F1 di bawah B1), dan klaster B3 kurang terpisah menurut risiko. Sebaliknya B1 (fitur ter-scale) adalah baseline terkuat saat ini: sangat stabil dan paling informatif untuk risiko. Ini menegaskan pentingnya evaluasi berlapis sesuai PRD—dan menjadi standar yang harus dikalahkan oleh **M1 (Contrastive Encoder)** di Fase 3–4.
"""
    )

    # ------------------------------------------------------------------ Sensitivitas k
    md(
        r"""
## 5. Sensitivitas jumlah klaster $k=2\ldots8$

Silhouette/DBI dihitung pada Train untuk seed referensi 42; ARI dihitung pairwise antar 5 seed untuk setiap $k$ (B3 memakai latent hasil pelatihan seed masing-masing).
"""
    )
    code(
        r"""
k_sens = pd.read_csv(TABLES / "k_sensitivity.csv")
for mid in ["B1", "B2", "B3"]:
    print(f"\n{mid}")
    display(k_sens[k_sens["method_id"] == mid][["k", "silhouette_train", "davies_bouldin_train", "ari_mean", "ari_std", "ari_min", "ari_max"]].round(4))
display(Image(filename=str(FIGURES / "06_k_sensitivity.png"), width=1150))
"""
    )
    md(
        r"""
**Temuan sensitivitas $k$.**

- **B1:** ARI tinggi pada $k=2,3,5$ (≈ 0,999–1,000), tetapi turun pada $k=4$ (0,716), $k=6$ (0,883), dan $k \ge 7$ (0,63–0,66). Silhouette tertinggi justru pada $k=8$ (0,1220) tetapi ARI-nya hanya 0,634—memilih $k$ hanya dari Silhouette akan menghasilkan klaster yang tidak stabil.
- **B2:** pola serupa; ARI tinggi pada $k=2,3,4,6$, tetapi $k=5$ (0,876) dan $k=7$ (0,662) sensitif terhadap inisialisasi K-Means.
- **B3:** Silhouette tertinggi pada $k=2$ (0,586) dan menurun seiring $k$; ARI rata-rata **tidak pernah** melewati 0,422 (maksimum pada $k=3$) untuk semua $k$. Artinya ketidakstabilan B3 bukan artefak pilihan $k=5$, melainkan sifat ruang latent yang dihasilkan autoencoder.
- Tidak ada nilai $k$ yang membuat B3 stabil; **$k=5$ tetap dipertahankan** sebagai protokol utama yang adil untuk semua metode, dengan sensitivitas ini sebagai bukti bahwa kesimpulan tidak bergantung pada satu nilai $k$.
"""
    )

    # ------------------------------------------------------------------ Profil
    md(
        r"""
## 6. Profil risiko awal per klaster (seed 42, Validation)

K-Means di-fit pada Train; setiap baris Validation diberi klaster dengan `predict`. Profil di bawah bersifat preliminer (profil lengkap dan visualisasi UMAP ada di Fase 4).
"""
    )
    code(
        r"""
profiles = pd.read_csv(TABLES / "cluster_profiles.csv")
prof_cols = [
    "method_id", "risk_order", "kmeans_cluster", "n_train", "share_train_pct",
    "churn_rate_val_pct", "median_Age", "median_Balance", "mean_NumOfProducts",
    "share_NumOfProducts_3plus_pct", "share_Germany_pct", "share_Inactive_pct", "share_BalanceZero_pct",
]
for mid in ["B1", "B2", "B3"]:
    print(f"\n{mid} — diurutkan dari churn rate Validation terendah")
    display(profiles[profiles["method_id"] == mid][prof_cols].round(2))
display(Image(filename=str(FIGURES / "07_cluster_churn_profiles.png"), width=1150))
"""
    )
    md(
        r"""
**Interpretasi awal.**

- **B1/B2** membentuk lima segmen yang sangat mudah dibaca secara bisnis: (1) nasabah aktif dengan median saldo nol dan ~2 produk (churn 5–9%), (2) nasabah **tidak aktif** dengan median saldo nol dan ~2 produk (churn 9%), (3) nasabah **aktif** bersaldo positif dengan ~1 produk (churn 18%), (4) nasabah **tidak aktif** bersaldo positif dengan ~1 produk (churn **35%**), dan (5) segmen **usia senior** (median 58–59 tahun) dengan ~1,6 produk (churn **43%**). Segmentasi ini langsung dapat diterjemahkan menjadi prioritas retensi.
- **B3 (seed 42)** memecah klaster terutama menurut **Geography** dan **Balance**: empat klaster non-Germany (dua dengan median saldo nol dan ~2 produk, churn 9,7–12,0%; dua bersaldo positif dengan 1 produk, churn 21,6–23,4%) dan satu klaster Germany 100% (median saldo ≈ 119,7 ribu, ~1,5 produk, churn **32,5%**). Pemisahan keempat klaster non-Germany tidak sejelas B1/B2 dan berubah antar seed. Rentang churn antar klaster hanya 9,7%–32,5% (gap 22,8 pp), jauh lebih sempit dari B1/B2 (≈ 37,7 pp). Geometri latent AE sangat rapat, tetapi sumbu pemisahnya lebih didorong rekonstruksi fitur geografis dan saldo daripada risiko churn—dan sumbu itu berubah drastis antar seed.
"""
    )

    # ------------------------------------------------------------------ Penutup
    md(
        r"""
## 7. Kesimpulan Fase 2 & langkah menuju Fase 3

### Status baseline
- **Belum ada baseline yang unggul di semua metrik.** B3 menang pada Silhouette/DBI, B1 menang pada ARI, ROC-AUC, F1, dan pemisahan risiko antar klaster.
- **B2** tidak lebih baik dari B1 pada downstream maupun stabilitas; keunggulan Silhouette PCA 2D adalah artefak dimensi.
- Tidak ada *representation collapse* total pada B3 di seed referensi (std minimum latent Validation 0,658; effective rank 5,43 dari 8), tetapi stabilitas antar-seed buruk.

### Standar yang harus dikalahkan M1 (Fase 3–4)
1. **Stabilitas:** ARI pairwise antar 5 seed > 0,876 (B2) dan idealnya mendekati 1,000 (B1).
2. **Downstream:** ROC-AUC > 0,854 dan F1 > 0,578 (B1) pada Validation—dan nanti dikonfirmasi sekali pada Test di Fase 4.
3. **Geometri:** Silhouette/DBI sebaiknya lebih baik dari B1/B2, tetapi **tidak boleh** dibaca tanpa ARI dan probe.
4. **Interpretabilitas:** klaster harus punya profil risiko yang terpisah dan masuk akal secara domain.

### Catatan metodologis untuk Fase 3
- B3 menunjukkan bahwa autoencoder dapat “menghasilkan klaster yang cantik tetapi tidak stabil”. Untuk *contrastive encoder*, pantau variansi embedding, ARI antar-seed, dan konsistensi profil—bukan hanya loss NT-Xent.
- Linear probe B1 sudah cukup kuat (ROC-AUC 0,854). M1 harus membuktikan nilai tambah representasi kontrastif di atas fitur ter-scale, bukan hanya di atas autoencoder.
- **Test set masih terkunci.** Semua keputusan arsitektur/hyperparameter Fase 3 harus berbasis Train/Validation; Test dievaluasi sekali di Fase 4.

### Artefak Fase 2
- Tabel: `reports/phase2/tables/` (ringkasan, per-seed, sensitivitas `k`, sensitivitas PCA, ARI pairwise, riwayat AE, profil klaster).
- Gambar: `reports/phase2/figures/` (8 gambar).
- Artefak: `data/phase2/` (`embeddings/`, `clusters/`, `models/`, `pca.joblib`, `pca_metadata.json`, `experiment_metadata.json`).
- Laporan: `reports/phase2/phase2_report.md`.
- Validasi: `python scripts/validate_phase2.py`.
"""
    )

    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "title": "Fase 2 — Baseline B1, B2, B3",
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
