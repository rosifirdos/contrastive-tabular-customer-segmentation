# Contrastive Learning untuk Segmentasi Nasabah

[![GitHub](https://img.shields.io/badge/GitHub-rosifirdos%2Fcontrastive--tabular--customer--segmentation-181717?logo=github)](https://github.com/rosifirdos/contrastive-tabular-customer-segmentation)

Repositori eksperimen untuk PRD **“Pembelajaran Representasi Kontrastif pada Data Tabular Perbankan Campuran untuk Segmentasi Risiko dan Perilaku Nasabah”**.

**Repository:** <https://github.com/rosifirdos/contrastive-tabular-customer-segmentation>

**Status:** Fase 1 (Data & EDA), **Fase 2 (Baseline B1/B2/B3)**, dan **Fase 3 (M1 Contrastive Encoder + ablasi)** selesai dan tervalidasi. Fase 4–5 belum dijalankan.

## Ringkasan Fase 3 — M1 Contrastive Encoder (SCARF + NT-Xent)

Metode utama **M1** dilatih *self-supervised* pada **`X_train` saja** tanpa label, lalu di-cluster dengan K-Means `k = 5` dan dievaluasi memakai protokol Fase 2 (5 seed `[42–46]`, geometri + ARI di Train, linear probe + profil di Validation). **Test set tidak dimuat dan tidak disentuh** di Fase 3.

- **Encoder:** MLP `18 → 256 → 128 → 64` (LayerNorm, SiLU, Dropout 0,1); projection head `64 → 64 → 32` hanya untuk loss NT-Xent; representasi `h` 64D untuk clustering & probe. 53.152 parameter, 60 epoch, AdamW (`lr=1e-3`, `wd=1e-4`), cosine annealing, 25 run (± 14 menit CPU).
- **Augmentasi SCARF-style:** korupsi pada level **10 grup fitur asli** (5 numerik + 5 blok one-hot); blok kategorikal disalin utuh dari baris donor pada batch yang sama sehingga one-hot tetap valid.
- **Konfigurasi utama *a priori*:** `M1_p04_t02` $(p=0,4;\ \tau=0,2)$; ablasi $p \in \{0,2;0,4;0,6\}$ pada $\tau=0,2$ dan $\tau \in \{0,1;0,2;0,5\}$ pada $p=0,4$.

| Family | Metode | Dim | Silhouette ↑ | Davies-Bouldin ↓ | ARI antar-seed ↑ | ROC-AUC (Val) ↑ | F1 (Val) ↑ | Gap churn Val (pp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | B1 Raw scaled | 18 | 0,1195 ± 0,0000 | 2,3847 ± 0,0000 | **1,0000 ± 0,0000** | 0,8541 | 0,5783 | 37,73 |
| Baseline | B2 PCA(10) | 10 | 0,1240 ± 0,0002 | 2,3239 ± 0,0002 | 0,8761 ± 0,1590 | 0,8226 | 0,5347 | 37,53 |
| Baseline | B3 Autoencoder(8) | 8 | **0,3587 ± 0,0644** | **1,1538 ± 0,1986** | 0,3623 ± 0,3197 | 0,8243 ± 0,0062 | 0,5458 ± 0,0143 | 22,78 |
| Contrastive | **M1 `p=0,4; τ=0,2` (utama)** | 64 | 0,0925 ± 0,0053 | 2,2708 ± 0,0667 | 0,2655 ± 0,0971 | **0,8624 ± 0,0059** | **0,5830 ± 0,0047** | **38,91** |
| Contrastive | M1 `p=0,2; τ=0,2` | 64 | 0,0880 ± 0,0043 | 2,3444 ± 0,1381 | 0,2499 ± 0,0894 | 0,8611 ± 0,0041 | 0,5831 ± 0,0103 | 30,86 |
| Contrastive | M1 `p=0,4; τ=0,1` | 64 | 0,1001 ± 0,0260 | 2,4286 ± 0,0696 | 0,2202 ± 0,1250 | 0,8601 ± 0,0025 | **0,5860 ± 0,0093** | 38,55 |
| Contrastive | M1 `p=0,4; τ=0,5` | 64 | 0,1134 ± 0,0083 | 2,3597 ± 0,1010 | 0,5584 ± 0,0743 | 0,8602 ± 0,0049 | 0,5743 ± 0,0135 | 21,99 |
| Contrastive | M1 `p=0,6; τ=0,2` | 64 | 0,1196 ± 0,0102 | 2,3189 ± 0,1356 | 0,5513 ± 0,0716 | 0,8538 ± 0,0016 | 0,5670 ± 0,0071 | 29,75 |

**Temuan kunci.**

- **Acceptance PRD terpenuhi pada *downstream*.** M1 utama mengalahkan B1 dan B2 pada **ROC-AUC dan F1** sekaligus: ROC-AUC 0,8624 vs 0,8541 (B1) / 0,8226 (B2); F1 0,5830 vs 0,5783 / 0,5347. ROC-AUC > B1 pada 5/5 seed, F1 > B1 pada 4/5 seed. Dua konfigurasi ablasi (`p=0,2; τ=0,2` dan `p=0,4; τ=0,1`) juga lulus ketat.
- **Stabilitas klaster adalah kelemahan M1.** ARI M1 utama 0,2655 ± 0,0971 (pasangan seed 0,111–0,398) jauh di bawah B1 (1,000), B2 (0,876), bahkan B3 (0,362); ARI tertinggi M1 hanya 0,5584. Tidak ada konfigurasi yang lulus lewat jalur stabilitas, dan sensitivitas $k=2\ldots8$ menunjukkan ARI tidak pernah melewati 0,27 — bukan artefak $k=5$.
- **Bukan *representation collapse*:** effective rank 34,46/64 dan std minimum dimensi > 0,003 pada semua seed; informasi risiko tetap paling terbaca oleh linear probe. Masalahnya adalah K-Means pada manifold latent halus, bukan kehilangan informasi.
- **Ablasi $p$ dan $\tau$ konsisten menunjukkan trade-off:** korupsi lebih berat ($p=0,6$) atau temperatur lebih besar ($\tau=0,5$) menaikkan ARI hingga ± 0,55 dan geometri, tetapi menurunkan F1 hingga di bawah B1 pada titik ekstrem. Setting tengah $(0,4;\ 0,2)$ adalah kompromi terbaik dan ditetapkan *a priori*.
- **Profil seed 42:** lima segmen dengan gradien usia (median 28 → 53 tahun) dan churn Validation 6,5% → 45,5% (gap 38,9 pp), tetapi komposisi klaster belum tentu sama pada seed lain karena ARI rendah.
- **Standar untuk Fase 4:** evaluasi Test sekali untuk B1/B2/B3 dan M1 utama, UMAP 2D, profil segmen lengkap, serta opsi stabilisasi clustering (HDBSCAN/ensemble) sebagai keterbatasan atau *future work*.

- **Laporan naratif:** [`reports/phase3/phase3_report.md`](reports/phase3/phase3_report.md)
- **Notebook tereksekusi:** [`notebooks/03_contrastive_phase3.ipynb`](notebooks/03_contrastive_phase3.ipynb)
- **Konfigurasi:** [`configs/phase3.yaml`](configs/phase3.yaml)
- **Tabel & gambar:** [`reports/phase3/tables/`](reports/phase3/tables/) · [`reports/phase3/figures/`](reports/phase3/figures/)
- **Artefak (embedding, label, model, metadata):** [`data/phase3/`](data/phase3/)

## Ringkasan Fase 2 — Baseline B1, B2, B3

Seluruh baseline dievaluasi dengan **split, 5 seed `[42–46]`, dan `k = 5` yang sama**. Metrik geometri (Silhouette, Davies-Bouldin) dan stabilitas (ARI pairwise antar-seed) dihitung pada **Train**; *linear probe* (Logistic Regression `class_weight="balanced"`) dan profil risiko dievaluasi pada **Validation**. **Test set tidak dimuat dan tidak disentuh** di Fase 2.

| ID | Metode (representasi → K-Means) | Dim | Silhouette ↑ | Davies-Bouldin ↓ | ARI antar-seed ↑ | ROC-AUC (Val) ↑ | F1 (Val) ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1** | Fitur ter-scale (Fase 1) → K-Means | 18 | 0,1195 ± 0,0000 | 2,3847 ± 0,0000 | **1,0000 ± 0,0000** | **0,8541** | **0,5783** |
| **B2** | PCA 10 komponen (96,30% varians Train) → K-Means | 10 | 0,1240 ± 0,0002 | 2,3239 ± 0,0002 | 0,8761 ± 0,1590 | 0,8226 | 0,5347 |
| **B3** | Autoencoder MSE (`18→64→32→8→32→64→18`) → K-Means | 8 | **0,3587 ± 0,0644** | **1,1538 ± 0,1986** | 0,3623 ± 0,3197 | 0,8243 ± 0,0062 | 0,5458 ± 0,0143 |

**Temuan kunci.**

- **Tidak ada baseline yang unggul di semua metrik.** B3 menang pada geometri latent (Silhouette/DBI) tetapi **paling tidak stabil** antar-seed (ARI 0,36; minimum 0,0005) dan *downstream*-nya di bawah B1.
- **B1 adalah baseline terkuat secara keseluruhan:** ARI 1,000, ROC-AUC 0,8541, F1 0,5783, dan lima segmen risiko dengan churn Validation 5,1%–42,9% (gap 37,7 pp).
- **B2 tidak mengungguli B1.** Silhouette tinggi pada PCA 2 komponen (0,334) adalah artefak dimensi: linear probe-nya justru terendah (ROC-AUC 0,803; F1 0,513).
- **B3 adalah peringatan metodologis:** klaster kompak di ruang latent tetapi sumbu pemisahnya berubah antar seed (dipengaruhi Geography/Balance; gap churn hanya 22,8 pp). Kualitas rekonstruksi juga sangat bergantung inisialisasi (best validation MSE 0,00064–0,00804).
- **Standar untuk M1 (Fase 3–4):** karena ARI B1 sudah 1,0, M1 wajib mengalahkan B1 pada *downstream* (ROC-AUC > 0,8541 atau F1 > 0,5783) dan juga B2, dengan tetap menjaga stabilitas.
- Sensitivitas $k=2\ldots8$ dan jumlah komponen PCA (2, 5, 8, 9, 10) dilaporkan lengkap di laporan; tidak ada $k$ yang membuat B3 stabil (ARI rata-rata maksimum 0,422 pada $k=3$).

- **Laporan naratif:** [`reports/phase2/phase2_report.md`](reports/phase2/phase2_report.md)
- **Notebook tereksekusi:** [`notebooks/02_baselines_phase2.ipynb`](notebooks/02_baselines_phase2.ipynb)
- **Konfigurasi:** [`configs/phase2.yaml`](configs/phase2.yaml)
- **Tabel & gambar:** [`reports/phase2/tables/`](reports/phase2/tables/) · [`reports/phase2/figures/`](reports/phase2/figures/)
- **Artefak (embedding, label, model):** [`data/phase2/`](data/phase2/)

## Ringkasan Fase 1 — Data & EDA

| Komponen | Hasil |
| :--- | :--- |
| Dataset | Bank Customer Churn Modelling — 10.000 × 14, publik, SHA-256 terverifikasi |
| Kualitas | 0 missing value, 0 duplikat; 3 kolom ID/PII dibuang |
| Target | `Exited` — 20,37% churn; split stratified 70/15/15 (7.000 / 1.500 / 1.500) |
| Fitur | 5 numerik + 5 kategorikal → **18 dimensi** setelah `RobustScaler` + one-hot |
| Anti-leakage | Imputer, scaler, encoder di-fit **hanya pada Train**; target tidak masuk fitur |
| Sinyal utama | `NumOfProducts` (non-monoton), `Age` (pola *inverted-U*), `Geography`, `IsActiveMember`; `Balance = 0` pada 36% nasabah |
| Keputusan scaler | `RobustScaler` dipilih setelah `QuantileTransformer(normal)` memetakan 36% `Balance = 0` ke nilai ekstrem −5,20 |

- **Laporan naratif:** [`reports/phase1/phase1_report.md`](reports/phase1/phase1_report.md)
- **Notebook EDA tereksekusi:** [`notebooks/01_eda_phase1.ipynb`](notebooks/01_eda_phase1.ipynb)
- **Konfigurasi:** [`configs/phase1.yaml`](configs/phase1.yaml)
- **PRD:** [`prd_contrastive_learning_segmentasi_nasabah.md`](prd_contrastive_learning_segmentasi_nasabah.md)

## Struktur repositori

```text
.
├── configs/
│   ├── phase1.yaml                  # seed, path, fitur, split, preprocessing
│   ├── phase2.yaml                  # protokol baseline, seed, PCA, Autoencoder, probe
│   └── phase3.yaml                  # protokol M1, grid (p, tau), encoder, ablasi, probe
├── data/
│   ├── raw/
│   │   ├── Churn_Modelling.csv      # dataset mentah (diunduh, diverifikasi SHA-256)
│   │   └── metadata.json            # sumber, checksum, ukuran, catatan
│   ├── processed/                   # artefak Fase 1 (split, X/y .npy, preprocessor)
│   ├── phase2/
│   │   ├── embeddings/              # B1, B2 (seed 42), B3 (semua seed) — Train & Val
│   │   ├── clusters/                # label klaster Train & Val per metode × seed
│   │   ├── models/                  # bobot Autoencoder B3 per seed (5 × ±34 KB)
│   │   ├── pca.joblib               # PCA ter-fit hanya pada Train
│   │   ├── pca_metadata.json
│   │   └── experiment_metadata.json
│   └── phase3/
│       ├── embeddings/              # 5 konfigurasi × 5 seed × Train/Val, 64D float32
│       ├── clusters/                # label K-Means Train & Val per konfigurasi × seed
│       ├── models/                  # 25 state dict encoder M1 (± 0,2 MB/run)
│       └── experiment_metadata.json
├── notebooks/
│   ├── 01_eda_phase1.ipynb          # EDA tereksekusi + verifikasi pipeline
│   ├── 02_baselines_phase2.ipynb    # analisis baseline tereksekusi + verifikasi ulang
│   └── 03_contrastive_phase3.ipynb  # analisis M1 + ablasi + verifikasi ulang
├── reports/
│   ├── phase1/                      # laporan, 18 tabel, 8 gambar EDA
│   ├── phase2/
│   │   ├── phase2_report.md         # laporan Fase 2
│   │   ├── tables/*.csv             # 18 tabel baseline, sensitivitas, ARI, AE, profil
│   │   └── figures/*.png            # 8 gambar analisis baseline
│   └── phase3/
│       ├── phase3_report.md         # laporan Fase 3
│       ├── tables/*.csv             # 20 tabel M1, ablasi, acceptance, profil, riwayat
│       └── figures/*.png            # 9 gambar analisis M1
├── scripts/
│   ├── download_data.py             # unduh/verifikasi dataset mentah
│   ├── build_eda_notebook.py        # generator notebook EDA
│   ├── run_phase1.py                # orkestrasi Fase 1 end-to-end
│   ├── validate_phase1.py           # validasi artefak & anti-leakage Fase 1
│   ├── build_phase2_notebook.py     # generator notebook Fase 2
│   ├── run_phase2.py                # orkestrasi Fase 2 (eksperimen + notebook)
│   ├── validate_phase2.py           # validasi artefak & konsistensi metrik Fase 2
│   ├── build_phase3_notebook.py     # generator notebook Fase 3
│   ├── run_phase3.py                # orkestrasi Fase 3 (eksperimen + notebook)
│   └── validate_phase3.py           # validasi artefak, reproduksi model, acceptance
├── src/
│   ├── config.py                    # loader YAML
│   ├── download.py                  # unduhan + SHA-256
│   ├── preprocessing.py             # split, ColumnTransformer, simpan/muat artefak
│   ├── evaluation.py                # K-Means, Silhouette/DBI, ARI pairwise, linear probe
│   ├── autoencoder.py               # baseline B3: arsitektur & pelatihan Autoencoder
│   ├── baseline_experiment.py       # orkestrasi eksperimen Fase 2
│   ├── contrastive.py               # M1: SCARF, encoder, NT-Xent, pelatihan deterministik
│   └── contrastive_experiment.py    # orkestrasi eksperimen Fase 3 (25 run + analisis)
├── requirements-phase1.txt
├── requirements-phase2.txt
└── README.md
```

## Menjalankan ulang Fase 3

Prasyarat: dependensi Fase 1 + PyTorch CPU (sama dengan Fase 2).

```bash
pip install -r requirements-phase2.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Eksperimen penuh (25 pelatihan encoder) + bangun & eksekusi notebook (± 14 menit di CPU)
python scripts/run_phase3.py

# Hanya bangun ulang + eksekusi notebook dari artefak tersimpan (± 15 detik)
python scripts/run_phase3.py --skip-experiment

# Validasi otomatis: anti-leakage, reproduksi 25 model, metrik, ARI, ablasi, acceptance
python scripts/validate_phase3.py
```

`run_phase3.py` akan:

1. memuat `X_train`/`X_val` (Test tidak dimuat) dan menjalankan 5 konfigurasi M1 × 5 seed `[42–46]`;
2. menyimpan embedding 64D, label klaster, bobot encoder, tabel, dan 9 gambar;
3. membangun ulang `notebooks/03_contrastive_phase3.ipynb` dan mengeksekusinya sehingga output tersimpan.

Untuk menjalankan notebook secara interaktif:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/03_contrastive_phase3.ipynb
```

## Menjalankan ulang Fase 2

Prasyarat: dependensi Fase 1 + PyTorch CPU.

```bash
pip install -r requirements-phase2.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Eksperimen penuh + bangun & eksekusi notebook (± 5 menit di CPU)
python scripts/run_phase2.py

# Hanya bangun ulang + eksekusi notebook dari artefak tersimpan (± 20 detik)
python scripts/run_phase2.py --skip-experiment

# Validasi otomatis artefak, metrik, dan anti-leakage
python scripts/validate_phase2.py
```

`run_phase2.py` akan:

1. memuat `X_train`/`X_val` (Test tidak dimuat) dan menjalankan B1, B2, B3 untuk 5 seed;
2. menyimpan embedding, label klaster, model Autoencoder, PCA, tabel, dan gambar;
3. membangun ulang `notebooks/02_baselines_phase2.ipynb` dan mengeksekusinya sehingga output tersimpan.

Untuk menjalankan notebook secara interaktif:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/02_baselines_phase2.ipynb
```

## Menjalankan ulang Fase 1

Prasyarat: Python 3.10+.

```bash
pip install -r requirements-phase1.txt
python scripts/run_phase1.py
python scripts/validate_phase1.py
```

`run_phase1.py` akan:

1. mengunduh (bila perlu) dan memverifikasi SHA-256 dataset mentah;
2. menjalankan split + fit preprocessing pada Train dan menyimpan artefak;
3. membangun ulang notebook dari `scripts/build_eda_notebook.py`;
4. mengeksekusi notebook dan menyimpan tabel, gambar, serta output di `notebooks/01_eda_phase1.ipynb` dan `reports/phase1/`.

Untuk menjalankan notebook secara interaktif:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda_phase1.ipynb
```

Atau buka notebook di Jupyter/VS Code dan pilih kernel Python yang memiliki dependensi terkait.

## Memuat data & artefak untuk Fase 4

```python
import numpy as np
from src.config import load_config, project_path
from src.preprocessing import load_processed_splits

cfg = load_config("configs/phase1.yaml")
data = load_processed_splits(project_path(cfg, cfg["paths"]["processed_dir"]))

X_train, y_train = data["X_train"], data["y_train"]   # (7000, 18)
X_val, y_val = data["X_val"], data["y_val"]           # (1500, 18)
X_test, y_test = data["X_test"], data["y_test"]       # (1500, 18) — terkunci sampai Fase 4
feature_names = data["feature_names"]

# Contoh embedding baseline Fase 2 (latent Autoencoder seed 42)
Z_b3_train = np.load("data/phase2/embeddings/B3_train.npy")   # (7000, 8)
Z_b3_val = np.load("data/phase2/embeddings/B3_val.npy")       # (1500, 8)

# Contoh embedding M1 utama Fase 3 (p=0.4, tau=0.2, seed 42)
Z_m1_train = np.load("data/phase3/embeddings/M1_M1_p04_t02_seed42_train.npy")  # (7000, 64)
Z_m1_val = np.load("data/phase3/embeddings/M1_M1_p04_t02_seed42_val.npy")      # (1500, 64)
```

Aturan yang harus dijaga di fase berikutnya:

- Jangan mengubah split atau melakukan fit ulang scaler/encoder pada Val/Test.
- Jangan memakai `y_train`/`y_val`/`y_test` saat pelatihan encoder self-supervised.
- Augmentasi SCARF sebaiknya diterapkan pada level fitur asli/kelompok one-hot, bukan per dummy one-hot.
- Hindari jitter Gaussian pada `Balance` (lonjakan nol 36%) dan `Age` (batas domain).
- Gunakan `class_weight="balanced"` (atau setara) untuk linear probe dan laporkan ROC-AUC serta F1.
- Gunakan modul `src/evaluation.py` dan protokol yang sama dengan Fase 2 agar perbandingan adil.
- **Test set tetap terkunci sampai Fase 4.**

## Catatan dependensi

- `requirements-phase1.txt`: dependensi Fase 1 (NumPy, pandas, scikit-learn, matplotlib, seaborn, Jupyter tooling).
- `requirements-phase2.txt`: menambahkan **PyTorch CPU** untuk Autoencoder B3 dan encoder kontrastif M1. Notebook Fase 2 dan Fase 3 membutuhkan `torch`.
- `umap-learn` dan dependensi visualisasi Fase 4 akan ditambahkan saat Fase 4 dimulai.
