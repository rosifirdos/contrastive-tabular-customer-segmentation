# Contrastive Learning untuk Segmentasi Nasabah

[![GitHub](https://img.shields.io/badge/GitHub-rosifirdos%2Fcontrastive--tabular--customer--segmentation-181717?logo=github)](https://github.com/rosifirdos/contrastive-tabular-customer-segmentation)

Repositori eksperimen untuk PRD **“Pembelajaran Representasi Kontrastif pada Data Tabular Perbankan Campuran untuk Segmentasi Risiko dan Perilaku Nasabah”**.

**Repository:** <https://github.com/rosifirdos/contrastive-tabular-customer-segmentation>

**Status:** Fase 1 (Data & EDA) dan **Fase 2 (Baseline B1/B2/B3)** selesai. Fase 3–5 belum dijalankan.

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
│   └── phase2.yaml                  # protokol baseline, seed, PCA, Autoencoder, probe
├── data/
│   ├── raw/
│   │   ├── Churn_Modelling.csv      # dataset mentah (diunduh, diverifikasi SHA-256)
│   │   └── metadata.json            # sumber, checksum, ukuran, catatan
│   ├── processed/                   # artefak Fase 1 (split, X/y .npy, preprocessor)
│   └── phase2/
│       ├── embeddings/              # B1, B2 (seed 42), B3 (semua seed) — Train & Val
│       ├── clusters/                # label klaster Train & Val per metode × seed
│       ├── models/                  # bobot Autoencoder B3 per seed (5 × ±34 KB)
│       ├── pca.joblib               # PCA ter-fit hanya pada Train
│       ├── pca_metadata.json
│       └── experiment_metadata.json
├── notebooks/
│   ├── 01_eda_phase1.ipynb          # EDA tereksekusi + verifikasi pipeline
│   └── 02_baselines_phase2.ipynb    # analisis baseline tereksekusi + verifikasi ulang
├── reports/
│   ├── phase1/                      # laporan, 18 tabel, 8 gambar EDA
│   └── phase2/
│       ├── phase2_report.md         # laporan Fase 2
│       ├── tables/*.csv             # 18 tabel baseline, sensitivitas, ARI, AE, profil
│       └── figures/*.png            # 8 gambar analisis baseline
├── scripts/
│   ├── download_data.py             # unduh/verifikasi dataset mentah
│   ├── build_eda_notebook.py        # generator notebook EDA
│   ├── run_phase1.py                # orkestrasi Fase 1 end-to-end
│   ├── validate_phase1.py           # validasi artefak & anti-leakage Fase 1
│   ├── build_phase2_notebook.py     # generator notebook Fase 2
│   ├── run_phase2.py                # orkestrasi Fase 2 (eksperimen + notebook)
│   └── validate_phase2.py           # validasi artefak & konsistensi metrik Fase 2
├── src/
│   ├── config.py                    # loader YAML
│   ├── download.py                  # unduhan + SHA-256
│   ├── preprocessing.py             # split, ColumnTransformer, simpan/muat artefak
│   ├── evaluation.py                # K-Means, Silhouette/DBI, ARI pairwise, linear probe
│   ├── autoencoder.py               # baseline B3: arsitektur & pelatihan Autoencoder
│   └── baseline_experiment.py       # orkestrasi eksperimen Fase 2
├── requirements-phase1.txt
├── requirements-phase2.txt
└── README.md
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

## Memuat data & artefak untuk Fase 3–4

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
- `requirements-phase2.txt`: menambahkan **PyTorch CPU** untuk Autoencoder B3. Notebook Fase 2 membutuhkan `torch`.
- `umap-learn` dan dependensi visualisasi Fase 4 akan ditambahkan saat Fase 4 dimulai.
