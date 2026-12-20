# Contrastive Learning untuk Segmentasi Nasabah

[![GitHub](https://img.shields.io/badge/GitHub-rosifirdos%2Fcontrastive--tabular--customer--segmentation-181717?logo=github)](https://github.com/rosifirdos/contrastive-tabular-customer-segmentation)

Repositori eksperimen untuk PRD **“Pembelajaran Representasi Kontrastif pada Data Tabular Perbankan Campuran untuk Segmentasi Risiko dan Perilaku Nasabah”**.

**Repository:** <https://github.com/rosifirdos/contrastive-tabular-customer-segmentation>

**Status:** Fase 1 (Data & EDA) selesai. Fase 2–5 belum dijalankan.

## Ringkasan Fase 1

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
│   └── phase1.yaml                  # seed, path, fitur, split, preprocessing
├── data/
│   ├── raw/
│   │   ├── Churn_Modelling.csv      # dataset mentah (diunduh, diverifikasi SHA-256)
│   │   └── metadata.json            # sumber, checksum, ukuran, catatan
│   └── processed/
│       ├── splits/{train,val,test}.csv   # split mentah tanpa ID/PII
│       ├── X_{train,val,test}.npy        # (7000|1500|1500, 18), float32
│       ├── y_{train,val,test}.npy
│       ├── preprocessor.joblib           # ter-fit hanya pada Train
│       ├── feature_names.json
│       └── preprocessing_metadata.json
├── notebooks/
│   └── 01_eda_phase1.ipynb          # EDA tereksekusi + verifikasi pipeline
├── reports/phase1/
│   ├── phase1_report.md             # laporan Fase 1
│   ├── tables/*.csv                 # 18 tabel EDA/validasi
│   └── figures/*.png                # 8 gambar EDA
├── scripts/
│   ├── download_data.py             # unduh/verifikasi dataset mentah
│   ├── build_eda_notebook.py        # generator notebook EDA
│   ├── run_phase1.py                # orkestrasi Fase 1 end-to-end
│   └── validate_phase1.py           # validasi artefak & anti-leakage
├── src/
│   ├── config.py                    # loader YAML
│   ├── download.py                  # unduhan + SHA-256
│   └── preprocessing.py             # split, ColumnTransformer, simpan/muat artefak
├── requirements-phase1.txt
└── README.md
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

Atau buka `notebooks/01_eda_phase1.ipynb` di Jupyter/VS Code dan pilih kernel Python yang memiliki `requirements-phase1.txt`.

## Memuat data untuk Fase 2–4

```python
from src.config import load_config, project_path
from src.preprocessing import load_processed_splits

cfg = load_config("configs/phase1.yaml")
data = load_processed_splits(project_path(cfg, cfg["paths"]["processed_dir"]))

X_train, y_train = data["X_train"], data["y_train"]   # (7000, 18)
X_val, y_val = data["X_val"], data["y_val"]           # (1500, 18)
X_test, y_test = data["X_test"], data["y_test"]       # (1500, 18)
feature_names = data["feature_names"]
```

Aturan yang harus dijaga di fase berikutnya:

- Jangan mengubah split atau melakukan fit ulang scaler/encoder pada Val/Test.
- Jangan memakai `y_train`/`y_val`/`y_test` saat pelatihan encoder self-supervised.
- Augmentasi SCARF sebaiknya diterapkan pada level fitur asli/kelompok one-hot, bukan per dummy one-hot.
- Gunakan `class_weight="balanced"` (atau setara) untuk linear probe dan laporkan ROC-AUC serta F1.

## Catatan dependensi

`requirements-phase1.txt` hanya memuat dependensi Fase 1. `torch`, `umap-learn`, dan dependensi fase berikutnya akan ditambahkan saat Fase 3–4 dimulai. Notebook Fase 1 tidak membutuhkan PyTorch maupun UMAP.
