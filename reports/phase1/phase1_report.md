# Laporan Fase 1 — Data & EDA

**PRD:** *Pembelajaran Representasi Kontrastif pada Data Tabular Perbankan Campuran untuk Segmentasi Risiko dan Perilaku Nasabah*
**Tanggal eksekusi:** 20 Desember 2026
**Konfigurasi:** `configs/phase1.yaml` (seed = 42)
**Notebook:** [`notebooks/01_eda_phase1.ipynb`](../../notebooks/01_eda_phase1.ipynb)

---

## 1. Ringkasan eksekutif

| Aspek | Hasil |
| :--- | :--- |
| Dataset | Bank Customer Churn Modelling, **10.000 baris × 14 kolom**; SHA-256 terverifikasi |
| Kualitas data | **0 missing value**, **0 duplikat** (persis maupun fitur+target) |
| Fitur model | 10 fitur masukan: 5 numerik + 5 kategorikal; 3 kolom ID/PII dibuang |
| Target | `Exited`: 2.037 churn (**20,37%**) vs 7.963 tidak churn (79,63%) |
| Split | Stratified **70/15/15** → 7.000 / 1.500 / 1.500; churn 20,37% / 20,40% / 20,33% |
| Dimensi terproses | 10 fitur → **18 dimensi** (`RobustScaler` + one-hot encoding), `float32` |
| Preprocessing | `SimpleImputer` + `RobustScaler` (numerik); `SimpleImputer` + `OneHotEncoder` (kategorikal); **di-fit hanya pada Train** |
| Sinyal risiko terkuat | `NumOfProducts` (Cramér's V 0,388), `Age` (Spearman ρ 0,324), `Geography` (V 0,174), `IsActiveMember` (V 0,156) |
| Temuan penting | Pola churn **non-linear/non-monoton** pada Age dan NumOfProducts; `Balance = 0` pada **36,17%** nasabah adalah kelompok perilaku tersendiri |
| Keputusan scaler | **`RobustScaler`** dipilih setelah `QuantileTransformer(normal)` terbukti memetakan 36,2% `Balance = 0` ke nilai ekstrem −5,20 |

---

## 2. Dataset & provenansi

- **Nama:** Bank Customer Churn Modelling (dataset publik untuk edukasi/riset, bukan data nasabah asli).
- **Sumber Kaggle:** <https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling>
- **Mirror unduhan:** `https://raw.githubusercontent.com/sharmaroshan/Churn-Modelling-Dataset/master/Churn_Modelling.csv`
- **Ukuran file:** 684.858 byte
- **SHA-256:** `3996cd1fa372e0db0cd9c0ebac35bbd4e8e3c65fb942bb010c826e7b1eeef0a0`
- **Metadata:** [`data/raw/metadata.json`](../../data/raw/metadata.json)

Dataset menyediakan data demografis dan hubungan perbankan (skor kredit, usia, masa tenor, saldo, jumlah produk, kartu kredit, status keaktifan, gaji estimasi, geografi, gender) beserta label churn `Exited`.

### Peran kolom

| Kelompok | Kolom | Perlakuan |
| :--- | :--- | :--- |
| ID / PII | `RowNumber`, `CustomerId`, `Surname` | **Dibuang**; tidak masuk split CSV maupun fitur |
| Numerik | `CreditScore`, `Age`, `Tenure`, `Balance`, `EstimatedSalary` | Imputasi median → `RobustScaler` |
| Kategorikal | `Geography`, `Gender`, `NumOfProducts`, `HasCrCard`, `IsActiveMember` | Imputasi modus → one-hot encoding |
| Target | `Exited` | Disembunyikan dari encoder; hanya untuk split stratifikasi, EDA, dan validasi eksternal |

`NumOfProducts`, `HasCrCard`, dan `IsActiveMember` diperlakukan sebagai kategorikal karena bersifat diskret/nominal kardinalitas rendah (1–4 dan 2 nilai), bukan besaran kontinu.

---

## 3. Audit kualitas data

| Pemeriksaan | Hasil |
| :--- | :--- |
| Missing value | 0 sel (0,000%) di seluruh 14 kolom |
| Duplikat persis | 0 baris |
| Duplikat pada fitur + target | 0 baris |
| `CustomerId` unik | 10.000 / 10.000 |
| `Surname` unik | 2.932 / 10.000 (kardinalitas tinggi, berisiko *shortcut*) |
| Rentang `CreditScore` | 350–850 |
| Rentang `Age` | 18–92 tahun |
| Rentang `Tenure` | 0–10 tahun |
| Rentang `Balance` | 0–250.898,09 |
| Rentang `EstimatedSalary` | 11,58–199.992,48 |

Karena tidak ada missing value, imputer tidak mengubah data pada dataset ini, tetapi tetap dipasang sebagai pengaman agar pipeline siap untuk data baru.

---

## 4. Distribusi target

| Kelas | Jumlah | Persentase |
| :--- | ---: | ---: |
| Tidak churn (0) | 7.963 | 79,63% |
| Churn (1) | 2.037 | 20,37% |

Rasio mayoritas:minoritas = **3,91 : 1**. Konsekuensinya:

- split wajib **stratified**;
- metrik utama harus ROC-AUC dan F1, bukan accuracy;
- linear probe disarankan memakai `class_weight="balanced"` (atau setara) pada Fase 4.

![Distribusi target](figures/01_target_distribution.png)

---

## 5. Fitur numerik

### 5.1 Statistik & skewness

| Fitur | Mean | Std | Min | Median | Maks | Skewness | Kurtosis | % nol | Outlier IQR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `CreditScore` | 650,53 | 96,65 | 350 | 652 | 850 | −0,072 | −0,426 | 0,00% | 15 (0,15%) |
| `Age` | 38,92 | 10,49 | 18 | 37 | 92 | **1,011** | 1,395 | 0,00% | 359 (3,59%) |
| `Tenure` | 5,01 | 2,89 | 0 | 5 | 10 | 0,011 | −1,165 | 4,13% | 0 |
| `Balance` | 76.485,89 | 62.397,41 | 0 | 97.198,54 | 250.898,09 | −0,141 | −1,489 | **36,17%** | 0 |
| `EstimatedSalary` | 100.090,24 | 57.510,49 | 11,58 | 100.193,92 | 199.992,48 | 0,002 | −1,182 | 0,00% | 0 |

**Temuan.**

- **Age** adalah satu-satunya fitur kontinu dengan kemiringan berarti (skew ≈ 1,01; ekor kanan hingga 92 tahun). Outlier IQR-nya (3,59%) adalah nasabah senior yang valid → **tidak dihapus**.
- **CreditScore, Tenure, EstimatedSalary** hampir simetris. Outlier `CreditScore` hanya 0,15% dan valid secara domain (skor rendah).
- **Balance** sangat *zero-inflated*: 36,17% bernilai nol dan sisanya terpusat di kisaran saldo positif, sehingga **mean (76.485,89) jauh di bawah median (97.198,54)** dengan std besar. Mean dan std menyesatkan bila dibaca tanpa porsi nol.
- Klaim PRD bahwa fitur numerik "berskala miring" **hanya sebagian terbukti** di dataset ini: yang menonjol adalah ekor kanan Age dan tumpukan nol Balance, bukan kemiringan semua fitur.

![Distribusi numerik](figures/02_numeric_distributions.png)

### 5.2 Pola non-linear: usia dan saldo nol

| Kelompok usia | n | % data | Churn rate |
| :--- | ---: | ---: | ---: |
| 18–30 | 1.968 | 19,68% | 7,52% |
| 31–40 | 4.451 | 44,51% | 12,09% |
| 41–50 | 2.320 | 23,20% | 33,97% |
| 51–60 | 797 | 7,97% | **56,21%** |
| 61+ | 464 | 4,64% | 24,78% |

| Kelompok saldo | n | % data | Churn rate |
| :--- | ---: | ---: | ---: |
| `Balance = 0` | 3.617 | 36,17% | **13,82%** |
| `Balance > 0` | 6.383 | 63,83% | **24,08%** |

**Interpretasi domain.**

- Churn naik tajam hingga kelompok **51–60 tahun**, lalu **turun** pada 61+ (*inverted-U*). Ini menjelaskan mengapa Spearman Age hanya moderat (0,324) meskipun fitur ini sangat informatif.
- Nasabah bersaldo nol memiliki churn rate lebih rendah. Saldo nol bukan sekadar "nilai kecil", melainkan segmen perilaku tersendiri yang harus muncul dalam profil klaster Fase 4.

![Kelompok usia dan saldo nol](figures/03_age_balance_churn.png)

---

## 6. Fitur kategorikal

| Fitur | Kategori | n | % data | Churn rate |
| :--- | :--- | ---: | ---: | ---: |
| `Geography` | France | 5.014 | 50,14% | 16,15% |
| | Germany | 2.509 | 25,09% | **32,44%** |
| | Spain | 2.477 | 24,77% | 16,67% |
| `Gender` | Female | 4.543 | 45,43% | 25,07% |
| | Male | 5.457 | 54,57% | 16,46% |
| `NumOfProducts` | 1 | 5.084 | 50,84% | 27,71% |
| | 2 | 4.590 | 45,90% | 7,58% |
| | 3 | 266 | 2,66% | **82,71%** |
| | 4 | 60 | 0,60% | **100,00%** |
| `HasCrCard` | 0 | 2.945 | 29,45% | 20,81% |
| | 1 | 7.055 | 70,55% | 20,18% |
| `IsActiveMember` | 0 | 4.849 | 48,49% | **26,85%** |
| | 1 | 5.151 | 51,51% | 14,27% |

**Temuan.**

- **Germany** memiliki churn rate sekitar dua kali France/Spain.
- **NumOfProducts** sangat non-monoton: 1 produk 27,7%, 2 produk 7,6%, 3 produk 82,7%, 4 produk 100%. Hubungan ini tidak akan tertangkap baik oleh satu koefisien linear.
- Nasabah **tidak aktif** churn hampir dua kali lipat nasabah aktif.
- **HasCrCard** hampir tidak membedakan churn (20,81% vs 20,18%).
- Kategori `NumOfProducts = 4` hanya 60 nasabah; pada split train/val/test jumlahnya sangat kecil sehingga metrik per kategori ini harus dibaca hati-hati.

![Churn rate per kategori](figures/04_categorical_churn_rates.png)

---

## 7. Korelasi & asosiasi

### 7.1 Numerik + target

| Fitur | Pearson dengan `Exited` | Spearman dengan `Exited` |
| :--- | ---: | ---: |
| `Age` | 0,285 | **0,324** |
| `Balance` | 0,119 | 0,111 |
| `CreditScore` | −0,027 | −0,023 |
| `Tenure` | −0,014 | −0,014 |
| `EstimatedSalary` | 0,012 | 0,012 |

Korelasi absolut terbesar **antar fitur numerik** hanya **0,033** (`Age`–`Balance`); tidak ada multikolinearitas numerik yang perlu di-drop.

![Korelasi numerik](figures/05_numeric_correlation_heatmap.png)

### 7.2 Kategorikal + target (Cramér's V)

| Fitur | Cramér's V dengan `Exited` |
| :--- | ---: |
| `NumOfProducts` | **0,388** |
| `Geography` | 0,174 |
| `IsActiveMember` | 0,156 |
| `Gender` | 0,107 |
| `HasCrCard` | 0,007 |

Asosiasi antar fitur kategorikal seluruhnya lemah (V ≤ 0,05).

![Asosiasi target](figures/06_target_associations.png)

### 7.3 Fitur one-hot dengan target

Korelasi Pearson fitur one-hot dengan `Exited` (10 teratas, lihat [`onehot_target_correlation.csv`](tables/onehot_target_correlation.csv)):

| Fitur ter-encode | Korelasi |
| :--- | ---: |
| `NumOfProducts_2` | −0,292 |
| `NumOfProducts_3` | 0,256 |
| `NumOfProducts_1` | 0,185 |
| `Geography_Germany` | 0,173 |
| `IsActiveMember_1` | −0,156 |
| `IsActiveMember_0` | 0,156 |
| `NumOfProducts_4` | 0,154 |
| `Gender_Female` | 0,107 |
| `Gender_Male` | −0,107 |
| `Geography_France` | −0,105 |

Terlihat bahwa kategori `NumOfProducts` bergerak dengan arah berbeda-beda; representasi one-hot lebih tepat daripada memaksakan satu skor numerik linear.

---

## 8. Keputusan pra-pemrosesan: mengapa `RobustScaler`?

Perbandingan di-fit **hanya pada Train (7.000 baris)**:

| Fitur | Skew asli | Skew `RobustScaler` | Skew `QuantileTransformer(normal)` | Nilai nol → Robust | Nilai nol → Quantile |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CreditScore` | −0,071 | −0,071 | **1,428** | – | – |
| `Age` | 1,033 | 1,033 | −0,185 | – | – |
| `Tenure` | 0,015 | 0,015 | 0,127 | −1,000 | **−5,199** |
| `Balance` | −0,139 | −0,139 | −0,456 | **−0,758** | **−5,199** |
| `EstimatedSalary` | 0,012 | 0,012 | −0,002 | – | – |

**Alasan memilih `RobustScaler`:**

1. **Balance zero-inflated.** `QuantileTransformer(output_distribution="normal")` memetakan seluruh **2.536 nasabah bersaldo nol di Train (36,23%)** ke satu nilai ekstrem **−5,199**, menciptakan *point mass* buatan yang jauh dari sebaran lainnya. `RobustScaler` menempatkan nol di **−0,758**, berdekatan dengan saldo positif rendah, sehingga struktur asli terjaga.
2. **Fitur diskret/ber-tie.** `CreditScore` hanya memiliki 460 nilai unik; transformasi kuantil-normal justru menaikkan skewness dari −0,071 menjadi **1,428**. `RobustScaler` mempertahankan skewness asli.
3. **Skewness asli terbatas.** Selain Age (≈ 1,03), fitur kontinu hampir simetris; outlier Age valid secara domain. `RobustScaler` cukup tahan outlier tanpa mengubah bentuk distribusi secara artifisial.
4. Opsi `quantile_normal` tetap tersedia di `src/preprocessing.py` dan config untuk kebutuhan ablasi di fase berikutnya.

![Perbandingan scaling](figures/07_scaling_comparison.png)

---

## 9. Split & pipeline pra-pemrosesan

### 9.1 Split stratified

| Split | n | Proporsi | Churn | Churn rate |
| :--- | ---: | ---: | ---: | ---: |
| Train | 7.000 | 70,00% | 1.426 | 20,371% |
| Validation | 1.500 | 15,00% | 306 | 20,400% |
| Test | 1.500 | 15,00% | 305 | 20,333% |

Split dilakukan **sebelum** fit imputer/scaler/encoder. File split mentah disimpan **tanpa** `RowNumber`, `CustomerId`, dan `Surname`.

### 9.2 Pipeline

```text
Fitur masukan (10):
  numerik (5)     → SimpleImputer(median) → RobustScaler
  kategorikal (5) → SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown="ignore")

Train (7.000)  → fit + transform → X_train.npy (7000, 18), y_train.npy
Val   (1.500)  → transform      → X_val.npy   (1500, 18), y_val.npy
Test  (1.500)  → transform      → X_test.npy  (1500, 18), y_test.npy
```

18 fitur keluaran:

- numerik: `CreditScore`, `Age`, `Tenure`, `Balance`, `EstimatedSalary` (5)
- one-hot: `Geography_{France,Germany,Spain}` (3), `Gender_{Female,Male}` (2), `NumOfProducts_{1,2,3,4}` (4), `HasCrCard_{0,1}` (2), `IsActiveMember_{0,1}` (2) → total 13

### 9.3 Hasil pemeriksaan anti-leakage

| Pemeriksaan | Hasil |
| :--- | :--- |
| Bentuk `X_train` / `X_val` / `X_test` | (7000, 18) / (1500, 18) / (1500, 18) |
| Dtype matriks fitur | `float32` |
| Semua nilai finite (tanpa NaN/Inf) | Ya |
| Target `Exited` ada di fitur? | Tidak |
| Kolom ID/PII ada di fitur? | Tidak |
| Split disjoint & mencakup 10.000 baris | Ya |
| Preprocessor di-fit hanya pada Train | Ya — `X_train` (7.000 baris), tanpa target |
| `center_` / `scale_` scaler | Sama dengan median/IQR Train; berbeda dari median/IQR seluruh data |
| Reproduksi `transform` dari artefak | `X_train` dan `X_val` cocok dengan array tersimpan |

---

## 10. Cek cepat varians PCA (konteks baseline B2)

PCA di-fit pada `X_train` terproses (18 dimensi):

| Ambang varians | Jumlah komponen |
| :--- | ---: |
| ≥ 80% | 8 dari 18 (83,6%) |
| ≥ 90% | 9 dari 18 (90,5%) |
| ≥ 95% | 10 dari 18 (96,3%) |

Dua komponen pertama hanya menjelaskan **28,26%** varians. Jadi PCA 2D tidak akan menjadi representasi yang adil untuk baseline B2; Fase 2 sebaiknya menguji beberapa jumlah komponen (misal 2, 5, 8, 9, 10) dan melaporkan kurva metrik terhadap jumlah komponen.

![Varians kumulatif PCA](figures/08_pca_cumulative_variance.png)

---

## 11. Implikasi untuk Fase 2–4

1. **SCARF augmentation harus menghormati struktur fitur.** Lakukan penggantian pada level fitur asli/kelompok one-hot (mis. seluruh grup `Geography_*`), bukan per dummy one-hot, agar pasangan positif tetap semantik.
2. **Hindari Gaussian jitter pada fitur keuangan.** `Balance` memiliki tumpukan nol 36% dan batas domain ≥ 0; `Age` ≥ 18. Marginal sampling (SCARF) lebih aman daripada jitter yang bisa menghasilkan saldo/usia negatif.
3. **Evaluasi tidak cukup dengan Silhouette.** Pola non-linear Age/NumOfProducts dan klaster risiko ekstrem (3–4 produk) membuat metrik geometri bisa menyesatkan; wajib disandingkan dengan ARI stabilitas, linear probe (ROC-AUC/F1), dan profil risiko segmen.
4. **Downstream probe:** gunakan `class_weight="balanced"` atau setara, laporkan ROC-AUC dan F1, dan evaluasi pada test set yang belum pernah dilihat.
5. **Baseline PCA** perlu rentang komponen, bukan hanya 2D.
6. **Baseline B3 Autoencoder** nantinya memakai input 18 dimensi yang sama, dengan split dan seed yang sama, agar perbandingan adil.

---

## 12. Artefak & reproduksi

### Perintah

```bash
pip install -r requirements-phase1.txt
python scripts/run_phase1.py       # unduh/verifikasi → split & preprocessing → bangun & eksekusi notebook
python scripts/validate_phase1.py  # validasi otomatis artefak & anti-leakage
```

### Artefak utama

| Path | Isi |
| :--- | :--- |
| `data/raw/Churn_Modelling.csv` | Dataset mentah |
| `data/raw/metadata.json` | Sumber, SHA-256, ukuran, catatan lisensi |
| `data/processed/splits/{train,val,test}.csv` | Split mentah tanpa ID/PII |
| `data/processed/X_{train,val,test}.npy`, `y_{train,val,test}.npy` | Matriks siap pakai Fase 2–4 |
| `data/processed/preprocessor.joblib` | Preprocessor ter-fit |
| `data/processed/feature_names.json`, `preprocessing_metadata.json` | Skema & metadata |
| `notebooks/01_eda_phase1.ipynb` | Notebook EDA tereksekusi (tabel, gambar, narasi) |
| `reports/phase1/tables/*.csv` | 18 tabel ringkasan EDA & validasi |
| `reports/phase1/figures/*.png` | 8 gambar EDA |
| `reports/phase1/phase1_report.md` | Laporan ini |

---

## 13. Keterbatasan & catatan kritis

- Dataset ini adalah dataset publik **edukasi/riset** yang banyak dipakai di literatur churn; karakteristiknya bisa berbeda dari data perbankan nyata (mis. `NumOfProducts = 4` yang 100% churn patut dicurigai sebagai artefak sintetis/data generation). Temuan tidak boleh digeneralisasi langsung ke portofolio bank nyata tanpa validasi eksternal.
- Analisis ini **deskriptif**, bukan kausal. Asosiasi `Geography → churn` atau `Age → churn` belum tentu bertahan setelah kontrol faktor lain.
- EDA memakai label target untuk menghitung churn rate per kategori dan korelasi target. Itu sah untuk eksplorasi, tetapi tidak ada statistik target yang masuk ke preprocessor atau array fitur.
- Outlier tidak dihapus; keputusan ini konservatif untuk domain perbankan, tetapi performa model tetap perlu diuji dengan/tanpa penanganan outlier di fase berikutnya.
- UMAP, clustering, dan metrik Silhouette/DBI/ARI belum dihitung di Fase 1; itu bagian Fase 2–4.
- Evaluasi satu dataset belum cukup untuk klaim generalisasi; keterbatasan ini perlu ditulis eksplisit di paper.
