# Product Requirements Document (PRD)
## Pembelajaran Representasi Kontrastif pada Data Tabular Perbankan Campuran untuk Segmentasi Risiko dan Perilaku Nasabah

| Atribut Dokumen | Detail |
| :--- | :--- |
| **Versi** | 1.0 |
| **Kategori Mata Kuliah** | Sistem Cerdas — Topik 4: Algoritma *Learning* |
| **Domain** | Perbankan / *Financial Tabular Data* |
| **Metode Utama** | *Self-Supervised Contrastive Learning* (SCARF-style / NT-Xent) |
| **Target Luaran** | Paper ilmiah + repositori eksperimen Python yang *reproducible* |

---

## 1. Latar Belakang & Rumusan Masalah
Pendekatan segmentasi nasabah konvensional (misalnya K-Means atau GMM langsung pada fitur mentah/PCA) sering gagal menangkap interaksi non-linear antara atribut numerik berskala miring (saldo, limit kredit, pendapatan) dan atribut kategorikal (pekerjaan, status pinjaman, produk yang dimiliki). Akibatnya, klaster yang terbentuk kerap tidak stabil antar *random seed* dan kurang bermakna secara bisnis maupun risiko.

**Rumusan Masalah:**
1. Apakah ruang laten hasil *contrastive learning* pada data tabular campuran mampu menghasilkan segmen nasabah yang lebih terpisah dan stabil dibandingkan PCA + K-Means dan Autoencoder + K-Means?
2. Sejauh mana representasi laten tersebut mempertahankan informasi risiko (*downstream utility*) ketika diuji dengan *linear probe* untuk prediksi *churn* atau gagal bayar?
3. Strategi augmentasi tabular mana (mis. *feature corruption/masking* vs *Gaussian jitter*) yang tidak merusak konsistensi semantik fitur keuangan?

---

## 2. Tujuan & Non-Tujuan (Scope)

### 2.1 Tujuan Utama
- Membangun *pipeline* eksperimen *end-to-end* untuk *tabular contrastive representation learning* (MLP *encoder* + *projection head* + *NT-Xent/InfoNCE loss*).
- Membandingkan kualitas klaster secara objektif menggunakan **3 metrik internal/stabilitas** dan **1 validasi eksternal (*downstream*)**.
- Menghasilkan profil segmen nasabah yang dapat diinterpretasi secara finansial/risiko.
- Menyediakan analisis keterbatasan (*failure modes*) seperti nasabah di perbatasan klaster dan efek augmentasi yang terlalu agresif.

### 2.2 Non-Tujuan (*Out of Scope*)
- Tidak membangun sistem *production deployment* atau API *real-time* perbankan.
- Tidak menggunakan data nasabah asli/sensitif (*PII*); seluruh eksperimen menggunakan dataset publik.
- Tidak memodelkan *multi-session clickstream* atau sekuens transaksi jangka panjang (fokus pada data tabular statis/agregat).

---

## 3. Kebutuhan Data & Skema Fitur

### 3.1 Kandidat Dataset Publik
- **Opsi Utama:** *Bank Customer Churn Modeling* (±10.000 baris, 14 kolom) atau *Loan Default Prediction Dataset* (skala menengah 10k–100k baris setelah *subsampling* terkontrol jika diperlukan).
- **Syarat Minimal Dataset:**
  - Memiliki campuran fitur numerik dan kategorikal.
  - Memiliki minimal satu kolom label target (mis. `Exited` atau `Default`) yang **disembunyikan saat pelatihan *self-supervised*** dan hanya dipakai untuk validasi eksternal (*linear probe* / profil risiko segmen).

### 3.2 Pra-pemrosesan (*Anti-Data Leakage*)
1. Split data menjadi **Train / Validation / Test** (mis. 70% / 15% / 15%) secara *stratified* berdasarkan label evaluasi.
2. Seluruh *scaler*, *imputer*, dan *encoder* di-*fit* **hanya pada data Train**.
3. **Fitur Numerik:** *Median imputation* → *QuantileTransformer* atau *RobustScaler* untuk menangani *outlier* dan *skewness*.
4. **Fitur Kategorikal:** *One-Hot Encoding* (kardinalitas rendah) atau *Frequency/Embedding* (kardinalitas tinggi).

---

## 4. Arsitektur Metode & Baseline

### 4.1 Model Utama: *Contrastive Tabular Encoder*
- **Strategi Augmentasi (SCARF-style):** Untuk setiap sampel $x$, bentuk pasangan positif $(\tilde{x}_i, \tilde{x}_j)$ dengan mengganti sebagian fitur ($p \in \{0.2, 0.4, 0.6\}$) menggunakan nilai acak yang disampel dari distribusi marginal kolom yang sama pada *training batch*.
- **Backbone Encoder ($f_\theta$):** MLP 3 lapisan (mis. `256 → 128 → 64`) dengan `BatchNorm`/`LayerNorm`, aktivasi `ReLU`/`SiLU`, dan `Dropout`.
- **Projection Head ($g_\phi$):** MLP 2 lapisan (`64 → 32`) yang digunakan **hanya saat menghitung loss kontrastif**; representasi $h = f_\theta(x)$ dipakai untuk *clustering* dan *linear probe*.
- **Fungsi Loss:** *Normalized Temperature-scaled Cross Entropy (NT-Xent / InfoNCE)*:
  $$\mathcal{L}_{i,j} = -\log \frac{\exp(\text{sim}(z_i, z_j)/\tau)}{\sum_{k=1}^{2N} \mathbf{1}_{[k \neq i]} \exp(\text{sim}(z_i, z_k)/\tau)}$$
  dengan $\text{sim}(u,v) = \frac{u^\top v}{\|u\|\|v\|}$ dan suhu $\tau \in \{0.1, 0.2, 0.5\}$.

### 4.2 Baseline Pembanding
| ID | Metode | Tujuan Pembanding |
| :--- | :--- | :--- |
| **B1** | Fitur Mentah (ter-scale) + K-Means | *Baseline* paling dasar |
| **B2** | PCA + K-Means | Pembanding reduksi dimensi linear |
| **B3** | Autoencoder (MSE Loss) + K-Means | Pembanding *representation learning* generatif/rekonstruksi |
| **M1** | **Contrastive Encoder + K-Means / HDBSCAN** | Metode utama yang diusulkan |

---

## 5. Metrik Evaluasi & Kriteria Keberhasilan

### 5.1 Metrik Wajib
1. **Kualitas Geometri Klaster (Internal):**
   - *Silhouette Score* (lebih tinggi lebih baik)
   - *Davies-Bouldin Index* (lebih rendah lebih baik)
2. **Stabilitas Klaster:**
   - *Adjusted Rand Index (ARI)* antar minimal **5 *random seed*** untuk mengukur konsistensi pengelompokan.
3. **Utilitas *Downstream* (Validasi Eksternal):**
   - *Linear Probe* (Logistic Regression di atas *frozen embedding* $h$) untuk memprediksi label risiko/churn → ukur **ROC-AUC** dan **F1-Score**.
4. **Interpretabilitas Segmen:**
   - Tabel ringkasan *median/IQR* fitur utama per klaster dan tingkat risiko (*churn/default rate*) per klaster.
   - Visualisasi 2D menggunakan UMAP untuk inspeksi kualitatif.

### 5.2 Kriteria Keberhasilan (*Acceptance Criteria*)
- Eksperimen dapat direproduksi ulang dengan *fixed random seed* dan konfigurasi YAML/JSON.
- Minimal 1 konfigurasi *Contrastive Encoder* mengungguli **B1** dan **B2** pada metrik *downstream* (ROC-AUC/F1) atau stabilitas (ARI), atau bila tidak, penyebabnya dianalisis secara tajam di bagian *Failure Modes*.
- Tersedia studi ablasi minimal terhadap **1 hyperparameter kunci** (mis. laju korupsian fitur $p$ atau temperatur $\tau$).

---

## 6. Risiko Teknis & Mitigasi

| Risiko | Dampak | Mitigasi |
| :--- | :--- | :--- |
| *Representation collapse* (semua embedding menumpuk) | Klaster tidak bermakna | Pantau variansi *embedding*, gunakan *batch size* cukup besar (128–512), dan *tuning* temperatur $\tau$. |
| Augmentasi merusak makna fitur keuangan | Pasangan positif tidak semantik | Hindari *random sign flip*; gunakan *marginal sampling* (SCARF) dan uji ablasi $p$. |
| *Silhouette Score* bias ke klaster bulat | Kesimpulan metrik keliru | Selalu sandingkan dengan ARI stabilitas, profil risiko, dan *linear probe*. |
| *Data leakage* saat *scaling*/evaluasi | Skor terlalu optimistis | Terapkan *pipeline* `sklearn` terpisah pasca `train_test_split`. |

---

## 7. Kebutuhan Teknis (*Tech Stack*)
- **Bahasa:** Python 3.10+
- **Library Utama:** `torch` (PyTorch), `scikit-learn`, `pandas`, `numpy`, `umap-learn`, `matplotlib`/`seaborn`.
- **Lingkungan Komputasi:** Google Colab (CPU/T4 GPU) atau laptop lokal (RAM ≥ 8 GB).

---

## 8. Rencana Tahapan & Deliverable

| Fase | Aktivitas Utama | Output |
| :--- | :--- | :--- |
| **Fase 1: Data & EDA** | Unduh dataset, analisis *skewness*, *missing values*, dan *correlation*. | Notebook EDA + *preprocessing pipeline*. |
| **Fase 2: Baseline** | Jalankan B1 (K-Means), B2 (PCA+K-Means), dan B3 (Autoencoder). | Tabel metrik *baseline* awal. |
| **Fase 3: Contrastive** | Implementasi *SCARF augmentation*, MLP *encoder*, *NT-Xent loss*, dan ablasi. | Log eksperimen & *saved embeddings*. |
| **Fase 4: Evaluasi** | Hitung ARI, *Silhouette*, DBI, *linear probe*, dan visualisasi UMAP. | Grafik, tabel perbandingan, profil segmen. |
| **Fase 5: Penulisan** | Susun paper (Pendahuluan, Metodologi, Eksperimen, Analisis Kegagalan, Kesimpulan). | Draf final paper PDF/LaTeX. |

---

## 9. Daftar Periksa (*Checklist*) Sebelum Submit Paper
- [ ] Seluruh *baseline* dievaluasi dengan *split* data dan *seed* yang sama.
- [ ] Label target **tidak** digunakan saat pelatihan *contrastive encoder*.
- [ ] Minimal ada 1 tabel ablasi (*corruption rate* $p$ atau *temperature* $\tau$).
- [ ] Ada pembahasan *failure modes* (contoh nasabah di batas klaster & keterbatasan data statis).
- [ ] Profil tiap segmen dijelaskan dengan bahasa domain perbankan yang mudah dipahami.