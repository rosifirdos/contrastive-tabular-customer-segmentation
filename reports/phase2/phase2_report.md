# Laporan Fase 2 — Baseline B1, B2, dan B3

**PRD:** *Pembelajaran Representasi Kontrastif pada Data Tabular Perbankan Campuran untuk Segmentasi Risiko dan Perilaku Nasabah*
**Tanggal eksekusi:** 20 Desember 2026
**Konfigurasi:** [`configs/phase2.yaml`](../../configs/phase2.yaml) — seed referensi 42, lima seed `[42, 43, 44, 45, 46]`
**Notebook:** [`notebooks/02_baselines_phase2.ipynb`](../../notebooks/02_baselines_phase2.ipynb)
**Artefak:** [`data/phase2/`](../../data/phase2/) · **Tabel:** [`reports/phase2/tables/`](tables/) · **Gambar:** [`reports/phase2/figures/`](figures/)

---

## 1. Ringkasan eksekutif

Fase 2 membandingkan tiga baseline PRD pada split dan protokol evaluasi yang sama:

| ID | Metode | Representasi untuk K-Means | Dimensi |
| :--- | :--- | :--- | ---: |
| **B1** | Fitur mentah ter-scale + K-Means | 18 fitur hasil `RobustScaler` + one-hot Fase 1 | 18 |
| **B2** | PCA + K-Means | 10 komponen utama PCA (96,30% varians Train) | 10 |
| **B3** | Autoencoder (MSE) + K-Means | latent 8D dari MLP `18→64→32→8→32→64→18` | 8 |

**Hasil utama (5 seed, $k=5$, metrik Train untuk geometri/stabilitas dan Validation untuk *linear probe*/profil):**

| Metrik | B1 Raw + K-Means | B2 PCA(10) + K-Means | B3 AE(8) + K-Means | Terbaik |
| :--- | ---: | ---: | ---: | :--- |
| Silhouette (Train, ↑) | 0,1195 ± 0,0000 | 0,1240 ± 0,0002 | **0,3587 ± 0,0644** | B3 |
| Davies-Bouldin (Train, ↓) | 2,3847 ± 0,0000 | 2,3239 ± 0,0002 | **1,1538 ± 0,1986** | B3 |
| ARI antar-seed (↑) | **1,0000 ± 0,0000** | 0,8761 ± 0,1590 | 0,3623 ± 0,3197 | B1 |
| Linear probe ROC-AUC (Val, ↑) | **0,8541 ± 0,0000** | 0,8226 ± 0,0000 | 0,8243 ± 0,0062 | B1 |
| Linear probe F1 (Val, ↑) | **0,5783 ± 0,0000** | 0,5347 ± 0,0000 | 0,5458 ± 0,0143 | B1 |
| Selisih churn antar klaster (Val, pp) | **37,73** | 37,53 | 22,78 | B1 |

**Pesan kunci.**

1. **Tidak ada baseline yang unggul di semua metrik.** B3 menang jauh pada Silhouette/DBI, tetapi **paling tidak stabil** (ARI antar-seed 0,36; ada pasangan seed dengan ARI 0,0005) dan *downstream*-nya di bawah B1.
2. **B1 adalah baseline terkuat secara keseluruhan:** stabil sempurna (ARI 1,000), linear probe tertinggi (ROC-AUC 0,8541; F1 0,5783), dan klaster dengan pemisahan risiko terlebar (5,1%–42,9%).
3. **B2 tidak mengungguli B1** pada *downstream* maupun stabilitas. Silhouette tinggi pada PCA 2 komponen (0,334) terbukti sebagai artefak dimensi: linear probe-nya justru terendah (ROC-AUC 0,803; F1 0,513).
4. Ketiga baseline dijalankan **tanpa menyentuh Test set**. Seluruh keputusan dan metrik Fase 2 hanya memakai Train dan Validation.

---

## 2. Protokol eksperimen

### 2.1 Data dan anti-leakage

- Memakai artefak Fase 1 apa adanya: `X_train` (7.000 × 18), `X_val` (1.500 × 18), `y_train`, `y_val`; **`X_test`/`y_test` tidak dimuat** di Fase 2.
- Tidak ada fit ulang imputer, scaler, atau encoder. PCA, autoencoder, K-Means, dan linear probe di-fit **hanya pada data Train**.
- `Exited` tidak digunakan untuk pelatihan Autoencoder (hanya *reconstruction MSE*) maupun untuk clustering. Label Train hanya dipakai pada linear probe; label Validation hanya untuk evaluasi probe dan profil risiko.
- Validation reconstruction MSE dipakai untuk early stopping Autoencoder (tanpa label), sebagaimana praktik umum; Test tetap terkunci.

### 2.2 Pemilihan $k$ dan protokol perbandingan

- **$k = 5$** ditetapkan sebagai protokol utama dan **dipakai sama untuk B1, B2, dan B3** agar perbedaan metrik mencerminkan kualitas representasi, bukan perbedaan granularitas klaster.
- Dasar pemilihan: kurva Silhouette B1 pada Train (seed 42) sangat datar untuk $k=2\ldots8$ (0,104–0,122). Untuk $k \le 6$, **$k=5$ adalah puncak lokal** (0,1195) dan DBI tetap kompetitif (2,385), serta jumlah klaster masuk akal untuk segmentasi risiko. Tidak ada label yang dipakai untuk memilih $k$. Sensitivitas $k=2\ldots8$ dilaporkan di Bagian 5.

### 2.3 Metode dan hyperparameter

| Komponen | Pengaturan |
| :--- | :--- |
| K-Means | `init="k-means++"`, `n_init=20`, `max_iter=300`, `tol=1e-4`, algoritma Lloyd |
| Seed | `[42, 43, 44, 45, 46]`; seed 42 = referensi untuk tabel profil dan gambar |
| Variasi seed | B1/B2: hanya seed K-Means (representasi deterministik). **B3: Autoencoder dilatih ulang dari awal per seed + seed K-Means** |
| Geometri | Silhouette (↑) dan Davies-Bouldin (↓) dihitung pada **Train** di ruang representasi masing-masing; mean ± std sampel ($n-1$) antar 5 seed |
| Stabilitas | ARI pairwise dari **10 pasangan** di antara 5 seed, dihitung pada label klaster Train |
| Linear probe | `LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=5000)`, threshold 0,5; fit di Train, evaluasi di Validation |
| Metrik downstream | ROC-AUC dan F1 (positif = churn); precision/recall/accuracy disimpan di tabel |
| PCA (B2) | Di-fit pada Train; jumlah komponen = terkecil yang mencapai **≥ 95% varians kumulatif Train** → **10 komponen (96,30%)**; sensitivitas 2, 5, 8, 9, 10 |
| Autoencoder (B3) | MLP simetris `18→64→32→8→32→64→18`, ReLU, **7.130 parameter**; loss MSE; Adam (`lr=1e-3`, `weight_decay=1e-5`); batch 128; **maks. 400 epoch**; early stopping patience 40, `min_delta=1e-5` pada validation MSE; bobot terbaik dipulihkan |
| Reproduksibilitas | `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, seed Python/NumPy/PyTorch ditetapkan per seed |

**Catatan versi:** Python 3.10.0, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, PyTorch 2.14.1+cpu. Eksperimen penuh memakan waktu **277,4 detik** pada CPU (6 thread tersedia, 1 thread dipakai untuk determinisme); eksekusi notebook analisis ± 19 detik.

---

## 3. Hasil utama

### 3.1 Tabel ringkasan

Sumber: [`tables/baseline_summary.csv`](tables/baseline_summary.csv) dan [`tables/baseline_per_seed.csv`](tables/baseline_per_seed.csv).

| ID | Metode | Dim | Silhouette (mean ± std) | Davies-Bouldin (mean ± std) | ARI (mean ± std) | ARI min–maks | ROC-AUC | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | Raw scaled + K-Means | 18 | 0,1195 ± 0,0000 | 2,3847 ± 0,0000 | **1,0000 ± 0,0000** | 1,000–1,000 | **0,8541** | **0,5783** |
| B2 | PCA + K-Means | 10 | 0,1240 ± 0,0002 | 2,3239 ± 0,0002 | 0,8761 ± 0,1590 | 0,691–1,000 | 0,8226 | 0,5347 |
| B3 | Autoencoder + K-Means | 8 | **0,3587 ± 0,0644** | **1,1538 ± 0,1986** | 0,3623 ± 0,3197 | 0,0005–0,9486 | 0,8243 ± 0,0062 | 0,5458 ± 0,0143 |

Catatan:

- Untuk B1/B2, linear probe identik antar seed karena representasinya deterministik; variasi seed hanya memengaruhi K-Means, dan pada B1 K-Means konvergen ke solusi yang sama untuk semua seed.
- Untuk B3, std yang dilaporkan mencerminkan variasi **pelatihan Autoencoder + K-Means**.
- Precision/recall linear probe rata-rata: B1 0,4580 / 0,7843; B2 0,4101 / 0,7680; B3 0,4225 / 0,7706. B1 memiliki keseimbangan terbaik pada threshold 0,5.
- `effective_rank` rata-rata: B1 11,86; B2 9,89; B3 6,16 dari 8 dimensi. Tidak ada dimensi latent B3 yang mati total (std minimum Train 0,662; Validation seed 42 0,658), sehingga B3 **bukan** *representation collapse* total.

![Perbandingan metrik baseline](figures/05_baseline_metric_comparison.png)

### 3.2 Metrik per seed

| Metode | Seed | Silhouette | Davies-Bouldin | Inertia | Probe ROC-AUC | Probe F1 | Effective rank |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 42 | 0,1195 | 2,3847 | 24.067,76 | 0,8541 | 0,5783 | 11,86 |
| B1 | 43 | 0,1195 | 2,3847 | 24.067,76 | 0,8541 | 0,5783 | 11,86 |
| B1 | 44 | 0,1195 | 2,3847 | 24.067,76 | 0,8541 | 0,5783 | 11,86 |
| B1 | 45 | 0,1195 | 2,3847 | 24.067,76 | 0,8541 | 0,5783 | 11,86 |
| B1 | 46 | 0,1195 | 2,3847 | 24.067,76 | 0,8541 | 0,5783 | 11,86 |
| B2 | 42 | 0,1241 | 2,3239 | 22.840,12 | 0,8226 | 0,5347 | 9,89 |
| B2 | 43 | 0,1241 | 2,3239 | 22.840,12 | 0,8226 | 0,5347 | 9,89 |
| B2 | 44 | 0,1241 | 2,3241 | 22.840,12 | 0,8226 | 0,5347 | 9,89 |
| B2 | 45 | 0,1241 | 2,3239 | 22.840,12 | 0,8226 | 0,5347 | 9,89 |
| B2 | 46 | 0,1237 | 2,3237 | 22.862,32 | 0,8226 | 0,5347 | 9,89 |
| B3 | 42 | 0,4500 | 0,8735 | 18.054,94 | 0,8169 | 0,5554 | 5,43 |
| B3 | 43 | 0,2943 | 1,3393 | 71.828,68 | 0,8254 | 0,5526 | 6,77 |
| B3 | 44 | 0,3296 | 1,2065 | 25.716,53 | 0,8290 | 0,5382 | 5,79 |
| B3 | 45 | 0,4002 | 1,0317 | 27.174,61 | 0,8189 | 0,5242 | 7,01 |
| B3 | 46 | 0,3194 | 1,3181 | 43.254,31 | 0,8312 | 0,5584 | 5,78 |

### 3.3 Stabilitas antar-seed (ARI pairwise)

| Metode | Rata-rata | Std | Min | Pasangan min | Maks | Pasangan maks |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| B1 | 1,0000 | 0,0000 | 1,0000 | semua | 1,0000 | semua |
| B2 | 0,8761 | 0,1590 | 0,6911 | seed 44–46 | 1,0000 | seed 42–43 |
| B3 | 0,3623 | 0,3197 | 0,0005 | seed 43–45 | 0,9486 | seed 42–46 |

- **B2:** empat seed (42–45) praktis identik (ARI ≥ 0,999); hanya seed 46 yang jatuh ke optimum lokal berbeda (ARI 0,691 terhadap empat seed lain).
- **B3:** matriks ARI terbelah. Seed 42 dan 46 sangat sepakat (0,949), sedangkan seed 43 hampir tidak sepakat dengan seed mana pun (0,001–0,040) dan seed 45 juga hanya sedang dengan 44/42/46 (0,507–0,564). Artinya ruang latent Autoencoder memiliki beberapa solusi klaster yang sama-sama “rapat” secara geometri tetapi berbeda isi.

![Heatmap ARI pairwise](figures/08_ari_pairwise_heatmaps.png)

---

## 4. Analisis per metode

### 4.1 B1 — Fitur ter-scale + K-Means

- **Pemilihan $k$ (Train, seed 42):**

| $k$ | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Silhouette | 0,1113 | 0,1155 | 0,1039 | **0,1195** | 0,1129 | 0,1133 | 0,1220 |
| Davies-Bouldin | 2,8299 | 2,4784 | 2,3035 | 2,3847 | 2,2855 | 2,2137 | 2,2379 |
| ARI antar-seed | 0,9991 | 0,9992 | 0,7159 | **1,0000** | 0,8831 | 0,6625 | 0,6344 |

  Kurva Silhouette tidak memiliki “siku” tajam. $k=8$ sedikit lebih tinggi (0,1220), tetapi klaster $k=8$ jauh lebih tidak stabil (ARI 0,634). $k=4$ juga tidak stabil (ARI 0,716). $k=5$ adalah puncak lokal pada rentang $k \le 6$ dengan ARI sempurna.

![Pemilihan k pada B1](figures/01_k_selection_b1.png)

- **Geometri:** Silhouette 0,1195 dan DBI 2,3847 menunjukkan klaster B1 **tidak terpisah rapi di ruang 18D**—wajar untuk data tabular campuran dengan banyak one-hot dan kelompok yang bertumpuk. Nilai Silhouette rendah di sini **bukan** berarti tidak berguna: linear probe dan profil risiko justru terbaik.
- **Stabilitas:** ARI 1,000 untuk semua pasangan seed; variasi inersia hanya 0,007 (pembulatan floating-point).
- **Downstream:** ROC-AUC 0,8541; F1 0,5783; precision 0,4580; recall 0,7843. Ini standar tertinggi yang harus dikalahkan M1.
- **Profil klaster (seed 42, Validation):**

| Risiko | Klaster | n Val | Churn Val | Median Age | Median Balance | Rata-rata produk | % Jerman | % tidak aktif | % saldo nol |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 312 | **5,13%** | 36 | 0 | 2,01 | 22,8% | 0,0% | 56,4% |
| 2 | 0 | 325 | **8,62%** | 35 | 0 | 2,03 | 20,0% | 100,0% | 60,6% |
| 3 | 3 | 310 | **17,74%** | 35 | 108.709 | 1,03 | 29,7% | 0,0% | 16,1% |
| 4 | 2 | 385 | **35,06%** | 38 | 111.670 | 1,06 | 28,1% | 100,0% | 19,0% |
| 5 | 4 | 168 | **42,86%** | 59 | 99.895 | 1,59 | 29,2% | 25,6% | 31,6% |

  Segmen B1 sangat mudah dibaca secara bisnis: (1) nasabah **aktif dengan median saldo nol** dan ~2 produk (risiko terendah), (2) nasabah **tidak aktif dengan median saldo nol** dan ~2 produk, (3) nasabah **aktif bersaldo positif** dengan ~1 produk, (4) nasabah **tidak aktif bersaldo positif** dengan ~1 produk, (5) **nasabah senior** (median 59 tahun) dengan ~1,6 produk dan risiko tertinggi. Klaster (4) dan (5) adalah prioritas retensi. Churn Train dan Validation konsisten (mis. 42,81% vs 42,86% pada klaster 5), menandakan profil tidak *overfit*.

- **Kesimpulan B1:** baseline sederhana yang sulit dikalahkan; keunggulannya ada pada **utilitas risiko dan stabilitas**, bukan pada geometri Silhouette.

### 4.2 B2 — PCA + K-Means

- **Varians PCA (fit Train):** 2 komponen 28,27%; 5 komponen 59,64%; 8 komponen 83,58%; 9 komponen 90,46%; 10 komponen **96,30%**; 12 komponen 99,83%. Komponen ke-14 dan seterusnya nol (fitur one-hot memiliki redundansi linear).
- **Ambang 95%** otomatis memilih **10 komponen** sebagai B2 utama.

| Komponen | Varians kumulatif | Silhouette | DBI | Probe ROC-AUC | Probe F1 | Utama? |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 2 | 28,27% | **0,3338** | **0,9435** | 0,8032 | 0,5132 | — |
| 5 | 59,64% | 0,2526 | 1,5263 | 0,8248 | 0,5359 | — |
| 8 | 83,58% | 0,1446 | 2,0936 | 0,8224 | 0,5382 | — |
| 9 | 90,46% | 0,1376 | 2,2080 | 0,8225 | 0,5400 | — |
| **10** | **96,30%** | **0,1241** | **2,3239** | **0,8226** | **0,5347** | **ya** |

- **Silhouette vs utilitas:** PCA 2D memberi geometri terlihat “terbaik”, tetapi linear probe-nya paling rendah. Ini bukti langsung peringatan PRD: **Silhouette bias ke proyeksi berdimensi rendah/klaster bulat** dan tidak boleh dibaca tanpa *linear probe* serta ARI. Bahkan pada 2 komponen, 71,7% varians Train dibuang.
- **B2 utama (10 komponen):** Silhouette 0,1240 ± 0,0002; DBI 2,3239 ± 0,0002; ARI 0,8761 ± 0,1590; ROC-AUC 0,8226; F1 0,5347.
- **Downstream lebih rendah dari B1** (ROC-AUC −0,0315; F1 −0,0436). Penjelasan yang paling konsisten dengan EDA Fase 1: sinyal risiko terkonsentrasi pada kategori berprevalensi rendah namun berisiko ekstrem—`NumOfProducts` 3 (82,7% churn) dan 4 (100% churn, hanya 60 nasabah)—yang variansnya kecil sehingga sebagian informasinya terbuang atau teredam oleh komponen bervarians besar. Karena itu reduksi linear 10 komponen tidak mempertahankan utilitas risiko sebaik fitur asli.
- **Profil klaster** hampir identik dengan B1 (lima segmen yang sama; churn Val 5,16%–42,69%; gap 37,53 pp); perbedaannya hanya penomoran klaster. Stabilitas B2 menurun hanya karena satu seed (46) konvergen ke solusi alternatif.
- **Kesimpulan B2:** tidak lebih baik dari B1 pada *downstream* maupun stabilitas; berguna sebagai pembanding reduksi dimensi linear dan sebagai contoh artefak Silhouette.

![Sensitivitas PCA](figures/02_pca_sensitivity.png)

### 4.3 B3 — Autoencoder (MSE) + K-Means

#### Pelatihan Autoencoder

| Seed | Epoch dijalankan | Best epoch | Best validation MSE | Train MSE pada best epoch |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 400 (batas) | 397 | 0,00262 | 0,00331 |
| 43 | 184 | 144 | **0,00064** | 0,00072 |
| 44 | 136 | 96 | **0,00804** | 0,00870 |
| 45 | 233 | 193 | 0,00234 | 0,00291 |
| 46 | 400 (batas) | 394 | 0,00083 | 0,00116 |

- **Kualitas rekonstruksi sangat bergantung inisialisasi:** best validation MSE berbeda hingga **12,7×** (0,00064 vs 0,00804). Seed 44 tertahan di plateau lokal sekitar 0,008 setelah epoch ke-60, sedangkan seed 43 mencapai 0,00064. Seed 42 dan 46 mencapai batas 400 epoch, sehingga dengan anggaran epoch lebih besar nilainya mungkin masih turun—ini keterbatasan anggaran pelatihan yang dicatat, bukan di-tuning ulang pada Val.
- **Kesalahan rekonstruksi terkonsentrasi pada fitur diskret yang langka/bernilai ekstrem:**

| Fitur | Val MSE | Train MSE |
| :--- | ---: | ---: |
| `NumOfProducts_2` | 0,01829 | 0,02307 |
| `NumOfProducts_3` | 0,01669 | 0,02137 |
| `NumOfProducts_4` | 0,00515 | 0,00592 |
| `IsActiveMember_1` | 0,00158 | 0,00166 |
| `IsActiveMember_0` | 0,00157 | 0,00165 |
| `Geography_Spain` | 0,00071 | 0,00067 |

  Fitur numerik dan dummy lain (selain `NumOfProducts` dan `IsActiveMember`) direkonstruksi jauh lebih baik dengan MSE ≤ 0,00071. Artinya kapasitas Autoencoder sebagian besar tersita untuk memodelkan `NumOfProducts` dan `IsActiveMember`.

#### Geometri, stabilitas, dan utilitas

- **Geometri:** B3 unggul telak pada Silhouette (0,3587 ± 0,0644) dan DBI (1,1538 ± 0,1986). Latent 8D menghasilkan klaster yang jauh lebih kompak dan terpisah di ruang latent dibanding B1/B2.
- **Stabilitas:** ARI antar-seed hanya **0,3623 ± 0,3197**, dengan ARI minimum **0,0005** (seed 43–45). Matriks ARI menunjukkan setidaknya dua solusi klaster berbeda: {42, 46} saling sepakat (0,949), sedangkan 43 hampir tidak sepakat dengan siapa pun. Ketidakstabilan ini bukan efek $k$ (Bagian 5: ARI rata-rata maksimum hanya 0,422 pada $k=3$).
- **Tidak ada collapse total:** pada seed 42, std latent Validation per dimensi 0,658–3,017 dan effective rank 5,43 dari 8; klaster tetap terisi (ukuran klaster Train 870–1.754). Masalahnya adalah **ketergantungan solusi pada inisialisasi**, bukan menumpuknya semua titik.
- **Downstream:** ROC-AUC 0,8243 ± 0,0062; F1 0,5458 ± 0,0143—lebih tinggi dari B2 tetapi **di bawah B1** (0,8541 / 0,5783). Variasi antar seed kecil untuk probe, bahkan ketika struktur klasternya berbeda jauh: linear probe masih bisa memanfaatkan informasi risiko di latent, tetapi clustering-nya tidak konsisten.
- **Profil klaster (seed 42, Validation):**

| Risiko | Klaster | n Val | Churn Val | Median Age | Median Balance | Rata-rata produk | % Jerman | % tidak aktif | % saldo nol |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 382 | **9,69%** | 35 | 0 | 2,06 | 0,0% | 46,9% | 69,9% |
| 2 | 3 | 184 | **11,96%** | 38 | 0 | 2,06 | 0,0% | 52,2% | 75,0% |
| 3 | 1 | 365 | **21,64%** | 38 | 104.960 | 1,00 | 0,0% | 53,2% | 26,6% |
| 4 | 4 | 184 | **23,37%** | 37 | 100.782 | 1,00 | 0,0% | 49,5% | 25,5% |
| 5 | 0 | 385 | **32,47%** | 39 | 119.658 | 1,48 | 100,0% | 50,1% | 0,0% |

  B3 memecah klaster terutama menurut **Geography** dan **Balance**: empat klaster non-Germany (dua dengan median saldo nol dan ~2 produk, churn 9,7–12,0%; dua bersaldo positif dengan 1 produk, churn 21,6–23,4%) dan satu klaster **Germany 100%** dengan churn 32,5%. Pemisahan di dalam kelompok non-Germany tidak sejelas B1/B2 dan berubah antar seed. Rentang churn antar klaster hanya 9,7%–32,5% (**gap 22,8 pp**), jauh lebih sempit dari B1/B2 (± 37,7 pp): klaster B3 kurang berguna untuk stratifikasi risiko.
- **Kesimpulan B3:** contoh nyata bahwa **Autoencoder dapat menghasilkan klaster yang “cantik” secara geometri tetapi rapuh secara stabilitas dan kurang terpisah secara risiko**. Ini menegaskan bahaya membaca Silhouette/DBI tanpa ARI, linear probe, dan profil segmen.

![Kurva pelatihan Autoencoder](figures/03_ae_training_curves.png)
![MSE rekonstruksi per fitur](figures/04_ae_reconstruction_by_feature.png)
![Profil churn per klaster](figures/07_cluster_churn_profiles.png)

---

## 5. Sensitivitas jumlah klaster $k = 2 \ldots 8$

Silhouette/DBI dihitung pada Train seed 42; ARI adalah rata-rata pairwise antar 5 seed. Untuk B3, setiap seed memakai latent hasil pelatihan Autoencoder seed tersebut.

| $k$ | B1 Sil | B1 ARI | B2 Sil | B2 ARI | B3 Sil | B3 ARI |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0,1113 | 0,9991 | 0,1146 | 1,0000 | 0,5859 | 0,1496 |
| 3 | 0,1155 | 0,9992 | 0,1194 | 0,9987 | 0,4727 | **0,4222** |
| 4 | 0,1039 | 0,7159 | 0,1091 | 0,9989 | 0,4400 | 0,2950 |
| **5** | **0,1195** | **1,0000** | **0,1241** | **0,8761** | **0,4500** | **0,3623** |
| 6 | 0,1129 | 0,8831 | 0,1167 | 0,9981 | 0,5004 | 0,3583 |
| 7 | 0,1133 | 0,6625 | 0,1177 | 0,6616 | 0,4446 | 0,3441 |
| 8 | 0,1220 | 0,6344 | 0,1283 | 0,7839 | 0,3834 | 0,3478 |

- **B1:** ARI tinggi pada $k=2, 3, 5$, tetapi turun pada $k=4$ (0,716), $k=6$ (0,883), dan $k \ge 7$ (0,63–0,66). Memilih $k=8$ hanya dari Silhouette tertinggi (0,1220) akan menghasilkan klaster tidak stabil (ARI 0,634).
- **B2:** ARI tinggi pada $k=2, 3, 4, 6$, tetapi $k=5$ (0,876), $k=7$ (0,662), dan $k=8$ (0,784) sensitif terhadap inisialisasi.
- **B3:** Silhouette menurun dari $k=2$ (0,586) ke $k=8$ (0,383) dengan sedikit lonjakan di $k=6$ (0,500); **ARI rata-rata tidak pernah melewati 0,422** untuk semua $k$. Ketidakstabilan B3 adalah sifat ruang latent, bukan artefak pilihan $k=5$.
- **Implikasi:** tidak ada nilai $k$ yang membuat B3 stabil. $k=5$ tetap dipertahankan sebagai protokol utama yang adil untuk semua metode, dan kesimpulan utama (B3 unggul geometri tetapi tidak stabil/downstream) tidak bergantung pada satu nilai $k$.

![Sensitivitas k](figures/06_k_sensitivity.png)

---

## 6. Keterbatasan dan catatan metodologis

1. **ARI di sini mengukur stabilitas, bukan akurasi terhadap segmen sejati.** Dataset tidak memiliki label segmen; ARI antar-seed hanya menunjukkan apakah clustering konsisten. ARI 1,0 pada B1 berarti K-Means selalu menemukan partisi yang sama, bukan bahwa partisi itu “benar”.
2. **Metrik geometri tidak sepenuhnya sebanding antar ruang representasi.** Silhouette/DBI dihitung di ruang fitur masing-masing (18D, 10D PCA, 8D latent tanpa skala tetap). Nilai absolutnya peka terhadap dimensi dan skala; karena itu hanya dipakai sebagai salah satu sumbu evaluasi, bukan peringkat tunggal.
3. **Dataset sintetis/edukasi, potret statis.** Bank Customer Churn Modelling adalah data publik untuk edukasi/riset, bukan data nasabah nyata; hubungan bersifat asosiatif, bukan kausal, dan tanpa dinamika waktu. Generalisasi klaim harus hati-hati.
4. **Validation dipakai untuk early stopping Autoencoder (tanpa label) dan evaluasi linear probe.** Ini praktik wajar, tetapi berarti Val bukan lagi “tak tersentuh” untuk pemilihan bobot AE. Arsitektur dan hyperparameter tidak di-tuning lebih lanjut setelah protokol ditetapkan; **Test tetap terkunci** dan baru dievaluasi sekali di Fase 4.
5. **F1 bergantung threshold 0,5.** Dengan `class_weight="balanced"`, threshold 0,5 bukan threshold optimal F1; ROC-AUC bersifat bebas threshold. Keduanya dilaporkan agar tidak terjadi seleksi terselubung.
6. **Anggaran epoch B3.** Seed 42 dan 46 mencapai batas 400 epoch; kualitas rekonstruksi B3 masih bisa berubah dengan anggaran lebih besar. Namun memperpanjang epoch hanya untuk sebagian seed akan mengubah protokol; batas ini dicatat sebagai keterbatasan dan justru memperkuat temuan sensitivitas inisialisasi.
7. **Linear probe memakai embedding apa adanya (tanpa standardisasi).** Pemeriksaan cepat menunjukkan standardisasi fitur probe hampir tidak mengubah ROC-AUC/F1 (selisih ≤ 0,0001 pada seed 42), sehingga perbedaan antar metode bukan artefak penskalaan probe. Protokol dijaga sama untuk semua metode dan untuk Fase 3–4.
8. **`k=5` dipilih dari kurva Train-only B1**, bukan dari label atau Test. Karena kurva Silhouette datar, laporan ini menyertakan sensitivitas $k=2\ldots8$ agar pembaca dapat menilai ketergantungan hasil pada pilihan tersebut.

---

## 7. Standar yang harus dikalahkan M1 (Fase 3–4)

Kriteria keberhasilan PRD: **minimal satu konfigurasi Contrastive Encoder mengungguli B1 dan B2 pada metrik downstream (ROC-AUC/F1) atau stabilitas (ARI).**

| Sumbu | Target B1 | Target B2 | Catatan untuk M1 |
| :--- | ---: | ---: | :--- |
| ROC-AUC linear probe (Val) | **0,8541** | 0,8226 | Jalur *downstream* paling realistis |
| F1 linear probe (Val, threshold 0,5) | **0,5783** | 0,5347 | Laporkan precision/recall juga |
| ARI antar-seed | **1,0000** | 0,8761 | Mengalahkan B1 secara ARI **tidak mungkin** (sudah sempurna); minimal mendekati 1,0 dan mengalahkan B2 |
| Silhouette / DBI | 0,1195 / 2,3847 | 0,1240 / 2,3239 | Sebaiknya lebih baik, tetapi **tidak cukup** tanpa ARI + probe + profil |
| Gap churn antar klaster (Val) | 37,73 pp | 37,53 pp | Indikator interpretabilitas risiko |

Konsekuensi penting: karena ARI B1 sudah 1,0, **M1 wajib mengalahkan B1 pada downstream**—ROC-AUC > 0,8541 **atau** F1 > 0,5783—dan juga mengalahkan B2. Jika tidak tercapai, PRD meminta analisis *failure modes* yang tajam, bukan klaim kemenangan yang dipaksakan.

**Catatan desain untuk Fase 3 (berdasarkan temuan Fase 1–2):**

- Terapkan augmentasi SCARF pada **level fitur asli/kelompok one-hot** (bukan per dummy), dan hindari jitter Gaussian pada `Balance` (lonjakan nol 36%) serta `Age` (batas domain).
- Pantau **std/effective rank embedding, ARI antar-seed, dan konsistensi profil**—jangan hanya loss NT-Xent atau Silhouette.
- Gunakan split, seed, $k$, arsitektur probe, dan protokol evaluasi yang sama persis dengan Fase 2. Rumuskan konfigurasi M1 sebelum melihat Test.
- Linear probe B1 (ROC-AUC 0,854) adalah lawan yang kuat; nilai tambah contrastive harus dibuktikan di atas fitur ter-scale, bukan hanya di atas Autoencoder.
- **Test set masih terkunci.** Semua keputusan arsitektur/hyperparameter M1 berbasis Train/Validation; Test dievaluasi sekali di Fase 4.

---

## 8. Artefak dan reproduksi

### Perintah

```bash
# Prasyarat: dependensi Fase 1 + PyTorch CPU
pip install -r requirements-phase2.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Jalankan eksperimen + bangun & eksekusi notebook (~5 menit di CPU)
python scripts/run_phase2.py

# Hanya bangun ulang + eksekusi notebook dari artefak tersimpan (~20 detik)
python scripts/run_phase2.py --skip-experiment

# Validasi otomatis artefak Fase 2
python scripts/validate_phase2.py
```

### Daftar artefak

| Lokasi | Isi |
| :--- | :--- |
| `reports/phase2/tables/baseline_summary.csv` | Ringkasan mean ± std 5 seed per metode |
| `reports/phase2/tables/baseline_per_seed.csv` | Metrik per metode × seed |
| `reports/phase2/tables/k_sensitivity.csv` | Silhouette, DBI, ARI untuk $k=2\ldots8$ |
| `reports/phase2/tables/pca_sensitivity.csv` | Sensitivitas jumlah komponen PCA |
| `reports/phase2/tables/ari_pairwise_{B1,B2,B3}.csv`, `ari_pairs_*.csv` | Matriks & pasangan ARI |
| `reports/phase2/tables/ae_training_summary.csv`, `ae_training_history_seed*.csv` | Ringkasan & riwayat pelatihan Autoencoder |
| `reports/phase2/tables/ae_reconstruction_by_feature.csv` | MSE rekonstruksi per fitur |
| `reports/phase2/tables/cluster_profiles.csv` | Profil risiko awal per klaster (seed 42, Validation) |
| `reports/phase2/figures/01–08_*.png` | 8 gambar analisis |
| `data/phase2/embeddings/` | Embedding Train/Val untuk B1, B2 (seed 42), semua seed B3 |
| `data/phase2/clusters/` | Label klaster Train/Val untuk semua metode × seed |
| `data/phase2/models/B3_autoencoder_seed*.pt` | Bobot Autoencoder per seed (5 × ±34 KB) |
| `data/phase2/pca.joblib`, `pca_metadata.json` | PCA ter-fit pada Train & metadata varians |
| `data/phase2/experiment_metadata.json` | Protokol, versi library, durasi, seed, konfigurasi |
| `notebooks/02_baselines_phase2.ipynb` | Notebook tereksekusi dengan output dan verifikasi ulang |
| `src/evaluation.py` | K-Means, Silhouette/DBI, ARI pairwise, linear probe (dipakai bersama Fase 3–4) |
| `src/autoencoder.py` | Arsitektur & pelatihan Autoencoder |
| `src/baseline_experiment.py` | Orkestrasi eksperimen Fase 2 |
| `scripts/validate_phase2.py` | Validasi otomatis artefak, konsistensi metrik, dan anti-leakage |

---

## 9. Kesimpulan

1. **B1 adalah baseline terkuat secara keseluruhan:** stabil sempurna, linear probe tertinggi (ROC-AUC 0,8541; F1 0,5783), dan lima segmen risiko yang tajam serta mudah diinterpretasikan (churn 5,1%–42,9%).
2. **B2 tidak memberi nilai tambah** atas B1: PCA 10 komponen menurunkan ROC-AUC/F1 dan stabilitas; Silhouette tinggi pada PCA 2D adalah artefak dimensi.
3. **B3 adalah peringatan metodologis:** Autoencoder MSE menghasilkan klaster paling kompak di ruang latent (Silhouette 0,359; DBI 1,154) tetapi tidak stabil antar seed (ARI 0,362) dan kurang terpisah menurut risiko (gap 22,8 pp). Ini menegaskan pentingnya evaluasi berlapis PRD.
4. **Lebih dari sekadar tabel baseline:** Fase 2 menyediakan modul evaluasi bersama, artefak embedding/label/model, notebook tereksekusi, dan validasi otomatis yang siap dipakai ulang untuk Fase 3 (Contrastive Encoder) dan Fase 4 (evaluasi final termasuk Test dan UMAP).
5. **Langkah berikutnya (Fase 3):** implementasi SCARF + MLP encoder + NT-Xent, dengan target mengalahkan B1 pada ROC-AUC/F1 di Validation dan mempertahankan stabilitas mendekati B1, tanpa menyentuh Test.
