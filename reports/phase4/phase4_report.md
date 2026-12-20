# Laporan Fase 4 — Evaluasi Final Test Holdout, UMAP, Profil Segmen, dan Failure Modes

**Tanggal eksekusi:** 20 Desember 2026
**Metode:** B1 Raw scaled, B2 PCA(10), B3 Autoencoder(8), dan M1 Contrastive Tabular Encoder (`M1_p04_t02` utama + 4 konfigurasi ablasi), semuanya + K-Means `k = 5`
**Status:** selesai dan tervalidasi (`python scripts/validate_phase4.py`)
**Held-out Test:** dibuka **sekali** di Fase 4 sebagai evaluasi final setelah model, hyperparameter, dan pilihan konfigurasi utama dibekukan pada Fase 1–3. Tidak ada fitting (scaler, PCA, encoder, K-Means, linear probe, UMAP, HDBSCAN) yang dilakukan pada Test.

---

## 1. Ringkasan eksekutif

Fase 4 menjalankan evaluasi final yang diminta PRD: membuka **Test holdout (1.500 nasabah)** satu kali untuk B1/B2/B3 dan M1, menghitung ARI, Silhouette, Davies-Bouldin, linear probe (ROC-AUC/F1), visualisasi UMAP 2D, profil segmen (median/IQR + churn), analisis nasabah *borderline*, serta eksplorasi HDBSCAN sebagai alternatif klaster non-Euclidean. Kelima konfigurasi M1 (`M1_p04_t02`, `M1_p02_t02`, `M1_p04_t01`, `M1_p04_t05`, `M1_p06_t02`) dievaluasi pada Test tanpa pemilihan ulang.

**Hasil pokok:**

1. **Acceptance PRD terpenuhi secara longgar di Validation dan Test, tetapi tidak ketat di Test.** Kriteria PRD (minimal satu konfigurasi M1 mengungguli B1 dan B2 pada ROC-AUC/F1 atau ARI) terpenuhi: M1 utama `M1_p04_t02` mengalahkan B1 dan B2 pada **ROC-AUC Test 0,8557 ± 0,0012** (B1 0,8533; B2 0,8250; B3 0,8229) dan menang atas B1 pada **5/5 seed**. Namun **F1 Test M1 utama 0,5778 ± 0,0069 justru di bawah B1 0,5935** (kalah 0/5 seed; selisih −0,0157). Acceptance **ketat** (ROC-AUC **dan** F1 keduanya di atas B1/B2) yang lulus untuk 3 konfigurasi di Validation **tidak bereplikasi** di Test (0 konfigurasi). Di Test hanya `M1_p04_t02` dan `M1_p04_t01` yang lulus longgar melalui ROC-AUC.
2. **Keunggulan downstream bersifat parsial dan menyusut.** ROC-AUC M1 utama turun dari 0,8624 (Val) ke 0,8557 (Test), dan margin atas B1 menyusut dari +0,0083 menjadi **+0,0024**; sementara F1 B1 justru naik dari 0,5783 ke **0,5935** (+0,0152) sedangkan M1 turun dari 0,5830 ke 0,5778 (−0,0052). M1 tetap mengalahkan B2 pada kedua metrik Test (ROC-AUC +0,0307; F1 +0,0319). Keunggulan M1 di Test adalah **ranking risiko (ROC-AUC)**, bukan F1 pada threshold tetap 0,5.
3. **Stabilitas klaster tetap kegagalan utama.** ARI pairwise Test M1 utama **0,2534 ± 0,0885** (Train 0,2655 ± 0,0971), jauh di bawah B1 (1,0000) dan B2 (0,8697), serta sedikit di bawah B3 (0,3622). Karena ARI B1 = 1,0, jalur stabilitas tidak mungkin dilalui M1. Akibatnya gap churn antar klaster seed 42 yang tampak baik di Test (39,99 pp) tidak bertahan pada rata-rata 5 seed (**30,07 pp**, kisaran 18,8–40,0 pp) — bandingkan B1 44,15 pp dan B2 44,53 pp.
4. **Geometri internal M1 tetap lemah dan bukan *collapse*.** Silhouette Test M1 utama 0,0919 (terendah; B1 0,1191; B2 0,1229; B3 0,3579); Davies-Bouldin Test 2,2743 (sedikit lebih baik dari B1 2,3896 dan B2 2,3368, jauh di atas B3 1,1548). B3 tetap paling kompak secara geometri tetapi tidak stabil (ARI 0,3622) dan downstream-nya rendah.
5. **UMAP memperlihatkan manifold halus, bukan pulau klaster.** Klaster K-Means M1 tumpang tindih di proyeksi 2D (siluet klaster 2D −0,056), sementara B3 membentuk pulau terpisah (siluet 2D 0,269) yang tidak sejalan dengan churn (siluet churn 2D −0,004). Siluet churn 2D M1 sedikit positif (0,023) — gradient risiko halus ada di ruang kontrastif, tetapi tidak terpisah oleh K-Means.
6. **Nasabah borderline: batas klaster B1/B2 sangat berisiko, batas klaster M1 tidak.** Pada B1/B2, 20% nasabah Test paling dekat batas klaster (Q1) memiliki churn **42,7% / 43,0%** vs *core* Q5 17,0% / 18,3% (+25,7 / +24,7 pp); nasabah bersilhouette negatif berchurn 52,9%. Pada M1 utama, Q1 24,3% vs Q5 17,7% hanya +6,7 pp dan tidak monoton; nasabah bersilhouette negatif (4,9%) berchurn 21,9% ≈ keseluruhan 20,3%. Risiko pada embedding M1 tersebar melintasi batas klaster.
7. **HDBSCAN tidak menyelamatkan stabilitas.** Pada 8 kombinasi grid (`min_cluster_size` 50–300, `min_samples` 5/10), **49,0%–80,1%** nasabah Train menjadi noise; konfigurasi terpilih (100, 10) melabeli hanya 1.395/7.000 nasabah dengan noise 80,1%. ARI 5 seed HDBSCAN 0,4540 ± 0,0717 (lebih tinggi dari KMeans M1 tetapi jauh di bawah B2/B1) dengan jumlah klaster 2–13 antar-seed. Tidak ada klaster berdensitas tinggi.
8. **Profil segmen seed 42 tetap informatif untuk eksplorasi.** M1 utama menghasilkan gradien risiko monoton di Train/Val/Test: churn Test 5,1% → 11,7% → 23,0% → 25,6% → **45,1%** dengan median usia 29 → 37 → 38 → 40 → **54 tahun**. Segmen senior (R5) dan nasabah usia 37–40 di Jerman yang tidak aktif dengan CreditScore rendah (R4) menjadi prioritas retensi. Namun karena ARI rendah, komposisi klaster belum stabil antar-seed.

---

## 2. Protokol evaluasi final & anti-leakage

### 2.1 Pemisahan Val dan Test

| Aspek | Validation (Fase 2–3) | Test holdout (Fase 4) |
| :--- | :--- | :--- |
| Kapan dievaluasi | Setiap fase, untuk pengembangan & acceptance awal | **Sekali** di Fase 4 setelah model/konfigurasi dibekukan |
| Data fitting | Train saja | Train saja (tidak ada fitting ulang) |
| Peran | Selection/monitoring | Evaluasi final (*holdout*) |
| Ukuran | 1.500 (churn 20,40%) | 1.500 (churn 20,33%) |

Seluruh keputusan—arsitektur, `p=0,4; tau=0,2` sebagai konfigurasi utama *a priori*, hyperparameter K-Means, linear probe, dan konfigurasi HDBSCAN—dibekukan sebelum Test dibuka. Tidak ada tuning threshold atau pemilihan model berdasarkan Test. Embedding Test dihitung dengan **forward pass** model yang tersimpan:

- **B1:** `X_test` ter-scale dari Fase 1 (`B1_test == X_test`, selisih 0).
- **B2:** `PCA.transform(X_test)[:, :10]` memakai PCA yang di-fit pada Train di Fase 2.
- **B3:** 5 encoder Autoencoder tersimpan (forward pass).
- **M1:** 25 encoder kontrastif tersimpan (`M1_{config}_seed{seed}.pt`, forward pass representasi 64D).

Reproduksi diverifikasi otomatis: seluruh embedding Test B3 (5 encoder) dan M1 (25 encoder) cocok dengan forward pass model tersimpan (selisih maksimum < 10⁻⁴), dan label Test hasil `predict` K-Means yang di-fit pada Train cocok persis dengan artefak tersimpan.

### 2.2 Metrik dan cara hitung

- **Geometri:** Silhouette (naik lebih baik) dan Davies-Bouldin (turun lebih baik) dihitung pada **Train** (protokol Fase 2–3) dan sebagai **sekunder** pada Test memakai label hasil `predict`; rata-rata ± std 5 seed `[42–46]`.
- **Stabilitas:** ARI pairwise antar 10 pasangan seed pada label Train dan label Test. ARI invarian terhadap permutasi label klaster.
- **Linear probe:** `LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=5000, threshold=0.5)` di-fit pada Train dan dievaluasi pada Val dan Test (ROC-AUC, F1, precision, recall, accuracy). Threshold tetap 0,5; tidak di-tuning pada Test.
- **Profil segmen:** seed 42; median/IQR fitur dihitung pada **Test**, churn dilaporkan untuk Train/Val/Test. Peringkat risiko R1–R5 diurutkan dari **churn Train** (tidak memakai Test), lalu churn Val/Test ditampilkan sebagai konfirmasi.
- **Borderline:** *centroid margin* = jarak ke centroid terdekat kedua − terdekat pertama pada embedding Test (centroid K-Means dari Train, seed 42). Kuintil Q1 = 20% paling dekat batas; Q5 = 20% paling dalam. Dilengkapi silhouette sampel dan probabilitas probe.
- **UMAP:** `n_neighbors=15`, `min_dist=0.1`, `metric=euclidean`, `random_state=42`, `n_jobs=1`; di-fit **hanya pada Train** per metode (seed 42), lalu Val/Test ditransformasikan (`transform`).
- **HDBSCAN:** eksploratif pada embedding Train M1 utama (64D), grid `min_cluster_size` ∈ {50, 100, 200, 300} × `min_samples` ∈ {5, 10}; konfigurasi terpilih (100, 10) diuji pada 5 seed. Tidak dipakai untuk acceptance dan tidak di-fit pada Test.

### 2.3 Implementasi

Modul utama: `src/phase4_evaluation.py` (orkestrasi evaluasi, profil, borderline, UMAP, HDBSCAN, 10 gambar, metadata), config `configs/phase4.yaml`, runner `scripts/run_phase4.py`, generator notebook `scripts/build_phase4_notebook.py`, dan validator `scripts/validate_phase4.py`. Protokol K-Means dan linear probe memakai `src/evaluation.py` yang sama dengan Fase 2–3.

---

## 3. Hasil utama: Validation vs Test holdout

![Perbandingan metrik Validation vs Test](figures/04_val_vs_test_metrics.png)

### 3.1 Tabel komparasi empat metode primer ($k=5$, 5 seed)

| Metrik | B1 Raw | B2 PCA(10) | B3 AE(8) | **M1 utama** (`M1_p04_t02`) |
| :--- | ---: | ---: | ---: | ---: |
| Dimensi | 18 | 10 | 8 | 64 |
| Silhouette Train ↑ | 0,1195 ± 0,0000 | 0,1240 ± 0,0002 | **0,3587 ± 0,0644** | 0,0925 ± 0,0053 |
| Davies-Bouldin Train ↓ | 2,3847 ± 0,0000 | 2,3239 ± 0,0002 | **1,1538 ± 0,1986** | 2,2708 ± 0,0667 |
| Silhouette Test ↑ | 0,1191 ± 0,0000 | 0,1229 ± 0,0001 | **0,3579 ± 0,0630** | 0,0919 ± 0,0050 |
| Davies-Bouldin Test ↓ | 2,3896 ± 0,0000 | 2,3368 ± 0,0039 | **1,1548 ± 0,1940** | 2,2743 ± 0,0666 |
| ARI Train ↑ | **1,0000 ± 0,0000** | 0,8761 ± 0,1590 | 0,3623 ± 0,3197 | 0,2655 ± 0,0971 |
| ARI Test ↑ | **1,0000 ± 0,0000** | 0,8697 ± 0,1682 | 0,3622 ± 0,3223 | 0,2534 ± 0,0885 |
| ROC-AUC Val ↑ | 0,8541 | 0,8226 | 0,8243 ± 0,0062 | **0,8624 ± 0,0059** |
| ROC-AUC Test ↑ | 0,8533 | 0,8250 | 0,8229 ± 0,0077 | **0,8557 ± 0,0012** |
| F1 Val ↑ | 0,5783 | 0,5347 | 0,5458 ± 0,0143 | **0,5830 ± 0,0047** |
| F1 Test ↑ | **0,5935** | 0,5459 | 0,5463 ± 0,0160 | 0,5778 ± 0,0069 |
| Precision Test | **0,4789** | 0,4227 | 0,4298 | 0,4681 |
| Recall Test | **0,7803** | 0,7705 | 0,7495 | 0,7548 |
| Accuracy Test | **0,7827** | 0,7393 | 0,7469 | 0,7757 |
| Gap churn Val seed 42 (pp) | 37,73 | 37,53 | 22,78 | 38,91 |
| Gap churn Test seed 42 (pp) | 44,15 | 44,19 | 22,97 | 39,99 |
| Gap churn Test rata-rata 5 seed (pp) | **44,15** | 44,53 | 23,61 | 30,07 |

### 3.2 Apa yang tereplikasi dan apa yang tidak

- **ROC-AUC tereplikasi.** M1 utama Test **0,8557** > B1 **0,8533** (+0,0024) > B2 0,8250 (+0,0307) dan > B3 0,8229. M1 utama > B1 pada **5/5 seed** Test (0,8545–0,8576). Namun margin atas B1 menyusut tajam dari +0,0083 di Val menjadi +0,0024 di Test; delta Val→Test M1 utama −0,0067 (B1 −0,0008; B2 +0,0025).
- **F1 tidak tereplikasi.** M1 utama Test **0,5778** < B1 **0,5935** (−0,0157), dan kalah pada **0/5 seed** (F1 per seed 0,5721–0,5885, semuanya di bawah 0,5935). B1 naik +0,0152 dari Val ke Test, sedangkan M1 utama turun −0,0052. Semua konfigurasi M1 berada di bawah B1 pada F1 Test (0,5746–0,5804). M1 tetap mengalahkan B2 pada F1 Test (+0,0319).
- **Penyebab teknis F1:** pada Test, B1 mengalahkan M1 pada precision (0,4789 vs 0,4681) **dan** recall (0,7803 vs 0,7548) pada threshold 0,5—jadi penurunan F1 bukan sekadar trade-off precision–recall, melainkan pergeseran probabilitas probe yang membuat lebih sedikit prediksi positif M1 tepat sasaran. Karena threshold tidak boleh di-tuning pada Test, hasil ini dilaporkan apa adanya sebagai keterbatasan threshold-dependent; ROC-AUC (ranking) tetap menunjukkan M1 sedikit lebih baik.
- **Geometri & stabilitas tidak berubah drastis dari Train ke Test.** ARI Train vs Test hampir identik untuk semua metode (M1 0,2655 → 0,2534; B2 0,8761 → 0,8697; B3 0,3623 → 0,3622). Silhouette/DBI Test M1 (0,0919 / 2,2743) juga mendekati Train (0,0925 / 2,2708). Jadi kelemahan M1 bukan artefak split—ia konsisten di data baru.
- **Rata-rata gap churn antar klaster.** Seed 42 memberi gap Test 39,99 pp (setara B1/B2 44 pp), tetapi rata-rata 5 seed hanya **30,07 pp** (kisaran 18,8–40,0 pp). B1/B2 stabil di ± 44 pp. Profil seed 42 karenanya adalah ilustrasi yang relatif optimistis terhadap rata-rata seed.

---

## 4. Acceptance & konfirmasi ablasi pada Test

![Kurva ROC linear probe pada Test holdout](figures/05_test_roc_curves.png)

### 4.1 Definisi dan status

Kriteria PRD: minimal satu konfigurasi M1 mengungguli **B1 dan B2** pada metrik *downstream* (ROC-AUC **atau** F1) **atau** stabilitas (ARI), rata-rata 5 seed. Karena ARI B1 = 1,0000, jalur stabilitas tidak mungkin dilalui; satu-satunya jalur adalah downstream. **Longgar** = minimal satu metrik downstream di atas B1 dan B2; **ketat** = ROC-AUC **dan** F1 keduanya di atas B1 dan B2.

| Config | Peran | ROC-AUC Val | F1 Val | ROC-AUC Test | F1 Test | ARI Test | Lulus Val (longgar/ketat) | Lulus Test (longgar/ketat) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `M1_p04_t02` | **main** | **0,8624** | 0,5830 | **0,8557** | 0,5778 | 0,2534 | Ya / **Ya** | Ya / Tidak |
| `M1_p02_t02` | ablation_p | 0,8611 | 0,5831 | 0,8533 | 0,5797 | 0,2429 | Ya / **Ya** | Tidak / Tidak |
| `M1_p04_t01` | ablation_tau | 0,8601 | **0,5860** | 0,8551 | 0,5804 | 0,2222 | Ya / **Ya** | Ya / Tidak |
| `M1_p04_t05` | ablation_tau | 0,8602 | 0,5743 | 0,8532 | 0,5798 | 0,5566 | Ya / Tidak | Tidak / Tidak |
| `M1_p06_t02` | ablation_p | 0,8538 | 0,5670 | 0,8488 | 0,5746 | 0,5378 | Tidak / Tidak | Tidak / Tidak |
| **Baseline B1 Test** | — | 0,8541 | 0,5783 | 0,8533 | **0,5935** | **1,0000** | — | — |
| **Baseline B2 Test** | — | 0,8226 | 0,5347 | 0,8250 | 0,5459 | 0,8697 | — | — |

### 4.2 Selisih terhadap baseline di Test

| Config | Δ ROC-AUC vs B1 | Δ F1 vs B1 | Δ ROC-AUC vs B2 | Δ F1 vs B2 | Seed AUC > B1 | Seed F1 > B1 |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `M1_p04_t02` | **+0,0024** | −0,0157 | **+0,0307** | **+0,0319** | 5/5 | 0/5 |
| `M1_p02_t02` | −0,0001 | −0,0138 | +0,0282 | +0,0338 | 2/5 | 0/5 |
| `M1_p04_t01` | **+0,0018** | −0,0131 | +0,0301 | +0,0346 | 3/5 | 0/5 |
| `M1_p04_t05` | −0,0001 | −0,0137 | +0,0282 | +0,0339 | 2/5 | 0/5 |
| `M1_p06_t02` | −0,0045 | −0,0190 | +0,0238 | +0,0287 | 2/5 | 0/5 |

- **Validation (Fase 3) tetap valid:** 4 konfigurasi lulus longgar (`M1_p04_t02`, `M1_p02_t02`, `M1_p04_t01`, `M1_p04_t05`), 3 lulus ketat (`M1_p04_t02`, `M1_p02_t02`, `M1_p04_t01`); `M1_p06_t02` gagal.
- **Test:** 2 konfigurasi lulus longgar (`M1_p04_t02`, `M1_p04_t01`) melalui ROC-AUC saja; **0 lulus ketat**. `M1_p02_t02` dan `M1_p04_t05` gagal tipis karena ROC-AUC 0,8533 vs B1 0,8533 (selisih −0,0001; hanya 2/5 seed di atas B1).
- **Konfirmasi ablasi di Test.** Urutan ROC-AUC Test: `M1_p04_t02` 0,8557 > `M1_p04_t01` 0,8551 > `M1_p02_t02` 0,8533 > `M1_p04_t05` 0,8532 > `M1_p06_t02` 0,8488. Setting utama tetap terbaik pada ROC-AUC dan $p=0,6$ tetap terburuk—konsisten dengan Val. Urutan F1 Test: `M1_p04_t01` 0,5804 > `M1_p04_t05` 0,5798 > `M1_p02_t02` 0,5797 > `M1_p04_t02` 0,5778 > `M1_p06_t02` 0,5746 (semua di bawah B1). Trade-off stabilitas–downstream juga terulang: ARI Test tertinggi pada $\tau=0,5$ (0,5566) dan $p=0,6$ (0,5378), sedangkan ROC-AUC tertinggi pada setting utama.
- **Interpretasi acceptance:** M1 utama lulus kriteria PRD secara harfiah (salah satu metrik downstream, ROC-AUC, di atas B1 dan B2). Namun bila PRD dimaknai ketat sebagai kedua metrik ROC-AUC dan F1, M1 **belum lulus** di Test. Laporan dan paper harus menyatakan keduanya secara transparan.

---

## 5. Stabilitas antar-seed & per-seed di Test

![Stabilitas per-seed dan ARI Train vs Test](figures/06_test_seed_stability.png)

### 5.1 ARI pairwise Train vs Test

| Metode | ARI Train (mean ± std) | Train min–max | ARI Test (mean ± std) | Test min–max |
| :--- | ---: | ---: | ---: | ---: |
| B1 | **1,0000 ± 0,0000** | 1,0000–1,0000 | **1,0000 ± 0,0000** | 1,0000–1,0000 |
| B2 | 0,8761 ± 0,1590 | 0,6911–1,0000 | 0,8697 ± 0,1682 | 0,6744–1,0000 |
| B3 | 0,3623 ± 0,3197 | 0,0005–0,9486 | 0,3622 ± 0,3223 | 0,0006–0,9623 |
| `M1_p04_t02` | 0,2655 ± 0,0971 | 0,1108–0,3980 | 0,2534 ± 0,0885 | 0,1135–0,3692 |
| `M1_p02_t02` | 0,2499 ± 0,0894 | 0,1549–0,4676 | 0,2429 ± 0,0821 | 0,1529–0,4404 |
| `M1_p04_t01` | 0,2202 ± 0,1250 | 0,0937–0,5079 | 0,2222 ± 0,1296 | 0,0956–0,5163 |
| `M1_p04_t05` | 0,5584 ± 0,0743 | 0,4292–0,6944 | 0,5566 ± 0,0736 | 0,4241–0,6864 |
| `M1_p06_t02` | 0,5513 ± 0,0716 | 0,4570–0,6845 | 0,5378 ± 0,0705 | 0,4479–0,6659 |

### 5.2 M1 utama per seed ($k=5$)

| Seed | Sil Train | DBI Train | Sil Test | DBI Test | ROC-AUC Val | ROC-AUC Test | F1 Val | F1 Test | Precision Test | Recall Test | Gap churn Test (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0,1015 | 2,2664 | 0,0985 | 2,2886 | 0,8630 | 0,8576 | 0,5846 | 0,5885 | 0,4748 | 0,7738 | 39,99 |
| 43 | 0,0883 | 2,1956 | 0,0887 | 2,1653 | 0,8668 | 0,8556 | 0,5850 | 0,5721 | 0,4609 | 0,7541 | 23,05 |
| 44 | 0,0923 | 2,3704 | 0,0959 | 2,3469 | 0,8562 | 0,8545 | 0,5872 | 0,5729 | 0,4696 | 0,7344 | 35,20 |
| 45 | 0,0904 | 2,2922 | 0,0883 | 2,2932 | 0,8567 | 0,8553 | 0,5751 | 0,5807 | 0,4696 | 0,7607 | 33,29 |
| 46 | 0,0898 | 2,2290 | 0,0879 | 2,2775 | 0,8695 | 0,8555 | 0,5830 | 0,5747 | 0,4654 | 0,7508 | 18,82 |

- **ROC-AUC Test sangat stabil antar-seed** (± 0,0012; semua seed 0,8545–0,8576 > B1 0,8533). Variasi seed terutama muncul pada F1 Test (± 0,0069; 0,5721–0,5885) dan gap churn (18,8–40,0 pp).
- **Val→Test per seed M1 utama:** ROC-AUC turun di 5/5 seed; F1 naik hanya di seed 42 (+0,0040) dan seed 45 (+0,0057), turun di seed 43, 44, 46. Sebaliknya B1 (deterministik) F1 naik +0,0152. Jadi generalisasi F1 M1 yang lebih rendah bukan dipicu satu seed outlier.
- **Seed 42 profil** dipilih sebagai seed referensi sejak Fase 2 (bukan dipilih karena hasil Test). Gap churn Test seed 42 (39,99 pp) adalah yang tertinggi di antara 5 seed, sehingga profil seed 42 cenderung **optimistis**.

---

## 6. Profil segmen Test (seed 42) & interpretasi bisnis

![Profil churn segmen Test](figures/07_cluster_profiles_test.png)

![Heatmap profil M1 utama pada Test](figures/08_profile_heatmap_m1_test.png)

### 6.1 Profil M1 utama (`M1_p04_t02`, seed 42)

| Risiko | Klaster | n Test | Share Test | Usia median (IQR) | Balance median (IQR) | CreditScore median | NumProduk mean | Germany | Tidak aktif | Balance=0 | Produk≥3 | Churn Train | Churn Val | **Churn Test** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | 3 | 393 | 26,2% | 29 (26–30) | 98.684 (0–129.811) | 636 | 1,50 | 18,3% | 43,3% | 37,2% | 0,8% | 8,8% | 6,5% | **5,1%** |
| R2 | 0 | 266 | 17,7% | 37 (34–40) | 76.804 (0–119.463) | 736 | 1,64 | 22,2% | 52,6% | 45,9% | 1,9% | 14,4% | 17,4% | **11,7%** |
| R3 | 2 | 339 | 22,6% | 38 (35–41) | 104.948 (0–130.385) | 654 | 1,50 | 28,3% | 56,1% | 26,6% | 3,5% | 18,5% | 19,5% | **23,0%** |
| R4 | 1 | 258 | 17,2% | 40 (37–45) | 103.508 (0–131.397) | 581 | 1,49 | 32,2% | 58,5% | 30,6% | 3,1% | 30,1% | 23,6% | **25,6%** |
| R5 | 4 | 244 | 16,3% | 54 (49–60) | 95.620 (0–120.713) | 656 | 1,52 | 24,6% | 26,2% | 38,9% | 8,2% | 38,7% | 45,5% | **45,1%** |

Gradien churn R1→R5 **monoton di Train, Validation, dan Test**. Median usia 29 → 37 → 38 → 40 → 54 tahun. Perhatikan bahwa urutan risiko ditentukan dari churn **Train**, sehingga kenaikan churn Val/Test adalah konfirmasi independen, bukan hasil sorting.

### 6.2 Profil pembanding B1/B2/B3 (seed 42, Test)

| Metode | Risiko | Klaster | n Test | Usia med | Balance med | Germany | Tidak aktif | Balance=0 | NumProduk | Produk≥3 | Churn Train | Churn Val | Churn Test |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | R1 | 1 | 333 | 35 | 0 | 23,1% | 0,0% | 59,5% | 2,01 | 1,2% | 5,9% | 5,1% | 2,7% |
| B1 | R2 | 0 | 302 | 36 | 0 | 22,5% | 100,0% | 53,6% | 2,01 | 1,0% | 9,4% | 8,6% | 9,9% |
| B1 | R3 | 3 | 318 | 36 | 109.769 | 22,3% | 0,0% | 15,1% | 1,07 | 3,1% | 17,2% | 17,7% | 16,7% |
| B1 | R4 | 2 | 372 | 37 | 113.527 | 28,2% | 100,0% | 17,5% | 1,09 | 4,0% | 33,9% | 35,1% | 35,2% |
| B1 | R5 | 4 | 175 | 58 | 99.287 | 28,0% | 23,4% | 33,7% | 1,53 | 9,1% | 42,8% | 42,9% | 46,9% |
| B2 | R1 | 1 | 333 | 35 | 0 | 23,4% | 0,0% | 59,5% | 2,02 | 1,5% | 6,0% | 5,2% | 3,0% |
| B2 | R2 | 4 | 301 | 36 | 0 | 22,6% | 100,0% | 53,8% | 2,01 | 1,0% | 9,5% | 8,6% | 9,6% |
| B2 | R3 | 0 | 317 | 36 | 109.974 | 22,1% | 0,0% | 15,1% | 1,06 | 2,8% | 17,2% | 17,5% | 16,4% |
| B2 | R4 | 2 | 371 | 37 | 113.607 | 28,3% | 100,0% | 17,3% | 1,09 | 4,0% | 33,9% | 35,1% | 35,0% |
| B2 | R5 | 3 | 178 | 57 | 99.314 | 27,5% | 24,2% | 33,7% | 1,53 | 9,0% | 42,7% | 42,7% | 47,2% |
| B3 | R1 | 2 | 370 | 36 | 0 | 0,0% | 45,1% | 71,4% | 2,04 | 3,5% | 10,3% | 9,7% | 7,8% |
| B3 | R2 | 3 | 185 | 37 | 0 | 0,0% | 43,2% | 71,9% | 2,08 | 7,6% | 11,4% | 12,0% | 12,4% |
| B3 | R3 | 1 | 408 | 38 | 106.334 | 0,0% | 50,3% | 23,3% | 1,00 | 0,0% | 21,8% | 21,6% | 25,7% |
| B3 | R4 | 4 | 167 | 38 | 104.488 | 0,0% | 42,5% | 24,0% | 1,00 | 0,0% | 21,8% | 23,4% | 20,4% |
| B3 | R5 | 0 | 370 | 38 | 118.342 | 100,0% | 51,9% | 0,0% | 1,55 | 5,7% | 32,8% | 32,5% | 30,8% |

### 6.3 Interpretasi bisnis

- **B1/B2 (pola operasional klasik):** klaster terutama terpisah oleh keaktifan × saldo nol × jumlah produk. Segmen R1/R2 (saldo nol, produk ≈ 2) berisiko sangat rendah; R3 keempat (tidak aktif, saldo > 0, produk ≈ 1) churn ± 35%; R5 (usia ± 58, produk ≥ 3 ≈ 9%) churn 47%. Pola ini stabil antar-seed dan mudah diterjemahkan ke aturan bisnis.
- **M1 utama (gradien usia–risiko):** segmen R1 adalah nasabah muda (29 tahun) berisiko rendah; R2–R4 adalah usia menengah 37–40 dengan proporsi Jerman dan nasabah tidak aktif yang meningkat (Germany 22%→28%→32%; tidak aktif 53%→56%→59%); R4 menonjol dengan **median CreditScore terendah (581)** dan churn Test 25,6%. R5 adalah nasabah senior (54 tahun) dengan churn **45,1%** dan proporsi produk ≥ 3 tertinggi (8,2%), sebagian besar masih aktif.
- **Implikasi retensi:** prioritas utama adalah R5 (senior, terutama pemegang ≥ 3 produk) dan R4 (usia 37–40, Jerman, tidak aktif, CreditScore rendah). R1 dapat dihindarkan dari intervensi retensi mahal. Ini menunjukkan nilai tambah representasi kontrastif untuk **segmentasi berbasis siklus hidup/usia**, berbeda dari aturan aktif–saldo B1.
- **Peringatan operasional:** profil di atas hanya untuk seed 42. Karena ARI Test 0,2534 dan gap churn rata-rata 5 seed hanya 30,07 pp, klaster yang sama tidak identik antar-seed. Segmentasi M1 belum dapat dipakai untuk penugasan segmen individual tanpa stabilisasi/ensemble; untuk seed lain anggota klaster R5 bisa berbeda.

---

## 7. Analisis nasabah borderline (Test, seed 42)

![Analisis nasabah borderline](figures/09_borderline_analysis.png)

*Centroid margin* mengukur seberapa dekat nasabah Test ke batas antara dua klaster pada ruang embedding masing-masing metode. Q1 = 20% paling dekat batas; Q5 = 20% paling dalam.

| Metode | Churn Q1 (dekat batas) | Churn Q5 (core) | Selisih Q1−Q5 | Churn keseluruhan | % silhouette<0 | Churn silhouette<0 | Churn silhouette≥0 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | **42,7%** | 17,0% | **+25,7 pp** | 20,3% | 2,3% | **52,9%** | 19,6% |
| B2 | **43,0%** | 18,3% | **+24,7 pp** | 20,3% | 2,3% | **52,9%** | 19,6% |
| B3 | 28,3% | 7,0% | +21,3 pp | 20,3% | 0,0% | — | 20,3% |
| `M1_p04_t02` | 24,3% | 17,7% | **+6,7 pp** | 20,3% | 4,9% | 21,9% | 20,3% |

**Sebaran kuintil M1 utama (Test):**

| Kuintil | n | Margin mean | Churn Test | Silhouette sampel mean | Proba probe mean | Usia median | Germany | Tidak aktif |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q1 (terdekat batas) | 300 | 0,076 | 24,3% | 0,013 | 0,441 | 38,5 | 29,0% | 49,0% |
| Q2 | 300 | 0,233 | 17,3% | 0,048 | 0,401 | 38,0 | 22,7% | 49,7% |
| Q3 | 300 | 0,432 | 20,0% | 0,088 | 0,408 | 38,0 | 26,3% | 51,0% |
| Q4 | 300 | 0,685 | 22,3% | 0,135 | 0,402 | 37,0 | 24,7% | 47,0% |
| Q5 (core) | 300 | 1,137 | 17,7% | 0,208 | 0,320 | 29,0 | 20,7% | 41,7% |

- **B1/B2: batas klaster = garis risiko.** Q1 berchurn ≈ 43% (lebih dari dua kali rata-rata) dan nasabah dengan silhouette negatif berchurn 52,9%. Ini karena klaster B1/B2 memisahkan segmen senior (R5) dari sisanya; nasabah di perbatasan R5/segmen lain memang risiko tinggi. Secara operasional, ketidakpastian klaster B1/B2 justru menandai nasabah yang perlu ditinjau.
- **B3: Q1 lebih berisiko daripada core (28,3% vs 7,0%)** tetapi klaster B3 tidak stabil antar-seed dan churn totalnya rendah.
- **M1 utama: batas klaster tidak menandai risiko ekstrem.** Q1 hanya +6,7 pp di atas Q5 dan sebarannya tidak monoton (Q2 17,3%, Q3 20,0%, Q4 22,3%); nasabah bersilhouette negatif berchurn 21,9% ≈ rata-rata 20,3%. Median usia Q1 38,5 tahun (bukan kelompok senior), dan proba probe Q1 (0,441) memang lebih tinggi dari Q5 (0,320), tetapi churn-nya hanya sedikit di atas rata-rata. Artinya, **K-Means pada manifold kontrastif memotong gradient risiko secara miring**: nasabah yang dekat batas bukan kelompok risiko tersendiri, sehingga label klaster M1 untuk nasabah ambigu tidak boleh ditafsirkan tajam.
- Temuan ini melengkapi *failure mode* stabilitas: bukan hanya identitas klaster bergeser antar-seed, tetapi **batas klaster M1 juga tidak sejajar dengan pemisahan risiko** seperti pada B1/B2.

---

## 8. UMAP 2D: fit pada Train, transform Val/Test

![UMAP diwarnai klaster K-Means](figures/01_umap_clusters.png)

![UMAP diwarnai churn Train](figures/02_umap_churn.png)

![UMAP M1 utama: overlay split dan churn Val/Test](figures/03_umap_m1_splits.png)

**Ringkasan kuantitatif UMAP (seed 42, Train 7.000):**

| Metode | n_neighbors | min_dist | Silhouette 2D klaster Train | Silhouette 2D churn Train | Std sumbu-1 | Std sumbu-2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 15 | 0,1 | −0,0053 | 0,0186 | 7,74 | 7,79 |
| B2 | 15 | 0,1 | −0,0082 | 0,0200 | 8,38 | 7,98 |
| B3 | 15 | 0,1 | **0,2687** | −0,0043 | 9,77 | 9,57 |
| `M1_p04_t02` | 15 | 0,1 | −0,0557 | **0,0228** | 3,49 | 2,91 |

- **B1/B2:** klaster tidak terpisah tajam di UMAP 2D (siluet ≈ 0/−0,01) karena K-Means mempartisi ruang 18D/10D yang tidak dapat direpresentasikan sempurna di 2D; churn juga tidak membentuk pulau (siluet ≈ 0,02).
- **B3:** membentuk **pulau-pulau kompak** di UMAP (siluet klaster 2D 0,269) sesuai Silhouette ruang latent 0,3587. Namun pewarnaan churn acak di dalam pulau (siluet churn 2D −0,0043): klaster B3 adalah klaster rekonstruksi/populasi, bukan risiko.
- **M1 utama:** klaster K-Means **tumpang tindih** di UMAP (siluet klaster 2D −0,0557, terendah). Sebaliknya gradien churn 2D sedikit positif (0,0228, tertinggi di antara empat metode): ruang kontrastif menyimpan pemisahan risiko halus yang tidak ditangkap oleh partisi K-Means bulat. Ini konsisten dengan ROC-AUC M1 yang tinggi tetapi ARI/Silhouette rendah.
- **Overlay split M1 (gambar 3):** titik Val dan Test hasil `transform` jatuh di dalam amplop Train tanpa pola *out-of-distribution*; kantong churn Val/Test menyerupai Train. Tidak ada bukti pergeseran distribusi besar antar split, sehingga evaluasi Test adalah uji generalisasi yang wajar.
- **Catatan metodologis:** UMAP hanya untuk inspeksi kualitatif; jarak dan kepadatan di 2D tidak dipakai untuk menghitung metrik utama. UMAP di-fit hanya pada Train untuk menghindari kebocoran transduktif.

---

## 9. HDBSCAN eksploratif pada embedding M1 utama (Train)

![Eksplorasi HDBSCAN](figures/10_hdbscan_exploration.png)

**Grid eksploratif pada embedding M1 utama seed 42 (Train 7.000):**

| min_cluster_size | min_samples | n_clusters | Noise | Silhouette non-noise | DBI non-noise | Churn gap klaster | Klaster terbesar |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 5 | 24 | 61,4% | 0,0788 | 2,5366 | 58,55 pp | 258 |
| 100 | 5 | 11 | 70,0% | 0,0830 | 2,6234 | 57,39 pp | 320 |
| 200 | 5 | 5 | 61,6% | 0,0812 | 2,6321 | 30,01 pp | 998 |
| 300 | 5 | 4 | 58,5% | 0,0784 | 3,0610 | 26,80 pp | 998 |
| 50 | 10 | 2 | 49,0% | 0,0403 | 2,2191 | 9,33 pp | 3505 |
| **100** | **10** | **6** | **80,1%** | **0,1235** | **2,3342** | **34,55 pp** | 494 |
| 200 | 10 | 2 | 79,4% | 0,1744 | 2,1329 | 28,02 pp | 769 |
| 300 | 10 | 2 | 79,4% | 0,1744 | 2,1329 | 28,02 pp | 769 |

**Stabilitas 5 seed pada konfigurasi terpilih (`min_cluster_size=100`, `min_samples=10`):**

| Seed | n_clusters | n_clustered | Noise | Silhouette non-noise | Churn gap (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 6 | 1.395 | 80,1% | 0,1235 | 34,55 |
| 43 | 3 | 860 | 87,7% | 0,1053 | 9,64 |
| 44 | 13 | 2.220 | 68,3% | 0,1357 | 47,21 |
| 45 | 4 | 1.422 | 79,7% | 0,1522 | 9,86 |
| 46 | 2 | 1.758 | 74,9% | 0,0361 | 10,60 |

- **Tidak ada klaster berdensitas tinggi.** Pada semua 8 kombinasi grid, 49,0%–80,1% nasabah Train menjadi noise; jumlah klaster 2–24; Silhouette non-noise hanya 0,040–0,174 dan DBI 2,13–3,06. Konfigurasi terpilih melabeli hanya 1.395/7.000 nasabah (20%) sisanya noise 80,1%.
- **Stabilitas lebih baik dari KMeans M1 tetapi tidak memadai:** ARI pairwise 5 seed HDBSCAN **0,4540 ± 0,0717** (min 0,3418; maks 0,5912) > KMeans M1 0,2655, tetapi jumlah klaster berubah 2–13 antar-seed, noise 68,3%–87,7%, dan churn gap 9,6–47,2 pp. ARI ini masih jauh di bawah B2 (0,8697) dan B1 (1,0000) pada Test.
- **Implikasi:** data tabular campuran ini tidak membentuk pulau-pulau padat di embedding kontrastif; mayoritas nasabah berada di daerah kepadatan rendah/berkelanjutan. HDBSCAN bukan solusi praktis untuk segmentasi 5 segmen yang dapat ditindaklanjuti, dan tidak dipakai untuk acceptance. Temuan ini menguatkan diagnosis *smooth manifold / cluster–representation mismatch*: persoalan bukan sekadar K-Means, melainkan geometri ruang latent yang kontinu.

---

## 10. Failure modes: sintesis

1. **Partial downstream replication (F1 tidak bertahan).** Di Validation M1 utama unggul pada ROC-AUC dan F1; di Test hanya ROC-AUC (0,8557 vs B1 0,8533; +0,0024; 5/5 seed) yang bertahan, sedangkan F1 kalah (0,5778 vs 0,5935; 0/5 seed). B1 menguat di Test (+0,0152 F1) sementara M1 melemah (−0,0052). Karena threshold tetap 0,5 dan tidak di-tuning pada Test, keunggulan M1 harus dipahami sebagai keunggulan **ranking** (ROC-AUC), bukan klasifikasi biner pada threshold 0,5. Acceptance ketat Val (3 config) → Test (0 config); acceptance longgar Val (4) → Test (2: `M1_p04_t02`, `M1_p04_t01`).
2. **Ketidakstabilan klaster.** ARI Test M1 utama 0,2534 (Train 0,2655), konsisten di Test dan bukan artefak split; ARI tertinggi M1 hanya 0,5566 ($\tau=0,5$), jauh di bawah B1 (1,0000) dan B2 (0,8697). Sensitivitas $k=2\ldots8$ di Fase 3 menunjukkan ARI tidak pernah > 0,27 untuk konfigurasi utama. Konsekuensi operasional: gap churn Test seed 42 (39,99 pp) turun ke rata-rata 30,07 pp di 5 seed; profil seed 42 optimistis.
3. **Cluster–representation mismatch & geometri.** Silhouette Test M1 0,0919 (terendah) dan klaster tumpang tindih di UMAP (siluet 2D −0,056), meski DBI (2,2743) sedikit lebih baik dari B1/B2 dan siluet churn 2D positif tipis (0,023). K-Means mengharapkan klaster bulat terpisah pada manifold halus; hasilnya partisi bergeser antar-seed tetapi linear probe tetap membaca risiko dengan baik (ROC-AUC > B1) — informasi tidak hilang, hanya tidak terklaster secara stabil.
4. **Batas klaster tidak sejajar risiko.** Analisis borderline: B1/B2 Q1 ≈ 43% churn vs core 17–18% (silhouette negatif 52,9% churn); M1 Q1 24,3% vs core 17,7% (+6,7 pp, non-monoton) dan silhouette negatif 4,9% justru berchurn 21,9% ≈ rata-rata. Nasabah ambigu M1 bukan kelompok risiko ekstrem.
5. **HDBSCAN bukan penyelamat.** 49–80% noise, jumlah klaster 2–13 antar-seed, ARI 0,4540; tidak ada klaster berdensitas tinggi. Alternatif non-Euclidean tidak menyelesaikan masalah pada dataset ini.
6. **Spesifikasi augmentasi & keterbatasan probe.** Seperti dicatat Fase 3, donor batch untuk SCARF dapat menghasilkan kombinasi fitur diskret yang tidak lazim; linear probe memakai threshold 0,5 tanpa kalibrasi dan `class_weight="balanced"` yang menaikkan recall relatif terhadap precision. Kalibrasi threshold pada Validation (bukan Test) dapat diuji di future work, tetapi tidak dapat dijadikan klaim pada Test saat ini.
7. **Ancaman validitas.** Satu dataset publik (10.000 nasabah, satu bank), satu split 70/15/15, 5 seed, seed referensi 42 dipilih sejak Fase 2 (sebelum Test), UMAP hanya 2D untuk visual, HDBSCAN hanya eksploratif. Generalisasi ke bank/dataset lain belum diuji.

---

## 11. Keterbatasan, rekomendasi, dan artefak

### 11.1 Rekomendasi untuk Fase 5 (paper)

- **Narasi utama yang jujur:** representasi kontrastif M1 memberikan **keunggulan ranking risiko (ROC-AUC) yang konsisten namun kecil** di atas baseline pada Test (0,8557 vs 0,8533; 5/5 seed), tetapi **belum memberikan keunggulan F1 yang ketat** (0,5778 vs 0,5935) maupun **stabilitas klaster** (ARI 0,2534 vs 1,0000/0,8697). K-Means pada manifold kontrastif belum stabil; HDBSCAN bukan alternatif viable; profil seed 42 informatif tetapi belum stabil antar-seed.
- Laporkan acceptance **Val dan Test terpisah**, serta **longgar vs ketat**, termasuk angka F1 Test yang tidak bereplikasi.
- **Kontribusi metodologis:** *failure-mode analysis* yang terdokumentasi (partial downstream replication, cluster–representation mismatch, borderline non-enrichment, ketiadaan density clusters) dan protokol anti-leakage Test sekali pakai yang tervalidasi.
- **Future work:** stabilisasi/ensemble K-Means (konsensus klaster), regularisasi kontrastif yang mendorong struktur klaster, kalibrasi threshold pada Validation, evaluasi multi-dataset.

### 11.2 Artefak Fase 4

- **Konfigurasi:** `configs/phase4.yaml`
- **Implementasi:** `src/phase4_evaluation.py`, `scripts/run_phase4.py`, `scripts/build_phase4_notebook.py`, `scripts/validate_phase4.py`
- **Tabel (`reports/phase4/tables/`):** `test_per_seed.csv` (40 run), `test_summary.csv`, `ari_stability_train_test.csv`, `val_test_delta.csv`, `test_ablation_confirmation.csv`, `test_acceptance_summary.csv`, `cluster_profiles_test.csv`, `borderline_summary_test.csv`, `borderline_overall.csv`, `umap_summary.csv`, `hdbscan_sweep.csv`, `hdbscan_seed_stability.csv`, `hdbscan_ari_summary.csv`
- **Gambar (`reports/phase4/figures/`):** 10 gambar (01–10)
- **Artefak data (`data/phase4/`):** `embeddings/` (Test B1, B2, B3 ×5, M1 ×25), `clusters_test/`, `probe_proba/`, `umap/` (koordinat Train/Val/Test untuk 4 metode), `hdbscan/` (label Train 5 seed), `experiment_metadata.json`
- **Notebook tereksekusi:** `notebooks/04_evaluation_phase4.ipynb`
- **Validasi:** `python scripts/validate_phase4.py`

### 11.3 Reproduksibilitas

```bash
pip install -r requirements-phase4.txt --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/run_phase4.py
python scripts/validate_phase4.py
```

`run_phase4.py` memuat split Train/Val/Test, menghitung embedding Test dari model Tersimpan (tanpa fitting pada Test), menjalankan evaluasi 40 run, profil, borderline, UMAP, HDBSCAN, menulis seluruh tabel/gambar/metadata, lalu membangun dan mengeksekusi notebook. Seed, hyperparameter, dan path tercatat di `configs/phase4.yaml` serta `data/phase4/experiment_metadata.json`.

**Pernyataan penutup.** Fase 4 menunjukkan bahwa hasil Fase 3 **hanya terkonfirmasi sebagian** pada Test holdout: M1 utama lebih baik dari baseline pada *ranking* risiko (ROC-AUC), tetapi belum pada F1 threshold 0,5 maupun stabilitas klaster. Dengan demikian klaim paper harus dibatasi pada keunggulan ranking yang kecil namun konsisten dan pada analisis kegagalan yang jujur—bukan pada klaim segmentasi stabil atau pengganti baseline secara menyeluruh.
