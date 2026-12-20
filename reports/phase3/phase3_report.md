# Laporan Fase 3 — M1: Contrastive Tabular Encoder (SCARF + NT-Xent) dan Ablasi

**Tanggal eksekusi:** 20 Desember 2026
**Metode:** M1 — Contrastive Tabular Encoder (SCARF-style corruption + NT-Xent) + K-Means
**Status:** selesai dan tervalidasi (`python scripts/validate_phase3.py`)
**Held-out Test:** **tidak dimuat dan tidak disentuh** di Fase 3; seluruh keputusan dan evaluasi memakai Train dan Validation dari Fase 1.

---

## 1. Ringkasan eksekutif

Fase 3 mengimplementasikan dan mengevaluasi metode utama **M1** sesuai PRD, yaitu encoder tabular kontrastif dengan augmentasi **SCARF-style** dan loss **NT-Xent/InfoNCE**, diikuti K-Means `k = 5` dengan protokol evaluasi yang identik dengan Fase 2. Lima konfigurasi dijalankan pada 5 seed yang sama: konfigurasi utama $(p=0,4;\ \tau=0,2)$ yang ditetapkan *a priori* sebagai titik tengah grid PRD, ablasi $p \in \{0,2;\ 0,4;\ 0,6\}$ pada $\tau=0,2$, dan ablasi $\tau \in \{0,1;\ 0,2;\ 0,5\}$ pada $p=0,4$ (25 pelatihan encoder).

**Hasil pokok:**

1. **Acceptance PRD terpenuhi pada metrik *downstream*.** Konfigurasi utama **M1_p04_t02** mengalahkan **B1** dan **B2** pada **ROC-AUC dan F1** sekaligus: ROC-AUC Validation **0,8624 ± 0,0059** (B1 0,8541; B2 0,8226; B3 0,8243) dan F1 Validation **0,5830 ± 0,0047** (B1 0,5783; B2 0,5347; B3 0,5458). ROC-AUC M1 utama lebih tinggi dari B1 pada **5/5 seed** dan F1 lebih tinggi pada **4/5 seed**. Dua konfigurasi ablasi lain—**M1_p02_t02** dan **M1_p04_t01**—juga lulus ketat (kedua metrik di atas B1 dan B2).
2. **Namun M1 belum unggul pada stabilitas klaster.** ARI pairwise antar-seed M1 utama hanya **0,2655 ± 0,0971** (minimum 0,1108), jauh di bawah B1 (1,0000), B2 (0,8761), bahkan B3 (0,3623). Tidak ada konfigurasi M1 yang ARI-nya mendekati B2; ARI tertinggi hanya 0,5584 pada $\tau=0,5$.
3. **Geometri internal M1 utama juga bukan yang terbaik.** Silhouette 0,0925 (di bawah B1 0,1195 dan B2 0,1240); DBI 2,2708 (lebih baik dari B1/B2, tetapi jauh di atas B3 1,1538).
4. **Tidak terjadi representation collapse.** Effective rank M1 utama 34,46 dari 64 (± 0,37) dan std minimum dimensi 0,009–0,057 di semua seed. Kelemahan M1 adalah **ketidakstabilan partisi K-Means pada ruang latent yang halus**, bukan kehilangan informasi risiko—informasi itu justru paling terbaca oleh linear probe.
5. **Ablasi $p$ dan $\tau$ menunjukkan trade-off yang konsisten:** memperberat korupsi ($p$ naik) atau melunakkan temperatur ($\tau$ naik) meningkatkan Silhouette/ARI hingga ARI 0,55, tetapi menurunkan F1 hingga di bawah B1 pada setting ekstrem. Setting tengah $(0,4;\ 0,2)$ adalah kompromi terbaik untuk *downstream*.

---

## 2. Implementasi metode

### 2.1 Augmentasi SCARF-style

Untuk setiap sampel pada batch Training, dua view positif independen dibentuk dengan aturan berikut:

- Matriks 18D dari Fase 1 dipartisi menjadi **10 grup fitur asli**: 5 fitur numerik (masing-masing 1 kolom) dan 5 fitur kategorikal (blok one-hot: `Geography` 3 kolom, `Gender` 2, `NumOfProducts` 4, `HasCrCard` 2, `IsActiveMember` 2).
- Untuk setiap grup dan setiap sampel, dengan probabilitas $p$ grup tersebut diganti dengan nilai milik **baris donor acak pada batch yang sama** (aproksimasi distribusi marginal fitur pada batch Training). Untuk fitur kategorikal, **seluruh blok one-hot** disalin dari baris donor sehingga vektor hasil augmentasi tetap valid (tepat satu kategori aktif).
- `Dropout(0.1)` pada setiap lapisan encoder dan projection head memberi regularisasi tambahan; tidak ada jitter Gaussian pada `Balance`/`Age` sesuai catatan Fase 1.

Verifikasi unit: $p=0$ identik dengan input; $p=1$ mengganti semua grup dan tetap one-hot valid; laju korupsi empiris $p=0,4$ pada 4.096 sampel = 0,399; blok kategorikal hasil augmentasi selalu subset blok donor asli.

### 2.2 Encoder, projection head, dan NT-Xent

- **Encoder $f_\theta$:** MLP `18 → 256 → 128 → 64` dengan `LayerNorm`, aktivasi `SiLU`, dan `Dropout(0.1)` pada setiap lapisan. Representasi $h = f_\theta(x) \in \mathbb{R}^{64}$ dipakai untuk clustering dan linear probe.
- **Projection head $g_\phi$:** MLP `64 → 64 → 32` (ReLU) yang **hanya** dipakai saat menghitung loss kontrastif; output $z \in \mathbb{R}^{32}$ dinormalisasi L2 di dalam loss.
- **Total parameter:** 53.152 (encoder + projection), sama untuk semua konfigurasi dan seed.
- **Loss NT-Xent/InfoNCE:** untuk batch $B$, dua view $z_1,z_2$ digabung menjadi $2B$ embedding ternormalisasi; setiap sampel positif berpasangan dengan view lainnya dan seluruh $2B-2$ lainnya menjadi negatif:
  $$\mathcal{L} = -\frac{1}{2B}\sum_{i=1}^{2B} \log \frac{\exp(\mathrm{sim}(z_i, z_{i^+})/\tau)}{\sum_{k \ne i}\exp(\mathrm{sim}(z_i, z_k)/\tau)}, \qquad \mathrm{sim}(u,v)=\frac{u^\top v}{\|u\|\|v\|}.$$
- **Optimisasi:** AdamW (`lr=1e-3`, `weight_decay=1e-4`), cosine annealing hingga `1e-5`, **60 epoch**, batch 256, `torch_threads=1`, `torch.use_deterministic_algorithms(True)`. Setiap seed melatih ulang encoder dari awal (inisialisasi bobot, urutan batch, dan augmentasi berbeda).
- **Fungsi pelatihan tidak menerima label maupun Validation.** Hanya `X_train` yang menjadi argumen data; linear probe dan profil Validation dihitung setelah encoder dibekukan.

### 2.3 Konfigurasi dan protokol evaluasi

| Config ID | Peran | $p$ | $\tau$ | Label |
| :--- | :--- | ---: | ---: | :--- |
| `M1_p04_t02` | **main (a priori)** | 0,4 | 0,2 | M1 (p=0,4, tau=0,2) |
| `M1_p02_t02` | ablation_p | 0,2 | 0,2 | M1 (p=0,2, tau=0,2) |
| `M1_p04_t01` | ablation_tau | 0,4 | 0,1 | M1 (p=0,4, tau=0,1) |
| `M1_p04_t05` | ablation_tau | 0,4 | 0,5 | M1 (p=0,4, tau=0,5) |
| `M1_p06_t02` | ablation_p | 0,6 | 0,2 | M1 (p=0,6, tau=0,2) |

Protokol clustering dan evaluasi sama persis dengan Fase 2:

- 5 seed `[42, 43, 44, 45, 46]`, seed referensi 42;
- K-Means Lloyd, `k-means++`, `n_init=20`, `max_iter=300`, `tol=1e-4`, $k=5$ untuk semua metode;
- **Silhouette, Davies-Bouldin, dan ARI pairwise** dihitung pada **Train** (label Train hasil fit K-Means per seed);
- **Linear probe** (`LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=5000)`, threshold 0,5) di-fit pada Train dan dievaluasi pada **Validation** (ROC-AUC, F1, precision, recall);
- **Profil klaster** (median/IQR, churn rate Train dan Validation) dihitung pada seed referensi; label Validation diperoleh dengan `predict` dari K-Means yang di-fit pada Train.

---

## 3. Dinamika pelatihan

![Kurva loss pelatihan](figures/01_training_loss_curves.png)

| Config | $p$ | $\tau$ | Loss awal | Loss akhir | Penurunan | Durasi rata-rata/run |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1_p02_t02` | 0,2 | 0,2 | 5,043 | 4,096 | 18,77% | 34,3 dtk |
| `M1_p04_t02` (utama) | 0,4 | 0,2 | 5,926 | 5,429 | 8,38% | 30,7 dtk |
| `M1_p04_t01` | 0,4 | 0,1 | 5,959 | 5,462 | 8,34% | 35,2 dtk |
| `M1_p04_t05` | 0,4 | 0,5 | 5,959 | 5,712 | 4,14% | 24,1 dtk |
| `M1_p06_t02` | 0,6 | 0,2 | 6,195 | 6,098 | 1,56% | 21,1 dtk |

Seluruh 25 run konvergen dan loss finite. Total waktu eksperimen Fase 3 adalah **828,2 detik (± 13,8 menit)** di CPU. Loss awal berbeda antar setting karena skala logits bergantung $\tau$ dan jumlah fitur yang bertahan setelah korupsi; oleh karena itu **loss akhir tidak sebanding antar konfigurasi** dan tidak boleh dipakai untuk memilih model. Penurunan loss terkecil pada $p=0,6$ (1,56%) mencerminkan tugas kontrastif yang sangat sulit: 6 dari 10 fitur asli diganti donor sehingga dua view nyaris tidak berbagi informasi.

---

## 4. Hasil utama dan perbandingan dengan baseline

![Perbandingan baseline vs M1 utama](figures/04_baseline_vs_m1.png)

### 4.1 Tabel komparasi lengkap ($k=5$, 5 seed)

| Family | Metode | Dim | Silhouette ↑ | DBI ↓ | ARI ↑ | ROC-AUC (Val) ↑ | F1 (Val) ↑ | Gap churn Val (pp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | B1 Raw scaled | 18 | 0,1195 ± 0,0000 | 2,3847 ± 0,0000 | **1,0000 ± 0,0000** | 0,8541 | 0,5783 | 37,73 |
| Baseline | B2 PCA(10) | 10 | 0,1240 ± 0,0002 | 2,3239 ± 0,0002 | 0,8761 ± 0,1590 | 0,8226 | 0,5347 | 37,53 |
| Baseline | B3 Autoencoder(8) | 8 | **0,3587 ± 0,0644** | **1,1538 ± 0,1986** | 0,3623 ± 0,3197 | 0,8243 ± 0,0062 | 0,5458 ± 0,0143 | 22,78 |
| Contrastive | `M1_p04_t02` **(utama)** | 64 | 0,0925 ± 0,0053 | 2,2708 ± 0,0667 | 0,2655 ± 0,0971 | **0,8624 ± 0,0059** | **0,5830 ± 0,0047** | **38,91** |
| Contrastive | `M1_p02_t02` | 64 | 0,0880 ± 0,0043 | 2,3444 ± 0,1381 | 0,2499 ± 0,0894 | 0,8611 ± 0,0041 | 0,5831 ± 0,0103 | 30,86 |
| Contrastive | `M1_p04_t01` | 64 | 0,1001 ± 0,0260 | 2,4286 ± 0,0696 | 0,2202 ± 0,1250 | 0,8601 ± 0,0025 | 0,5860 ± 0,0093 | 38,55 |
| Contrastive | `M1_p04_t05` | 64 | 0,1134 ± 0,0083 | 2,3597 ± 0,1010 | 0,5584 ± 0,0743 | 0,8602 ± 0,0049 | 0,5743 ± 0,0135 | 21,99 |
| Contrastive | `M1_p06_t02` | 64 | 0,1196 ± 0,0102 | 2,3189 ± 0,1356 | 0,5513 ± 0,0716 | 0,8538 ± 0,0016 | 0,5670 ± 0,0071 | 29,75 |

### 4.2 Metrik per seed konfigurasi utama

| Seed | Silhouette | DBI | ROC-AUC | F1 | Effective rank | min std dimensi |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 0,1015 | 2,2664 | 0,8630 | 0,5846 | 34,57 | 0,0329 |
| 43 | 0,0883 | 2,1956 | 0,8668 | 0,5850 | 34,95 | 0,0362 |
| 44 | 0,0923 | 2,3704 | 0,8562 | 0,5872 | 34,01 | 0,0571 |
| 45 | 0,0904 | 2,2922 | 0,8567 | 0,5751 | 34,18 | 0,0093 |
| 46 | 0,0898 | 2,2290 | 0,8695 | 0,5830 | 34,59 | 0,0300 |

Perhatikan seed 45: F1 0,5751 adalah satu-satunya seed yang F1-nya di bawah B1 (0,5783), sedangkan ROC-AUC semua seed > 0,8541. Rata-rata F1 tetap di atas B1 karena empat seed lain berada di 0,583–0,587.

### 4.3 ROC linear probe dan stabilitas antar-seed

![Kurva ROC linear probe](figures/08_probe_roc_curves.png)

![Heatmap ARI pairwise](figures/09_ari_pairwise_heatmaps.png)

- **ROC-AUC:** M1 utama (0,8624) > B1 (0,8541) > B3 (0,8243) > B2 (0,8226). Keunggulan atas B1 +0,0083 dan atas B2 +0,0398; atas B3 +0,0381.
- **F1:** M1 utama (0,5830) > B1 (0,5783) > B3 (0,5458) > B2 (0,5347). Keunggulan atas B1 +0,0047; atas B2 +0,0483.
- **ARI:** main config 0,2655 ± 0,0971 (minimum pasangan seed 43–44 = 0,1108; maksimum 43–46 = 0,3980). Kelima heatmap menunjukkan blok AR yang rendah dan tidak konsisten; bahkan konfigurasi paling stabil (`M1_p04_t05` 0,5584; `M1_p06_t02` 0,5513) belum mencapai B2 (0,8761).

### 4.4 Kesehatan embedding (tidak ada collapse)

![Kesehatan embedding](figures/05_embedding_health.png)

| Config | Effective rank (dari 64) | min std dimensi (minimum antar-seed) | min std dimensi (rata-rata) |
| :--- | ---: | ---: | ---: |
| `M1_p02_t02` | 34,25 ± 0,57 | 0,0035 | 0,0265 |
| `M1_p04_t01` | 35,06 ± 0,50 | 0,0419 | 0,0506 |
| `M1_p04_t02` | 34,46 ± 0,37 | 0,0093 | 0,0331 |
| `M1_p04_t05` | 33,39 ± 0,68 | 0,0141 | 0,0265 |
| `M1_p06_t02` | 33,05 ± 1,33 | 0,0127 | 0,0239 |

Tidak ada dimensi yang mati total; effective rank 33–35 berarti embedding memakai sekitar setengah dari 64 dimensi secara efektif (bandingkan B1 11,86/18, B2 9,89/10, B3 6,16/8). Ini menguatkan bahwa ARI rendah **bukan** akibat *representation collapse*, melainkan akibat tidak adanya struktur klaster diskret yang dominan di ruang latent, sehingga K-Means mudah bergeser antar-seed.

---

## 5. Studi ablasi

### 5.1 Ablasi laju korupsi $p$ (pada $\tau=0,2$)

![Ablasi p](figures/02_ablation_p.png)

| $p$ | Silhouette ↑ | DBI ↓ | ARI ↑ | ROC-AUC ↑ | F1 ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0,2 | 0,0880 | 2,3444 | 0,2499 | 0,8611 | 0,5831 |
| **0,4 (utama)** | 0,0925 | **2,2708** | 0,2655 | **0,8624** | 0,5830 |
| 0,6 | 0,1196 | 2,3189 | **0,5513** | 0,8538 | 0,5670 |

- Kenaikan $p$ dari 0,2 ke 0,6 menaikkan Silhouette (0,088 → 0,120) dan ARI (0,250 → 0,551), tetapi **menurunkan** ROC-AUC (0,861 → 0,854) dan F1 (0,583 → 0,567). Pada $p=0,6$, kedua metrik downstream berada di bawah B1 sehingga gagal acceptance.
- $p=0,4$ memberi ROC-AUC tertinggi pada grid $p$ dan DBI terbaik; $p=0,2$ hampir setara pada downstream (F1 0,5831 vs 0,5830) dengan ARI sedikit lebih rendah.
- Interpretasi: korupsi berlebihan memaksa encoder hanya mempertahankan invarian kasar yang konsisten antar-seed (usia, geografi) dan membuang detail risiko halus yang berguna untuk probe. $p=0,4$ adalah kompromi terbaik dan dipilih *a priori*.

### 5.2 Ablasi temperatur $\tau$ (pada $p=0,4$)

![Ablasi tau](figures/03_ablation_tau.png)

| $\tau$ | Silhouette ↑ | DBI ↓ | ARI ↑ | ROC-AUC ↑ | F1 ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0,1 | 0,1001 | 2,4286 | 0,2202 | 0,8601 | **0,5860** |
| **0,2 (utama)** | 0,0925 | **2,2708** | 0,2655 | **0,8624** | 0,5830 |
| 0,5 | **0,1134** | 2,3597 | **0,5584** | 0,8602 | 0,5743 |

- $\tau=0,1$ memberi F1 tertinggi (0,5860), tetapi ARI terendah (0,2202) dan DBI terburuk (2,4286): kontras terlalu tajam menghasilkan embedding yang kurang stabil untuk clustering.
- $\tau=0,5$ melonjakkan ARI ke 0,5584 dan Silhouette ke 0,1134, tetapi F1 turun ke 0,5743—di bawah B1—sehingga hanya lulus melalui ROC-AUC.
- $\tau=0,2$ memberi ROC-AUC tertinggi dan DBI terbaik dengan F1 tetap di atas B1. Pola ini konsisten dengan ablasi $p$: **melunakkan kontras atau memperberat korupsi meningkatkan konsistensi klaster tetapi mengorbankan sinyal risiko halus.**

---

## 6. Kriteria keberhasilan (*Acceptance*) dan *Failure Modes*

### 6.1 Definisi operasional

Sesuai PRD, sebuah konfigurasi lulus bila mengungguli **B1 dan B2** pada metrik *downstream* (ROC-AUC/F1) **atau** stabilitas (ARI), memakai rata-rata 5 seed. Kami melaporkan dua tingkat:

1. **Lulus (longgar):** ROC-AUC **atau** F1 berada di atas B1 dan B2; atau ARI di atas B1 dan B2.
2. **Lulus ketat:** ROC-AUC **dan** F1 keduanya di atas B1 dan B2; atau ARI di atas B1 dan B2.

Karena ARI B1 = 1,000, jalur stabilitas secara matematis tidak mungkin; acceptance hanya dapat dicapai melalui *downstream*. Perbandingan memakai rata-rata 5 seed; kami juga melaporkan jumlah seed yang secara individual mengalahkan B1/B2.

### 6.2 Hasil

| Config | ROC-AUC | Δ vs B1 | F1 | Δ vs B1 | ARI | Seed AUC > B1 | Seed F1 > B1 | Lulus longgar | Lulus ketat |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `M1_p04_t02` **(utama)** | **0,8624** | **+0,0083** | **0,5830** | **+0,0047** | 0,2655 | 5/5 | 4/5 | ✅ | ✅ |
| `M1_p02_t02` | 0,8611 | +0,0070 | 0,5831 | +0,0048 | 0,2499 | 5/5 | 3/5 | ✅ | ✅ |
| `M1_p04_t01` | 0,8601 | +0,0060 | **0,5860** | **+0,0077** | 0,2202 | 5/5 | 4/5 | ✅ | ✅ |
| `M1_p04_t05` | 0,8602 | +0,0060 | 0,5743 | −0,0041 | 0,5584 | 5/5 | 2/5 | ✅ (AUC) | ❌ |
| `M1_p06_t02` | 0,8538 | −0,0003 | 0,5670 | −0,0114 | 0,5513 | 2/5 | 0/5 | ❌ | ❌ |

- **4/5 konfigurasi lulus longgar; 3/5 lulus ketat.** Konfigurasi utama lulus ketat dan merupakan yang terbaik pada ROC-AUC; `M1_p02_t02` setara pada F1; `M1_p04_t01` memiliki F1 tertinggi.
- **Tidak ada konfigurasi yang lulus pada stabilitas.** ARI tertinggi (0,5584) masih di bawah B2 (0,8761) dan B1 (1,0000).
- **`M1_p06_t02` gagal** karena ROC-AUC dan F1 keduanya di bawah B1 (bahkan AUC hanya 2/5 seed > B1).

### 6.3 Failure Modes

1. **Ketidakcocokan representasi kontrastif dengan asumsi K-Means.** Encoder menghasilkan manifold halus 64D dengan struktur risiko terdistribusi (effective rank 34,5), bukan klaster bulat yang terpisah. Silhouette rendah (± 0,09) berarti banyak partisi K-Means memiliki objektif yang mirip; inisialisasi dan augmentasi yang berbeda antar-seed cukup untuk memindahkan batas klaster, sehingga ARI rendah. Informasi risiko tetap linier-decoded dengan sangat baik—ini menunjukkan masalahnya ada pada **operator clustering**, bukan pada representasi.
2. **Trade-off stabilitas–downstream.** Menaikkan $p$ (0,4 → 0,6) atau $\tau$ (0,2 → 0,5) menaikkan ARI dari ± 0,25 ke ± 0,55, tetapi menurunkan F1 di bawah atau mendekati B1. Korupsi/temperatur ekstrem mendorong encoder mempelajari invarian kasar yang lebih konsisten tetapi kurang tajam untuk risiko churn.
3. **Spesifikasi augmentasi pada data tabular campuran.** SCARF mengganti fitur asli per grup; untuk data keuangan, kombinasi beberapa fitur diskret yang diganti sekaligus (mis. `NumOfProducts` dan `IsActiveMember` bersamaan) dapat menghasilkan konteks yang tidak lazim. Donor dari batch (bukan seluruh Train) adalah aproksimasi distribusi marginal yang dipilih untuk efisiensi; variansnya lebih tinggi pada batch kecil (256).
4. **Profil seed referensi tidak otomatis stabil antar-seed.** Profil M1 utama pada seed 42 terlihat sangat baik (gradien usia dan churn 6,5%–45,5%), tetapi karena ARI rendah, komposisi klaster yang sama belum tentu muncul pada seed lain. Segmentasi individual berbasis M1+ K-Means belum dapat diandalkan tanpa stabilisasi (ensemble/consensus clustering) atau metode non-Euclidean seperti HDBSCAN.
5. **Keterbatasan evaluasi.** Hanya 5 seed; satu dataset (7.000 Train); 60 epoch tetap tanpa pemilihan epoch pada Validation; metrik probe memakai threshold 0,5 dan regularisasi $C=1$; F1 seed 45 sedikit di bawah B1. Semua keputusan hyperparameter diambil dari Train/Validation, Test tetap terkunci.

---

## 7. Profil segmen M1 utama (seed 42, Validation)

![Profil churn semua metode](figures/06_cluster_profiles.png)

| Risiko | Klaster | n Val | Churn Train | Churn Val | Median Age (IQR) | Median Balance (IQR) | Median CreditScore | Mean Produk | Germany | Tidak aktif | Saldo nol | Produk ≥3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 382 | 8,81% | **6,54%** | 28 (25–30) | 90.029 (0–126.160) | 636,5 | 1,49 | 21,5% | 46,6% | 40,1% | 0,79% |
| 2 | 0 | 299 | 14,44% | 17,39% | 36 (34–40) | 74.990 (0–121.784) | 740,0 | 1,60 | 21,4% | 49,2% | 46,8% | 1,34% |
| 3 | 2 | 298 | 18,47% | 19,46% | 38 (35–42) | 106.486 (0–130.633) | 657,0 | 1,50 | 30,2% | 61,4% | 28,9% | 3,36% |
| 4 | 1 | 301 | 30,10% | 23,59% | 41 (37–45) | 107.106 (0–130.796) | 578,0 | 1,50 | 34,2% | 61,5% | 28,2% | 3,32% |
| 5 | 4 | 220 | 38,70% | **45,45%** | 53 (48–61) | 90.407 (0–126.722) | 663,5 | 1,52 | 20,9% | 27,3% | 38,6% | 6,36% |

**Interpretasi domain perbankan.**

- M1 utama membentuk lima segmen dengan **gradien siklus hidup usia** yang sangat jelas: nasabah muda (median 28) berisiko paling rendah (6,5%), meningkat bertahap hingga nasabah senior (median 53; IQR 48–61) dengan churn **45,5%**. Ini berbeda dari B1/B2 yang memecah klaster menurut keaktifan × saldo nol × jumlah produk.
- Segmen risiko menengah (3–4) dicirikan oleh proporsi **Jerman** yang tinggi (30–34%) dan mayoritas **tidak aktif** (61–62%) dengan saldo positif (hanya ~28% bersaldo nol). Ini sejalan dengan temuan EDA Fase 1 bahwa `Geography=Germany`, `IsActiveMember=0`, dan usia senior adalah sinyal churn utama.
- Segmen risiko tertinggi (5) justru memiliki proporsi **tidak aktif paling rendah** (27,3%) dan proporsi `NumOfProducts ≥ 3` tertinggi (6,4%). Artinya pada nasabah senior, risiko churn tidak hanya soal ketidakaktifan—mereka adalah prioritas retensi utama meskipun banyak yang masih aktif bertransaksi.
- Churn Train dan Validation searah untuk kelima peringkat (8,8→6,5; 14,4→17,4; 18,5→19,5; 30,1→23,6; 38,7→45,5), menandakan profil tidak *overfit*; fluktuasi Validation wajar karena ukuran klaster Val 220–382 nasabah. **Catatan penting:** profil ini hanya valid untuk seed 42; lihat Failure Modes tentang ketidakstabilan antar-seed.

---

## 8. Sensitivitas jumlah klaster $k$

![Sensitivitas k M1 utama vs B1](figures/07_k_sensitivity_main.png)

| $k$ | Silhouette (Train, seed 42) | DBI (Train, seed 42) | ARI mean | ARI std | ARI min | ARI max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | **0,1601** | **2,1057** | 0,2445 | 0,3219 | −0,0001 | 0,7401 |
| 3 | 0,1249 | 2,4190 | 0,1898 | 0,2100 | 0,0125 | 0,7300 |
| 4 | 0,1071 | 2,3227 | 0,1973 | 0,0967 | 0,0874 | 0,4139 |
| 5 | 0,1015 | 2,2664 | **0,2655** | 0,0971 | 0,1108 | 0,3980 |
| 6 | 0,0898 | 2,3913 | 0,2300 | 0,0717 | 0,1018 | 0,3620 |
| 7 | 0,0903 | 2,4035 | 0,2336 | 0,0922 | 0,1169 | 0,3977 |
| 8 | 0,0881 | 2,3407 | 0,2255 | 0,0594 | 0,1411 | 0,3522 |

- ARI rata-rata **tidak pernah melewati 0,27** untuk semua $k=2\ldots8$; nilai tertinggi 0,2655 pada $k=5$, terendah 0,1898 pada $k=3$. Pada $k=2$ bahkan ada pasangan seed dengan ARI ≈ −0,0001. Jadi ketidakstabilan M1 bukan artefak $k=5$.
- Silhouette menurun seiring $k$ (0,160 pada $k=2$ → 0,088 pada $k=8$), sedangkan B1 pada $k=5$ memiliki Silhouette 0,1195 dan ARI 1,000. Tidak ada nilai $k$ yang membuat M1 stabil; $k=5$ tetap dipertahankan sebagai protokol utama yang adil untuk semua metode.

---

## 9. Keputusan untuk Fase 4

1. **Konfigurasi utama Fase 4:** `M1_p04_t02` $(p=0,4;\ \tau=0,2)$ sebagai representasi M1 primer karena ditetapkan *a priori* dan lulus ketat; konfigurasi ablasi dilaporkan sebagai analisis sensitivitas, bukan dipilih berdasarkan Test.
2. **Evaluasi Test sekali:** hitung Silhouette/DBI/ARI (Train), linear probe ROC-AUC/F1 (Test), dan profil segmen (Test) untuk B1/B2/B3 dan M1 utama dengan skrip yang sama; laporkan sekali tanpa tuning ulang.
3. **UMAP 2D** untuk inspeksi kualitatif B1, B2, B3, dan M1 utama (Train/Validation), dengan pewarnaan churn untuk menilai keterpisahan risiko.
4. **Profil segmen lengkap** median/IQR untuk semua metode dan pembahasan bahasa bisnis, termasuk perbandingan dengan profil Fase 3.
5. **Eksperimen lanjutan opsional (bukan syarat acceptance):** HDBSCAN pada embedding M1, consensus/ensemble K-Means across seed untuk memperbaiki stabilitas, atau analisis mengapa K-Means tidak cocok dengan ruang kontrastif. Jika tidak dilakukan, laporkan sebagai keterbatasan dan *future work*.
6. **Fase 5:** susun paper dengan narasi utama—*contrastive tabular representation unggul untuk linear risk probing di atas baseline raw/PCA/autoencoder, tetapi K-Means pada ruang latent kontrastif belum stabil; geometric cluster quality bukan jaminan utilitas risiko*.

---

## 10. Reproduksi dan artefak

```bash
pip install -r requirements-phase2.txt --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/run_phase3.py              # eksperimen penuh + notebook (± 14 menit CPU)
python scripts/run_phase3.py --skip-experiment   # rebuild + eksekusi notebook dari artefak
python scripts/validate_phase3.py         # validasi lengkap
```

- **Konfigurasi:** `configs/phase3.yaml`
- **Kode:** `src/contrastive.py` (SCARF, encoder, NT-Xent, pelatihan), `src/contrastive_experiment.py` (orkestrasi, evaluasi, gambar), `scripts/run_phase3.py`, `scripts/build_phase3_notebook.py`, `scripts/validate_phase3.py`
- **Notebook tereksekusi:** `notebooks/03_contrastive_phase3.ipynb`
- **Tabel:** `reports/phase3/tables/` — `contrastive_per_seed.csv`, `contrastive_summary.csv`, `ablation_p.csv`, `ablation_tau.csv`, `acceptance_summary.csv`, `baseline_vs_m1.csv`, `ari_pairwise_*.csv`, `ari_pairs_*.csv`, `cluster_profiles.csv`, `k_sensitivity_main.csv`, `training_summary.csv`, `training_history.csv`
- **Gambar:** `reports/phase3/figures/` — 9 PNG (01–09)
- **Artefak:** `data/phase3/` — `embeddings/` (25 × Train/Val, 64D, float32), `clusters/` (25 × Train/Val), `models/` (25 state dict, 53.152 parameter), `experiment_metadata.json`
- **Keterkaitan Fase 2:** `reports/phase2/` dan `data/phase2/` dipakai untuk perbandingan B1/B2/B3 dan visualisasi ROC; tidak diubah.
