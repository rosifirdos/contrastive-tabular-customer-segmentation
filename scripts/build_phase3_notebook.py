"""Bangun notebook analisis Fase 3 (M1 contrastive encoder + ablasi) secara terprogram.

Notebook yang dihasilkan: notebooks/03_contrastive_phase3.ipynb
Runner `scripts/run_phase3.py` menjalankan eksperimen lebih dulu, lalu
membangun dan mengeksekusi notebook ini.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "03_contrastive_phase3.ipynb"


def build_notebook() -> nbf.NotebookNode:
    cells: list[nbf.NotebookNode] = []
    md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))  # noqa: E731
    code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))  # noqa: E731

    # ------------------------------------------------------------------ Judul
    md(
        r"""
# Fase 3 — M1: Contrastive Tabular Encoder (SCARF + NT-Xent) & Ablasi

Notebook ini merangkum eksekusi **Fase 3** PRD untuk metode utama **M1**:

- **Augmentasi SCARF-style:** dua view positif per sampel dengan mengganti sebagian *fitur asli* (grup) memakai nilai donor dari batch Training; fitur kategorikal diganti pada level blok one-hot agar tetap valid. Laju korupsi $p \in \{0.2, 0.4, 0.6\}$.
- **Encoder:** MLP `18 → 256 → 128 → 64` (LayerNorm, SiLU, Dropout 0.1) → representasi $h$ 64D untuk clustering & linear probe.
- **Projection head:** MLP `64 → 64 → 32` (ReLU) yang hanya dipakai saat menghitung loss **NT-Xent** dengan temperatur $\tau \in \{0.1, 0.2, 0.5\}$.
- **Clustering & evaluasi:** protokol identik Fase 2 — K-Means `k = 5`, 5 seed `[42–46]`, Silhouette/DBI dan ARI pairwise pada **Train**, linear probe ROC-AUC/F1 dan profil risiko pada **Validation**.
- **Ablasi satu faktor:** konfigurasi utama ditetapkan *a priori* $(p=0.4,\ \tau=0.2)$; ablasi $p$ pada $\tau=0.2$ dan ablasi $\tau$ pada $p=0.4$.

> **Held-out Test:** seluruh pelatihan self-supervised hanya memakai `X_train` tanpa label. Data **Test tidak dimuat dan tidak disentuh** di Fase 3; Test dievaluasi sekali di Fase 4.
"""
    )

    # ------------------------------------------------------------------ Setup
    md("## 0. Setup & protokol\n\nSemua nilai dibaca dari `configs/phase3.yaml` dan artefak Fase 1–3 yang sudah dihasilkan.")
    code(
        r"""
from pathlib import Path
import json
import sys
import warnings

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
from src.contrastive import (
    ContrastiveEncoder,
    build_feature_groups,
    encode_representation,
    nt_xent_loss,
    parameter_breakdown,
    scarf_augment,
    validate_onehot_groups,
)
from src.evaluation import clustering_metrics, effective_rank, fit_kmeans

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 50)

cfg = load_config(ROOT / "configs" / "phase3.yaml")
SEED_REF = int(cfg["seed"])
SEEDS = [int(s) for s in cfg["seeds"]]
K_MAIN = int(cfg["protocol"]["k_primary"])
PROCESSED = ROOT / cfg["paths"]["processed_dir"]
REPORTS = ROOT / cfg["paths"]["reports_dir"]
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"
ARTIFACTS = ROOT / cfg["paths"]["artifacts_dir"]
PHASE2_TABLES = ROOT / cfg["paths"]["phase2_reports_dir"] / "tables"

proc = load_processed_splits(PROCESSED)
X_train = proc["X_train"].astype(np.float64)
X_val = proc["X_val"].astype(np.float64)
y_train = proc["y_train"].astype(int)
y_val = proc["y_val"].astype(int)
feature_names = list(proc["feature_names"])
# Sengaja tidak memuat X_test/y_test di Fase 3.

with (PROCESSED / "preprocessing_metadata.json").open(encoding="utf-8") as fh:
    prep_meta = json.load(fh)
with (ARTIFACTS / "experiment_metadata.json").open(encoding="utf-8") as fh:
    exp_meta = json.load(fh)

MAIN_ID = exp_meta["main_config_id"]
GROUPS = build_feature_groups(
    feature_names,
    prep_meta["features"]["numerical_features"],
    prep_meta["features"]["categorical_features"],
)
configs_table = pd.DataFrame(exp_meta["configs"])[["id", "role", "p", "tau", "label"]]

print(f"Train: {X_train.shape} | churn {y_train.mean()*100:.2f}%")
print(f"Val  : {X_val.shape} | churn {y_val.mean()*100:.2f}%")
print(f"k utama = {K_MAIN} | seeds = {SEEDS} | konfigurasi utama = {MAIN_ID}")
print(f"Test set dipakai di Fase 3? {exp_meta['test_set_used']} (evaluate_on={exp_meta['evaluate_on']})")
print(f"Grup fitur asli: {len(GROUPS)} grup -> {[g['name'] for g in GROUPS]}")
display(configs_table)
"""
    )
    code(
        r"""
protocol = pd.DataFrame([
    ("Split", "Train 7.000 / Val 1.500 / Test 1.500 (Fase 1; Test tidak dipakai di Fase 3)"),
    ("Pelatihan encoder", f"Self-supervised pada X_train saja, {exp_meta['encoder']['epochs']} epoch, batch {exp_meta['encoder']['batch_size']}, AdamW lr={exp_meta['encoder']['learning_rate']}, wd={exp_meta['encoder']['weight_decay']}, cosine annealing"),
    ("Arsitektur", f"Encoder {exp_meta['encoder']['hidden_dims']} (LayerNorm, SiLU, dropout {exp_meta['encoder']['dropout']}); projection head -> {exp_meta['encoder']['projection_dim']}D; total {exp_meta['encoder']['n_params']:,} parameter"),
    ("Variasi seed", "Setiap seed melatih ulang encoder dari awal (inisialisasi, urutan batch, augmentasi) lalu K-Means di-fit ulang"),
    ("Jumlah klaster utama", f"k = {K_MAIN}, sama dengan Fase 2"),
    ("K-Means", f"k-means++, n_init={cfg['protocol']['n_init']}, max_iter={cfg['protocol']['max_iter']}, Lloyd"),
    ("Metrik geometri", "Silhouette (naik) & Davies-Bouldin (turun) pada Train, mean ± std antar 5 seed"),
    ("Stabilitas", "ARI pairwise antar 10 pasangan seed pada label Train"),
    ("Linear probe", f"LogisticRegression(C={cfg['linear_probe']['C']}, class_weight='{cfg['linear_probe']['class_weight']}', threshold={cfg['linear_probe']['threshold']}); fit Train, evaluasi Val"),
    ("Ablasi", "p in {0.2, 0.4, 0.6} pada tau=0.2; tau in {0.1, 0.2, 0.5} pada p=0.4; masing-masing 5 seed"),
], columns=["Komponen", "Protokol"])
display(protocol)
"""
    )

    # ------------------------------------------------------------------ Verifikasi komponen
    md(
        r"""
## 1. Verifikasi implementasi SCARF, NT-Xent, dan arsitektur

Sebelum membaca hasil, kita verifikasi properti dasar implementasi: (a) $p=0$ tidak mengubah input, (b) $p=1$ mengganti semua grup dengan donor tetapi blok one-hot tetap valid, (c) laju korupsi empiris mendekati $p$, dan (d) NT-Xent memberi loss rendah untuk pasangan identik dan tinggi untuk pasangan acak.
"""
    )
    code(
        r"""
group_idx = [list(g["indices"]) for g in GROUPS]
assert sorted(i for g in GROUPS for i in g["indices"]) == list(range(len(feature_names)))
assert validate_onehot_groups(X_train, GROUPS), "one-hot X_train tidak valid"

gen = torch.Generator().manual_seed(0)
Xb = torch.from_numpy(X_train[:1024].astype(np.float32))

view_p0 = scarf_augment(Xb, 0.0, group_idx, gen)
assert torch.allclose(view_p0, Xb), "p=0 harus identik"
view_p1, mask_p1 = scarf_augment(Xb, 1.0, group_idx, gen, return_mask=True)
assert bool(mask_p1.all()), "p=1 harus mengganti semua grup"
assert validate_onehot_groups(view_p1, GROUPS), "one-hot hasil p=1 tidak valid"
view_p04, mask_p04 = scarf_augment(Xb, 0.4, group_idx, gen, return_mask=True)
assert validate_onehot_groups(view_p04, GROUPS), "one-hot hasil p=0.4 tidak valid"
emp_rate = float(mask_p04.float().mean())
print(f"p=0 identik: OK | p=1 semua grup diganti: OK | p=0.4 laju korupsi empiris: {emp_rate:.3f} (target 0.400)")
print(f"One-hot valid setelah augmentasi: {validate_onehot_groups(view_p04, GROUPS)}")

z = torch.randn(16, 32, generator=gen)
loss_same = float(nt_xent_loss(z, z, 0.2))
loss_rand = float(nt_xent_loss(z, torch.randn(16, 32, generator=gen), 0.2))
assert loss_same < loss_rand
print(f"NT-Xent: pasangan identik={loss_same:.4f}, pasangan acak={loss_rand:.4f} (harapan acak ~ log(31)={np.log(31):.3f})")

enc = exp_meta["encoder"]
model = ContrastiveEncoder(
    input_dim=len(feature_names),
    hidden_dims=enc["hidden_dims"],
    projection_hidden_dims=enc["projection_hidden_dims"],
    projection_dim=enc["projection_dim"],
    norm=enc["norm"],
    activation=enc["activation"],
    dropout=enc["dropout"],
)
print(f"Parameter encoder: {parameter_breakdown(model)}")
"""
    )

    # ------------------------------------------------------------------ Training
    md(
        r"""
## 2. Dinamika pelatihan (25 run = 5 konfigurasi × 5 seed)

Semua run konvergen tanpa loss non-finite. Tabel berikut merangkum loss awal/akhir dan durasi; kurva rata-rata ± std antar-seed ditampilkan pada gambar.
"""
    )
    code(
        r"""
training_summary = pd.read_csv(TABLES / "training_summary.csv")
training_history = pd.read_csv(TABLES / "training_history.csv")
assert len(training_summary) == 25 and len(training_history) == 25 * int(enc["epochs"])
assert np.isfinite(training_summary["final_loss"]).all()
assert (training_summary["final_loss"] < training_summary["initial_loss"]).all()

agg = (
    training_summary.groupby(["config_id", "p", "tau", "role"], as_index=False)
    .agg(
        initial_loss=("initial_loss", "mean"),
        final_loss=("final_loss", "mean"),
        reduction_pct=("loss_reduction_pct", "mean"),
        duration_s=("duration_seconds", "mean"),
    )
)
print("Ringkasan pelatihan per konfigurasi (rata-rata 5 seed):")
display(agg.round(4))
print("Contoh 5 baris riwayat loss (main config, seed 42):")
display(training_history[(training_history["config_id"] == MAIN_ID) & (training_history["seed"] == SEED_REF)].head().round(4))
display(Image(filename=str(FIGURES / "01_training_loss_curves.png"), width=1150))
"""
    )
    md(
        r"""
**Temuan pelatihan.**

- Seluruh 25 run konvergen tanpa loss non-finite. Untuk konfigurasi utama $(p=0.4,\ \tau=0.2)$, loss Train turun dari 5,926 ke 5,429 (**−8,38%**) dengan rata-rata durasi **30,7 detik/run**; total eksperimen Fase 3 ± 13,8 menit di CPU.
- Besar penurunan loss sangat bergantung $(p,\tau)$: $p=0.2$ paling mudah (loss 5,043 → 4,096; −18,77%), sedangkan $p=0.6$ paling sulit (6,195 → 6,098; −1,56%) karena 6 dari 10 fitur asli diganti donor sehingga kedua view nyaris tidak berbagi informasi. Nilai loss akhir **tidak sebanding antar konfigurasi** karena skala logits berbeda; ia hanya indikator optimisasi, bukan kualitas representasi.
- Tidak ada tanda *representation collapse*: std minimum dimensi > 0 dan effective rank ± 33–35 dari 64 pada semua konfigurasi (Bagian 5).
"""
    )

    # ------------------------------------------------------------------ Ablasi p
    md(
        r"""
## 3. Ablasi laju korupsi $p$ (pada $\tau = 0.2$)

$p$ mengatur seberapa banyak fitur asli yang diganti donor pada setiap view. $p$ kecil membuat kedua view hampir identik (tugas kontrastif mudah); $p$ besar berisiko merusak makna fitur keuangan. Semua metrik adalah rata-rata 5 seed; garis putus-putus menandai konfigurasi utama $p=0.4$.
"""
    )
    code(
        r"""
ablation_p = pd.read_csv(TABLES / "ablation_p.csv")
display(
    ablation_p[[
        "config_id", "p", "tau", "silhouette_mean", "silhouette_std",
        "davies_bouldin_mean", "ari_mean", "ari_std",
        "probe_roc_auc_mean", "probe_roc_auc_std", "probe_f1_mean", "probe_f1_std",
    ]].round(4)
)
display(Image(filename=str(FIGURES / "02_ablation_p.png"), width=1250))
"""
    )
    md(
        r"""
**Temuan ablasi $p$ (pada $\tau=0.2$).**

| $p$ | Silhouette ↑ | DBI ↓ | ARI ↑ | ROC-AUC ↑ | F1 ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0,2 | 0,0880 | 2,3444 | 0,2499 | 0,8611 | 0,5831 |
| **0,4 (utama)** | **0,0925** | **2,2708** | 0,2655 | **0,8624** | 0,5830 |
| 0,6 | 0,1196 | 2,3189 | **0,5513** | 0,8538 | 0,5670 |

- Menaikkan $p$ dari 0,2 ke 0,6 **memperbaiki geometri dan stabilitas** (Silhouette 0,088 → 0,120; ARI 0,250 → 0,551) tetapi **menurunkan utilitas downstream** (ROC-AUC 0,861 → 0,854; F1 0,583 → 0,567). Pada $p=0,6$, kedua metrik downstream berada di bawah B1 (0,8541 / 0,5783) sehingga gagal acceptance.
- $p=0,4$ memberi ROC-AUC tertinggi pada grid $p$ dan DBI terbaik; $p=0,2$ hampir setara pada downstream tetapi stabilitasnya sedikit lebih rendah. Interpretasi: korupsi berlebihan memaksa encoder bertahan pada invarian kasar yang konsisten antar-seed (usia, geografi) dengan mengorbankan detail risiko yang berguna untuk probe. $p=0,4$ adalah kompromi terbaik dan tetap sesuai pilihan *a priori*.
"""
    )

    # ------------------------------------------------------------------ Ablasi tau
    md(
        r"""
## 4. Ablasi temperatur $\tau$ (pada $p = 0.4$)

$\tau$ mengatur ketajaman distribusi softmax NT-Xent: $\tau$ kecil memberi penalti keras pada negatif yang mirip, $\tau$ besar melunakkan kontras. Garis putus-putus menandai konfigurasi utama $\tau=0.2$.
"""
    )
    code(
        r"""
ablation_tau = pd.read_csv(TABLES / "ablation_tau.csv")
display(
    ablation_tau[[
        "config_id", "p", "tau", "silhouette_mean", "silhouette_std",
        "davies_bouldin_mean", "ari_mean", "ari_std",
        "probe_roc_auc_mean", "probe_roc_auc_std", "probe_f1_mean", "probe_f1_std",
    ]].round(4)
)
display(Image(filename=str(FIGURES / "03_ablation_tau.png"), width=1250))
"""
    )
    md(
        r"""
**Temuan ablasi $\tau$ (pada $p=0.4$).**

| $\tau$ | Silhouette ↑ | DBI ↓ | ARI ↑ | ROC-AUC ↑ | F1 ↑ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0,1 | 0,1001 | 2,4286 | 0,2202 | 0,8601 | **0,5860** |
| **0,2 (utama)** | 0,0925 | **2,2708** | 0,2655 | **0,8624** | 0,5830 |
| 0,5 | **0,1134** | 2,3597 | **0,5584** | 0,8602 | 0,5743 |

- Pola mirip ablasi $p$: temperatur kecil ($\tau=0,1$) memberi F1 tertinggi (0,5860) tetapi ARI terendah (0,2202) dan DBI terburuk (2,4286); temperatur besar ($\tau=0,5$) melonjakkan ARI ke 0,5584 tetapi F1 turun ke 0,5743—di bawah B1 (0,5783)—sehingga hanya lulus melalui ROC-AUC.
- $\tau=0,2$ memberi ROC-AUC tertinggi (0,8624) dan DBI terbaik, dengan F1 yang tetap di atas B1. Secara keseluruhan, **melunakkan kontras ($\tau$ naik) atau memperberat korupsi ($p$ naik) meningkatkan konsistensi klaster tetapi mengorbankan sinyal risiko halus**; setting tengah $(0,4;\ 0,2)$ adalah trade-off terbaik.
"""
    )

    # ------------------------------------------------------------------ Perbandingan utama
    md(
        r"""
## 5. M1 utama vs baseline B1/B2/B3 ($k=5$)

Tabel komparasi membaca hasil Fase 2 (`baseline_summary.csv`) dan Fase 3. Perhatikan bahwa B1/B2 adalah representasi deterministik (variasi seed hanya dari K-Means), sedangkan B3 dan M1 melatih ulang jaringan saraf per seed.
"""
    )
    code(
        r"""
comparison = pd.read_csv(TABLES / "baseline_vs_m1.csv")
cmp_cols = [
    "family", "method_id", "label", "representation_dim", "k",
    "silhouette_mean", "silhouette_std", "davies_bouldin_mean", "davies_bouldin_std",
    "ari_mean", "ari_std", "probe_roc_auc_mean", "probe_roc_auc_std",
    "probe_f1_mean", "probe_f1_std", "val_churn_rate_gap_pct",
]
display(comparison[cmp_cols].round(4))
display(Image(filename=str(FIGURES / "04_baseline_vs_m1.png"), width=1250))
"""
    )
    md(
        r"""
### M1 utama vs baseline: unggul *downstream*, lemah stabilitas

| Metrik (5 seed) | B1 Raw | B2 PCA(10) | B3 AE(8) | **M1 utama (p=0,4; τ=0,2)** |
| :--- | ---: | ---: | ---: | ---: |
| Silhouette (Train) ↑ | 0,1195 | 0,1240 | **0,3587 ± 0,0644** | 0,0925 ± 0,0053 |
| Davies-Bouldin (Train) ↓ | 2,3847 | 2,3239 | **1,1538 ± 0,1986** | 2,2708 ± 0,0667 |
| ARI antar-seed ↑ | **1,0000** | 0,8761 ± 0,1590 | 0,3623 ± 0,3197 | 0,2655 ± 0,0971 |
| ROC-AUC (Val) ↑ | 0,8541 | 0,8226 | 0,8243 ± 0,0062 | **0,8624 ± 0,0059** |
| F1 (Val) ↑ | 0,5783 | 0,5347 | 0,5458 ± 0,0143 | **0,5830 ± 0,0047** |
| Selisih churn antar klaster (Val, pp) | 37,73 | 37,53 | 22,78 | **38,91** |

- **Downstream:** M1 utama mengalahkan B1 dan B2 pada **kedua** metrik—ROC-AUC +0,0083 di atas B1 dan +0,0398 di atas B2; F1 +0,0047 di atas B1 dan +0,0483 di atas B2. ROC-AUC M1 > B1 pada **5/5 seed**, F1 > B1 pada **4/5 seed** (seed 45: 0,5751 vs 0,5783). Ini adalah bukti nilai tambah representasi kontrastif di atas fitur ter-scale, bukan hanya di atas autoencoder.
- **Stabilitas adalah kelemahan utama:** ARI 0,2655 ± 0,0971 (rentang pasangan seed 0,111–0,398) jauh di bawah B1 (1,000) dan B2 (0,876), bahkan di bawah B3 (0,362). K-Means pada ruang 64D yang halus dan nyaris isotropik menghasilkan partisi yang bergeser antar pelatihan.
- **Geometri:** DBI M1 lebih baik dari B1/B2 tetapi Silhouette lebih rendah; keduanya kalah jauh dari B3. Ini konsisten dengan temuan Fase 2 bahwa skor geometri internal tidak otomatis mencerminkan utilitas risiko.
- **Bukan karena collapse:** effective rank 34,46 dari 64 (± 0,37) dan std minimum dimensi 0,009–0,057 pada semua seed—jauh dari embedding yang menumpuk. Masalahnya adalah **struktur klaster yang lemah/tidak identik antar-seed**, bukan kehilangan informasi (probe tetap kuat).
- **Profil risiko tetap terpisah:** selisih churn Validation antar klaster M1 utama 38,9 pp (6,5%–45,5%), sedikit lebih lebar dari B1 (37,7 pp), sehingga secara operasional segmen M1 tetap informatif pada seed referensi (Bagian 7).
"""
    )
    code(
        r"""
display(Image(filename=str(FIGURES / "08_probe_roc_curves.png"), width=700))
display(Image(filename=str(FIGURES / "09_ari_pairwise_heatmaps.png"), width=1250))
"""
    )
    md(
        r"""
### Kesehatan embedding: cek *representation collapse*

Embedding yang kolaps (semua sampel menumpuk di satu titik) akan membuat K-Means tidak bermakna. Kita periksa std minimum antar dimensi dan effective rank pada Train untuk semua seed, sekaligus memuat ulang model utama (seed 42) dan memverifikasi bahwa forward pass mereproduksi embedding tersimpan.
"""
    )
    code(
        r"""
per_seed = pd.read_csv(TABLES / "contrastive_per_seed.csv")
health = (
    per_seed.groupby(["config_id", "p", "tau"], as_index=False)
    .agg(
        min_dim_std_mean=("min_dim_std", "mean"),
        min_dim_std_min=("min_dim_std", "min"),
        mean_dim_std_mean=("mean_dim_std", "mean"),
        effective_rank_mean=("effective_rank", "mean"),
        effective_rank_std=("effective_rank", "std"),
    )
)
print(f"Std minimum dimensi terkecil di semua konfigurasi/seed: {per_seed['min_dim_std'].min():.4f}")
print(f"Effective rank 64D: rentang {per_seed['effective_rank'].min():.2f} - {per_seed['effective_rank'].max():.2f}")
display(health.round(4))
display(Image(filename=str(FIGURES / "05_embedding_health.png"), width=1150))

# Muat ulang model utama seed referensi dan reproduksi embedding
model_ref = ContrastiveEncoder(
    input_dim=len(feature_names),
    hidden_dims=enc["hidden_dims"],
    projection_hidden_dims=enc["projection_hidden_dims"],
    projection_dim=enc["projection_dim"],
    norm=enc["norm"],
    activation=enc["activation"],
    dropout=enc["dropout"],
)
state = torch.load(ARTIFACTS / "models" / f"M1_{MAIN_ID}_seed{SEED_REF}.pt", map_location="cpu", weights_only=True)
model_ref.load_state_dict(state)
model_ref.eval()
Ztr_saved = np.load(ARTIFACTS / "embeddings" / f"M1_{MAIN_ID}_seed{SEED_REF}_train.npy")
Zva_saved = np.load(ARTIFACTS / "embeddings" / f"M1_{MAIN_ID}_seed{SEED_REF}_val.npy")
Ztr_live = encode_representation(model_ref, X_train.astype(np.float32))
Zva_live = encode_representation(model_ref, X_val.astype(np.float32))
assert Ztr_live.shape == (len(X_train), enc["hidden_dims"][-1])
assert np.allclose(Ztr_live, Ztr_saved, atol=1e-5)
assert np.allclose(Zva_live, Zva_saved, atol=1e-5)
print(f"Model {MAIN_ID} seed {SEED_REF} memuat ulang & mereproduksi embedding Train/Val: OK")
print(f"Bentuk embedding: Train {Ztr_saved.shape}, Val {Zva_saved.shape}; dtype {Ztr_saved.dtype}")

# Reproduksi metrik main seed referensi dari embedding tersimpan
km_params = {
    "n_init": int(cfg["protocol"]["n_init"]),
    "max_iter": int(cfg["protocol"]["max_iter"]),
    "tol": float(cfg["protocol"]["tol"]),
}
km_live = fit_kmeans(Ztr_live.astype(np.float64), k=K_MAIN, seed=SEED_REF, **km_params)
met_live = clustering_metrics(Ztr_live.astype(np.float64), km_live.labels_, inertia=km_live.inertia_)
row_ref = per_seed[(per_seed["config_id"] == MAIN_ID) & (per_seed["seed"] == SEED_REF)].iloc[0]
assert abs(met_live["silhouette"] - row_ref["silhouette_train"]) < 1e-8
assert abs(met_live["davies_bouldin"] - row_ref["davies_bouldin_train"]) < 1e-8
print(f"Metrik seed {SEED_REF}: Silhouette={met_live['silhouette']:.4f}, DBI={met_live['davies_bouldin']:.4f} (cocok dengan tabel)")
"""
    )

    # ------------------------------------------------------------------ Acceptance
    md(
        r"""
## 6. Kriteria keberhasilan (acceptance) & failure modes

Kriteria PRD: minimal satu konfigurasi M1 mengungguli **B1 dan B2** pada metrik *downstream* (ROC-AUC/F1) **atau** stabilitas (ARI). Rata-rata 5 seed dibandingkan dengan baseline; karena ARI B1 = 1,0, stabilitas tidak mungkin mengalahkan B1 — sehingga satu-satunya jalur adalah *downstream*. Tabel juga melaporkan jumlah seed yang secara individual mengalahkan B1/B2 dan varian lebih ketat (kedua metrik ROC-AUC **dan** F1 mengalahkan kedua baseline).
"""
    )
    code(
        r"""
acceptance = pd.read_csv(TABLES / "acceptance_summary.csv")
acc_cols = [
    "config_id", "p", "tau", "probe_roc_auc_mean", "delta_roc_auc_vs_B1",
    "probe_f1_mean", "delta_f1_vs_B1", "ari_mean", "delta_ari_vs_B2",
    "n_seeds_auc_gt_B1", "n_seeds_f1_gt_B1", "downstream_any_beats_b1_b2",
    "downstream_both_beats_b1_b2", "stability_beats_b1_b2", "acceptance_pass",
]
display(acceptance[acc_cols].round(4))
acc_meta = exp_meta["acceptance"]
print(f"Konfigurasi yang lulus (minimal 1 metrik downstream atau stabilitas): {acc_meta['passed_configs']}")
print(f"Konfigurasi yang lulus ketat (ROC-AUC DAN F1 keduanya > B1 & B2): {acc_meta['downstream_both_passed_configs']}")
print(f"Konfigurasi utama {MAIN_ID} lulus? {acc_meta['main_config_passed']} | lulus ketat? {acc_meta['main_config_downstream_both']}")
print(f"Terbaik per metrik -> ROC-AUC: {acc_meta['best_by_roc_auc']} | F1: {acc_meta['best_by_f1']} | ARI: {acc_meta['best_by_ari']} | Silhouette: {acc_meta['best_by_silhouette']}")
"""
    )
    md(
        r"""
**Status acceptance.**

- **Kriteria terpenuhi pada *downstream*:** 4 dari 5 konfigurasi lulus minimal satu metrik downstream (ROC-AUC atau F1 di atas B1 dan B2). Tiga konfigurasi lulus **ketat** (ROC-AUC **dan** F1 keduanya di atas B1 dan B2): **M1 utama $(0,4;\ 0,2)$**, M1 $(0,2;\ 0,2)$, dan M1 $(0,4;\ 0,1)$.
- **M1 utama lulus ketat:** ROC-AUC 0,8624 > 0,8541 (B1) & 0,8226 (B2); F1 0,5830 > 0,5783 (B1) & 0,5347 (B2); 5/5 seed AUC > B1 dan 4/5 seed F1 > B1.
- **Tidak ada konfigurasi yang lulus pada stabilitas:** ARI tertinggi adalah 0,5584 (M1 $p=0,4;\ \tau=0,5$) dan 0,5513 ($p=0,6;\ \tau=0,2$), masih jauh di bawah B2 (0,876) maupun B1 (1,000). Karena itu keunggulan M1 murni berasal dari *downstream*, bukan dari konsistensi klaster.
- **Yang gagal:** $p=0,6$ gagal total (ROC-AUC 0,8538 < B1 0,8541; F1 0,5670 < B1) dan $\tau=0,5$ hanya lulus via ROC-AUC (F1 0,5743 < B1 0,5783).

**Failure modes (ringkas; lengkap di laporan).** (1) *Cluster–representation mismatch*: K-Means mengharapkan klaster bulat terpisah, sedangkan encoder kontrastif menghasilkan manifold halus 64D dengan struktur risiko terdistribusi; Silhouette rendah (± 0,09) membuat banyak partisi K-Means punya objektif mirip sehingga label bergeser antar-seed. (2) *Trade-off stabilitas–downstream*: memperberat korupsi ($p$ naik) atau melunakkan temperatur ($\tau$ naik) menguatkan invarian kasar dan menaikkan ARI, tetapi membuang detail risiko halus sehingga F1 turun. (3) *Spesifikasi augmentation*: donor dari batch mempertahankan semantik one-hot, tetapi untuk fitur diskret seperti `NumOfProducts` kombinasi beberapa fitur yang diganti bersamaan bisa menghasilkan konteks yang tidak lazim. (4) *Evaluasi klaster tunggal*: profil seed 42 terlihat baik, tetapi identitas klaster tidak stabil antar-seed—segmentasi M1 belum dapat diandalkan sebagai penugasan segmen individual tanpa stabilisasi/ensemble atau metode klaster non-Euclidean (mis. HDBSCAN di Fase 4).
"""
    )

    # ------------------------------------------------------------------ Profil
    md(
        r"""
## 7. Profil segmen M1 utama & sensitivitas $k$

Profil di bawah dihitung pada seed 42: K-Means di-fit pada Train, lalu label Validation diperoleh dengan `predict`. Tabel memuat median dan IQR fitur utama serta churn rate Train vs Validation (indikasi tidak *overfit*). Visualisasi UMAP dan profil lengkap seluruh metode ditempatkan di Fase 4.
"""
    )
    code(
        r"""
profiles = pd.read_csv(TABLES / "cluster_profiles.csv")
prof_main = profiles[profiles["config_id"] == MAIN_ID].sort_values("risk_order")
prof_cols = [
    "risk_order", "kmeans_cluster", "n_train", "share_train_pct", "n_val",
    "churn_rate_train_pct", "churn_rate_val_pct",
    "median_Age", "q1_Age", "q3_Age",
    "median_Balance", "q1_Balance", "q3_Balance",
    "median_CreditScore", "q1_CreditScore", "q3_CreditScore",
    "mean_NumOfProducts", "share_Germany_pct", "share_Inactive_pct",
    "share_BalanceZero_pct", "share_NumOfProducts_3plus_pct",
]
print(f"Profil klaster M1 utama ({MAIN_ID}) seed {SEED_REF} - diurutkan dari churn Val terendah:")
display(prof_main[prof_cols].round(2))
display(Image(filename=str(FIGURES / "06_cluster_profiles.png"), width=1250))
"""
    )
    code(
        r"""
k_sens = pd.read_csv(TABLES / "k_sensitivity_main.csv")
display(k_sens.round(4))
b1_ksens = pd.read_csv(PHASE2_TABLES / "k_sensitivity.csv")
b1_ksens = b1_ksens[b1_ksens["method_id"] == "B1"].sort_values("k")
print("Pembanding B1 (dari Fase 2):")
display(b1_ksens[["k", "silhouette_train", "davies_bouldin_train", "ari_mean", "ari_std"]].round(4))
display(Image(filename=str(FIGURES / "07_k_sensitivity_main.png"), width=1250))
"""
    )
    md(
        r"""
**Interpretasi profil M1 utama (seed 42, Validation).**

- M1 utama membentuk lima segmen dengan **gradien usia yang sangat jelas**: median usia 28 → 36 → 38 → 41 → **53 tahun**, diikuti churn Validation 6,5% → 17,4% → 19,5% → 23,6% → **45,5%**. Ini berbeda dari B1/B2 yang memecah klaster menurut keaktifan × saldo nol × jumlah produk.
- Segmen risiko terendah (risiko 1) adalah nasabah **muda** (median 28; IQR 25–30) dengan ~1,5 produk dan 40% bersaldo nol (churn 6,5%; Train 8,8%). Segmen menengah (risiko 2–4) adalah nasabah usia 36–41; proporsi **Germany** dan **tidak aktif** meningkat pada risiko 3–4 (Germany 30–34%; tidak aktif 61–62%; churn 19,5–23,6%).
- Segmen risiko tertinggi (risiko 5) adalah nasabah **senior** (median 53; IQR 48–61) dengan churn **45,5%** (Train 38,7%), proporsi `NumOfProducts ≥ 3` tertinggi (6,4%), dan justru paling banyak **aktif** (hanya 27,3% tidak aktif)—pola ini sejalan dengan temuan EDA bahwa usia senior merupakan sinyal churn kuat. Dalam bahasa bisnis: prioritas retensi adalah nasabah matang/senior, terutama yang berada di Jerman dan tidak aktif.
- Churn Train dan Validation searah untuk kelima peringkat (8,8→6,5; 14,4→17,4; 18,5→19,5; 30,1→23,6; 38,7→45,5), meskipun fluktuasi Validation cukup besar karena ukuran klaster Val hanya 220–382 nasabah. **Peringatan:** profil ini hanya untuk seed 42; karena ARI antar-seed rendah, komposisi klaster yang sama belum tentu muncul pada seed lain.

**Sensitivitas $k$ (M1 utama).**

- ARI rata-rata **tidak pernah melewati 0,27** untuk semua $k=2\ldots8$ (tertinggi 0,2655 pada $k=5$; terendah 0,1898 pada $k=3$; $k=2$ bahkan memiliki pasangan seed dengan ARI ≈ −0,0001). Jadi ketidakstabilan M1 bukan artefak pilihan $k=5$.
- Silhouette tertinggi pada $k=2$ (0,1601) dan menurun hingga 0,0881 pada $k=8$; DBI terbaik pada $k=2$ (2,1057). Namun $k=2$ tetap tidak stabil (ARI 0,2445 ± 0,3219).
- Dibanding B1 (ARI 1,000 pada $k=5$), M1 konsisten lebih tidak stabil di semua $k$; keunggulan M1 terletak pada linear probe di $k=5$, bukan pada geometri/ stabilitas klaster.
"""
    )

    # ------------------------------------------------------------------ Penutup
    md(
        r"""
## 8. Kesimpulan Fase 3 & langkah menuju Fase 4

### Status Fase 3
- **Acceptance PRD terpenuhi:** M1 utama $(p=0,4;\ \tau=0,2)$ mengalahkan B1 dan B2 pada **ROC-AUC dan F1** (ROC-AUC 0,8624; F1 0,5830), dan 3 konfigurasi lulus ketat. Ini membuktikan nilai tambah representasi kontrastif untuk *downstream risk prediction*.
- **Namun belum unggul pada stabilitas maupun geometri:** ARI 0,2655 jauh di bawah B1 (1,000) dan B2 (0,876); Silhouette 0,0925 di bawah B1/B2; hanya DBI (2,2708) yang lebih baik dari B1/B2. B3 tetap unggul geometri (Silhouette 0,3587; DBI 1,1538) tetapi tidak stabil dan downstream-nya rendah.
- **Ablasi:** $p$ dan $\tau$ memperlihatkan trade-off yang konsisten—korupsi lebih berat / temperatur lebih besar menaikkan ARI (hingga 0,55) tetapi menurunkan F1; $(0,4;\ 0,2)$ adalah kompromi terbaik dan dipilih *a priori*, bukan hasil tuning pada Test.
- **Failure modes utama:** partisi K-Means pada embedding 64D yang halus tidak stabil antar-seed, meskipun informasi risiko tetap linear-decoded dengan baik dan tidak terjadi collapse.

### Langkah menuju Fase 4
1. **Evaluasi Test sekali** untuk B1/B2/B3 dan M1 (minimal konfigurasi utama; ablasi dilaporkan sebagai analisis sensitivitas) dengan protokol yang sama.
2. **UMAP 2D** untuk inspeksi kualitatif B1, B2, B3, dan M1 utama (Train/Val), disertai pewarnaan churn untuk menilai keterpisahan risiko.
3. **Profil segmen lengkap** (median/IQR fitur utama + churn rate Train/Val/Test) untuk semua metode, serta pembahasan segmentasi dalam bahasa bisnis perbankan.
4. Tinjau apakah klaster non-Euclidean (HDBSCAN) atau stabilisasi/ensemble K-Means dapat memperbaiki stabilitas M1 tanpa mengorbankan downstream; jika tidak, laporkan sebagai keterbatasan.
5. Susun draf paper (Fase 5) dengan narasi utama: *contrastive representation unggul untuk linear risk probing, tetapi K-Means belum stabil pada ruang latent kontrastif*.

### Artefak Fase 3
- Tabel: `reports/phase3/tables/` (per-seed, ringkasan, ablasi $p$/$\tau$, acceptance, ARI pairwise, perbandingan baseline, profil, sensitivitas $k$, riwayat pelatihan).
- Gambar: `reports/phase3/figures/` (9 gambar).
- Artefak: `data/phase3/` (`embeddings/`, `clusters/`, `models/` 25 model, `experiment_metadata.json`).
- Laporan: `reports/phase3/phase3_report.md`.
- Validasi: `python scripts/validate_phase3.py`.
"""
    )

    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "title": "Fase 3 — M1 Contrastive Encoder & Ablasi",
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
