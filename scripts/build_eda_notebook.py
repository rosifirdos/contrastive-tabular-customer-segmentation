"""Bangun notebook EDA Fase 1 (sel kode + narasi) secara terprogram.

Notebook yang dihasilkan: notebooks/01_eda_phase1.ipynb
Setelah dibangun, notebook dieksekusi dengan nbclient oleh scripts/run_phase1.py.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "01_eda_phase1.ipynb"


def build_notebook() -> nbf.NotebookNode:
    cells: list[nbf.NotebookNode] = []
    md = lambda text: cells.append(nbf.v4.new_markdown_cell(text.strip()))  # noqa: E731
    code = lambda text: cells.append(nbf.v4.new_code_cell(text.strip()))  # noqa: E731

    # ------------------------------------------------------------------ Judul
    md(
        r"""
# Fase 1 — Data & EDA: Segmentasi Nasabah dengan Contrastive Learning

**Judul PRD:** *Pembelajaran Representasi Kontrastif pada Data Tabular Perbankan Campuran untuk Segmentasi Risiko dan Perilaku Nasabah*

Notebook ini adalah keluaran **Fase 1** sesuai PRD:

1. Mengunduh/memverifikasi dataset publik **Bank Customer Churn Modelling** (10.000 nasabah).
2. Melakukan audit kualitas data: tipe, *missing values*, duplikat, outlier, dan distribusi target.
3. Menganalisis *skewness*, distribusi numerik, profil churn per kategori, serta korelasi/asosiasi fitur.
4. Menetapkan dan menjalankan *preprocessing pipeline* yang **bebas data leakage** (split 70/15/15 stratified; imputer, scaler, encoder di-fit hanya pada Train).
5. Menyimpan artefak split, array terproses, tabel, dan gambar untuk dipakai Fase 2–4.

> **Catatan:** label `Exited` hanya dipakai untuk analisis/validasi eksternal di notebook ini dan **tidak pernah** dimasukkan ke preprocessor atau fitur model.
"""
    )

    # ------------------------------------------------------------------ Setup
    md("## 0. Setup & konfigurasi\n\nSemua parameter eksperimen dibaca dari `configs/phase1.yaml` agar reproducible.")
    code(
        r"""
from pathlib import Path
import json
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
from IPython.display import display

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.preprocessing import make_splits, run_preprocessing, load_processed_splits

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
})

cfg = load_config(ROOT / "configs" / "phase1.yaml")
SEED = int(cfg["seed"])
TARGET = cfg["data"]["target"]
DROP = list(cfg["data"]["drop_columns"])
NUM = list(cfg["data"]["numerical_features"])
CAT = list(cfg["data"]["categorical_features"])
FEATURES = NUM + CAT

RAW_CSV = ROOT / cfg["paths"]["raw_csv"]
PROCESSED = ROOT / cfg["paths"]["processed_dir"]
REPORTS = ROOT / cfg["paths"]["reports_dir"]
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"
for _p in (TABLES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

PALETTE = {0: "#4C78A8", 1: "#E45756"}


def save_table(frame: pd.DataFrame, name: str, index: bool = False) -> Path:
    path = TABLES / name
    frame.to_csv(path, index=index)
    return path


def save_fig(fig: plt.Figure, name: str) -> Path:
    path = FIGURES / name
    fig.savefig(path)
    return path


print(f"Root proyek        : {ROOT}")
print(f"Random seed        : {SEED}")
print(f"Fitur numerik      : {NUM}")
print(f"Fitur kategorikal  : {CAT}")
print(f"Kolom dibuang      : {DROP}")
print(f"Target             : {TARGET}")
"""
    )

    # ------------------------------------------------------------------ 1. Audit
    md(
        r"""
## 1. Memuat data & audit kualitas

Dataset mentah diunduh dari mirror publik dan diverifikasi SHA-256-nya oleh `scripts/download_data.py` (lihat `data/raw/metadata.json`). Tiga kolom identitas/administratif (`RowNumber`, `CustomerId`, `Surname`) **tidak boleh** dipakai sebagai fitur karena merupakan ID/PII dan tidak punya makna generalisasi.
"""
    )
    code(
        r"""
df = pd.read_csv(RAW_CSV)
print(f"Shape dataset mentah: {df.shape[0]:,} baris x {df.shape[1]} kolom\n")

role_map = {
    "RowNumber": "ID/urutan (drop)",
    "CustomerId": "ID (drop)",
    "Surname": "PII (drop)",
    "CreditScore": "numerik",
    "Age": "numerik",
    "Tenure": "numerik",
    "Balance": "numerik",
    "EstimatedSalary": "numerik",
    "Geography": "kategorikal",
    "Gender": "kategorikal",
    "NumOfProducts": "kategorikal (diskret)",
    "HasCrCard": "kategorikal (biner)",
    "IsActiveMember": "kategorikal (biner)",
    "Exited": "target",
}

quality = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "n_missing": df.isna().sum().astype(int),
    "missing_pct": (df.isna().mean() * 100).round(3),
    "n_unique": df.nunique().astype(int),
    "role": pd.Series(role_map),
})
quality.index.name = "column"
save_table(quality.reset_index(), "data_quality.csv")
display(quality)

n_exact_dup = int(df.duplicated().sum())
n_feature_dup = int(df.duplicated(subset=FEATURES + [TARGET]).sum())
print(f"Total sel hilang            : {int(df.isna().sum().sum())}")
print(f"Baris duplikat persis       : {n_exact_dup}")
print(f"Duplikat pada fitur+target  : {n_feature_dup}")
print(f"CustomerId unik             : {df['CustomerId'].nunique():,} / {len(df):,}")
print(f"Surname unik                : {df['Surname'].nunique():,} / {len(df):,}")
"""
    )
    md(
        r"""
**Temuan audit.** Dataset berukuran 10.000 × 14, **tanpa missing value** dan **tanpa duplikat** (baik persis maupun pada kolom fitur+target). Karena itu imputer tetap dipasang di pipeline sebagai pengaman, tetapi tidak akan mengubah nilai apa pun pada dataset ini. `CustomerId` unik untuk seluruh baris dan `Surname` berkardinalitas tinggi sehingga keduanya hanya berpotensi menjadi *shortcut*/leakage dan dibuang.
"""
    )

    # ------------------------------------------------------------------ 2. Target
    md("## 2. Distribusi target (`Exited`)\n\nTarget tidak seimbang; split harus stratified dan metrik downstream tidak boleh hanya accuracy.")
    code(
        r"""
target_counts = df[TARGET].value_counts().sort_index()
target_summary = pd.DataFrame({
    "label": ["Tidak churn (0)", "Churn (1)"],
    "count": target_counts.to_numpy(),
    "pct": (target_counts.to_numpy() / len(df) * 100).round(2),
})
save_table(target_summary, "target_distribution.csv")
display(target_summary)

imbalance_ratio = target_counts.loc[0] / target_counts.loc[1]
print(f"Rasio kelas mayoritas:minoritas = {imbalance_ratio:.2f} : 1")

fig, ax = plt.subplots(figsize=(6.2, 4.2))
bars = ax.bar(
    ["Tidak churn (0)", "Churn (1)"],
    target_counts.to_numpy(),
    color=[PALETTE[0], PALETTE[1]],
    width=0.6,
)
ax.bar_label(bars, labels=[f"{c:,} ({p:.2f}%)" for c, p in zip(target_counts, target_counts / len(df) * 100)], padding=4, fontsize=10)
ax.set_ylabel("Jumlah nasabah")
ax.set_title("Distribusi target Exited")
ax.set_ylim(0, target_counts.max() * 1.15)
save_fig(fig, "01_target_distribution.png")
plt.show()
"""
    )

    # ------------------------------------------------------------------ 3. Numerik
    md(
        r"""
## 3. Analisis fitur numerik

Fokus PRD: *skewness* dan outlier. Tabel berikut juga menghitung porsi nilai nol dan outlier berbasis IQR ($Q_1 - 1{,}5\,\mathrm{IQR}$, $Q_3 + 1{,}5\,\mathrm{IQR}$). Outlier **tidak otomatis dihapus**—pada data perbankan, saldo/usia ekstrem sering valid secara bisnis.
"""
    )
    code(
        r"""
iqr_k = float(cfg["eda"]["iqr_multiplier"])
num_rows = []
for col in NUM:
    s = df[col]
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - iqr_k * iqr, q3 + iqr_k * iqr
    outliers = (s < lo) | (s > hi)
    num_rows.append({
        "feature": col,
        "count": int(s.count()),
        "mean": s.mean(),
        "std": s.std(),
        "min": s.min(),
        "q25": q1,
        "median": s.median(),
        "q75": q3,
        "max": s.max(),
        "iqr": iqr,
        "skewness": s.skew(),
        "kurtosis": s.kurt(),
        "zero_count": int((s == 0).sum()),
        "zero_pct": (s == 0).mean() * 100,
        "iqr_outlier_count": int(outliers.sum()),
        "iqr_outlier_pct": outliers.mean() * 100,
    })

numeric_summary = pd.DataFrame(num_rows).set_index("feature")
save_table(numeric_summary.reset_index(), "numeric_summary.csv")

display(
    numeric_summary[
        ["count", "mean", "std", "min", "median", "max", "skewness", "kurtosis",
         "zero_pct", "iqr_outlier_count", "iqr_outlier_pct"]
    ].round(3)
)
"""
    )
    code(
        r"""
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.ravel(), NUM):
    sns.histplot(
        data=df, x=col, hue=TARGET, bins=40, stat="density", common_norm=False,
        palette=PALETTE, alpha=0.38, ax=ax, legend=True,
    )
    ax.set_title(f"{col}  (skew={df[col].skew():.2f})")
    ax.set_ylabel("Densitas (per kelas)")
    ax.set_xlabel(col)
    if ax.legend_ is not None:
        ax.legend_.set_title("Exited")
axes.ravel()[-1].axis("off")
fig.suptitle("Distribusi fitur numerik mentah, dipecah menurut Exited", fontsize=14, y=1.01)
fig.tight_layout()
save_fig(fig, "02_numeric_distributions.png")
plt.show()
"""
    )
    md(
        r"""
**Temuan numerik.**

- **Age** adalah satu-satunya fitur kontinu dengan kemiringan cukup jelas (skew ≈ 1,0; ekor kanan hingga 92 tahun). Sebaran kelas churn bergeser ke usia lebih tua.
- **CreditScore, Tenure, EstimatedSalary** hampir simetris; **Balance** justru *zero-inflated*: sekitar **36%** nasabah bersaldo nol, sehingga mean dan std menyesatkan jika dibaca tanpa median/porsi nol. Ini bukan skewness biasa dan akan memengaruhi pilihan scaler.
- Outlier IQR hanya signifikan pada **Age** (≈ 3,6%, nasabah 63+ tahun) dan sedikit pada **CreditScore**; ini nilai yang valid, bukan *data error*, jadi tidak dihapus.
- Klaim PRD tentang fitur numerik "berskala miring" **hanya sebagian terbukti** pada dataset ini: yang menonjol adalah ekor kanan Age dan tumpukan nol pada Balance, bukan kemiringan semua fitur.
"""
    )

    # ------------------------------------------------------------------ 3.1 Age & Balance
    md("### 3.1 Pola non-linear: kelompok usia dan saldo nol\n\nHubungan usia–churn dan saldo nol–churn tidak monoton/linear; ini penting untuk interpretasi segmen dan pemilihan augmentasi di Fase 3.")
    code(
        r"""
eda_df = df.copy()
eda_df["AgeBand"] = pd.cut(
    eda_df["Age"],
    bins=cfg["eda"]["age_bins"],
    labels=cfg["eda"]["age_labels"],
    include_lowest=True,
)
age_band = (
    eda_df.groupby("AgeBand", observed=False)[TARGET]
    .agg(n="size", churn_count="sum", churn_rate="mean")
    .reset_index()
)
age_band["share_pct"] = age_band["n"] / len(eda_df) * 100
age_band["churn_rate_pct"] = age_band["churn_rate"] * 100
age_band = age_band.drop(columns="churn_rate")
save_table(age_band, "age_band_churn.csv")
print("Churn per kelompok usia:")
display(age_band.round(2))

eda_df["BalanceGroup"] = np.where(eda_df["Balance"] == 0, "Balance = 0", "Balance > 0")
balance_group = (
    eda_df.groupby("BalanceGroup")[TARGET]
    .agg(n="size", churn_count="sum", churn_rate="mean")
    .reset_index()
)
balance_group["share_pct"] = balance_group["n"] / len(eda_df) * 100
balance_group["churn_rate_pct"] = balance_group["churn_rate"] * 100
balance_group = balance_group.drop(columns="churn_rate")
save_table(balance_group, "balance_zero_churn.csv")
print("\nChurn menurut saldo nol vs positif:")
display(balance_group.round(2))
"""
    )
    code(
        r"""
overall_rate = df[TARGET].mean() * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))

bars = axes[0].bar(age_band["AgeBand"].astype(str), age_band["churn_rate_pct"], color="#4C78A8")
axes[0].axhline(overall_rate, color="#E45756", ls="--", lw=1.3, label=f"Rata-rata ({overall_rate:.2f}%)")
axes[0].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
axes[0].set_title("Churn rate per kelompok usia")
axes[0].set_xlabel("Kelompok usia")
axes[0].set_ylabel("Churn rate (%)")
axes[0].legend(loc="upper right")
axes[0].set_ylim(0, 70)

bars = axes[1].bar(balance_group["BalanceGroup"], balance_group["churn_rate_pct"], color=["#F58518", "#4C78A8"])
axes[1].axhline(overall_rate, color="#E45756", ls="--", lw=1.3, label=f"Rata-rata ({overall_rate:.2f}%)")
axes[1].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
axes[1].set_title("Churn rate: saldo nol vs saldo positif")
axes[1].set_xlabel("")
axes[1].set_ylabel("Churn rate (%)")
axes[1].legend(loc="upper right")
axes[1].set_ylim(0, 32)

fig.tight_layout()
save_fig(fig, "03_age_balance_churn.png")
plt.show()
"""
    )
    md(
        r"""
**Interpretasi domain.**

- Churn naik tajam seiring usia hingga kelompok **51–60 tahun**, lalu **turun** pada 61+ (pola *inverted-U*, bukan linear). Ini menjelaskan mengapa korelasi Spearman Age hanya moderat (≈ 0,32) meskipun Age sangat informatif.
- Nasabah dengan **Balance = 0** memiliki churn rate lebih rendah (≈ 13,8%) daripada yang bersaldo positif (≈ 24,1%). Saldo nol bukan sekadar "nilai kecil", melainkan kelompok perilaku tersendiri.
- Keduanya adalah kandidat kuat yang akan "ditangkap" klaster dan harus muncul dalam profil segmen Fase 4.
"""
    )

    # ------------------------------------------------------------------ 4. Kategorikal
    md("## 4. Analisis fitur kategorikal\n\nUntuk setiap kategori dihitung jumlah, proporsi, dan churn rate. `NumOfProducts`, `HasCrCard`, `IsActiveMember` diperlakukan sebagai kategorikal karena berskala nominal/diskret rendah, bukan besaran kontinu.")
    code(
        r"""
cat_rows = []
for col in CAT:
    for cat_value, cnt in df[col].value_counts().sort_index().items():
        mask = df[col] == cat_value
        cat_rows.append({
            "feature": col,
            "category": str(cat_value),
            "count": int(cnt),
            "share_pct": cnt / len(df) * 100,
            "churn_count": int(df.loc[mask, TARGET].sum()),
            "churn_rate_pct": df.loc[mask, TARGET].mean() * 100,
        })
cat_summary = pd.DataFrame(cat_rows)
save_table(cat_summary, "categorical_summary.csv")
display(cat_summary.round(2))
"""
    )
    code(
        r"""
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.ravel(), CAT):
    sub = cat_summary[cat_summary["feature"] == col]
    bars = ax.bar(sub["category"], sub["churn_rate_pct"], color="#4C78A8")
    ax.axhline(overall_rate, color="#E45756", ls="--", lw=1.2, label=f"Rata-rata ({overall_rate:.2f}%)")
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    ax.set_title(f"Churn rate menurut {col}")
    ax.set_xlabel("")
    ax.set_ylabel("Churn rate (%)")
    ax.set_ylim(0, max(105, sub["churn_rate_pct"].max() * 1.18))
    ax.legend(loc="upper left", fontsize=8)
axes.ravel()[-1].axis("off")
fig.suptitle("Churn rate per kategori fitur kategorikal", fontsize=14, y=1.01)
fig.tight_layout()
save_fig(fig, "04_categorical_churn_rates.png")
plt.show()
"""
    )
    md(
        r"""
**Temuan kategorikal.**

- **Geography:** Germany punya churn rate ≈ 32,4%, sekitar dua kali France (≈ 16,2%) dan Spain (≈ 16,7%). Ini asosiasi kategorikal terkuat dengan target (Cramér's V ≈ 0,17).
- **NumOfProducts:** hubungan sangat **non-monoton**: 1 produk ≈ 27,7%, 2 produk ≈ 7,6%, 3 produk ≈ 82,7%, 4 produk = **100%** (60 nasabah). Nilai 3–4 adalah segmen risiko ekstrem; korelasi linear fitur ini dengan target justru terlihat negatif/lemah sehingga tidak cukup diwakili satu koefisien linear.
- **IsActiveMember:** anggota tidak aktif churn ≈ 26,9% vs aktif ≈ 14,3%.
- **Gender:** Female ≈ 25,1% vs Male ≈ 16,5%. **HasCrCard** hampir tidak berbeda (≈ 20,8% vs 20,2%).
"""
    )

    # ------------------------------------------------------------------ 5. Korelasi
    md("## 5. Korelasi & asosiasi fitur\n\nKarena skala dan tipe fitur campuran, kita melihat (a) Pearson & Spearman antar numerik+target, (b) Cramér's V antar kategorikal+target, dan (c) korelasi point-biserial fitur one-hot dengan target.")
    code(
        r"""
corr_cols = NUM + [TARGET]
pearson = df[corr_cols].corr(method="pearson")
spearman = df[corr_cols].corr(method="spearman")

save_table(pearson.reset_index().rename(columns={"index": "feature"}), "correlation_pearson_numeric.csv")
save_table(spearman.reset_index().rename(columns={"index": "feature"}), "correlation_spearman_numeric.csv")

numeric_target = pd.DataFrame({
    "pearson_with_target": [pearson.loc[c, TARGET] for c in NUM],
    "spearman_with_target": [spearman.loc[c, TARGET] for c in NUM],
}, index=NUM)
numeric_target.index.name = "feature"
save_table(numeric_target.reset_index(), "numeric_target_correlation.csv")
display(numeric_target.round(3).sort_values("spearman_with_target", key=np.abs, ascending=False))

fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
sns.heatmap(pearson, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, ax=axes[0], cbar_kws={"shrink": 0.8})
axes[0].set_title("Pearson (numerik + target)")
sns.heatmap(spearman, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            square=True, ax=axes[1], cbar_kws={"shrink": 0.8})
axes[1].set_title("Spearman (numerik + target)")
fig.tight_layout()
save_fig(fig, "05_numeric_correlation_heatmap.png")
plt.show()

off_diag = spearman.loc[NUM, NUM].where(~np.eye(len(NUM), dtype=bool))
max_pair = off_diag.abs().stack().idxmax()
print(f"Korelasi Spearman absolut terbesar antar fitur numerik: {max_pair} = {off_diag.loc[max_pair]:.3f}")
"""
    )
    code(
        r"""
def cramers_v(x: pd.Series, y: pd.Series) -> float:
    '''Cramér's V (tanpa koreksi bias) untuk dua variabel kategorikal.'''
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    return float(np.sqrt((chi2 / n) / max(1, min(k - 1, r - 1))))


cat_assoc_cols = CAT + [TARGET]
cramers = pd.DataFrame(
    [[cramers_v(df[a], df[b]) for b in cat_assoc_cols] for a in cat_assoc_cols],
    index=cat_assoc_cols,
    columns=cat_assoc_cols,
)
save_table(cramers.reset_index().rename(columns={"index": "feature"}), "cramers_v_categorical.csv")
display(cramers.round(3))

cat_target = pd.DataFrame({
    "cramers_v_with_target": [cramers.loc[c, TARGET] for c in CAT],
}, index=CAT)
cat_target.index.name = "feature"
save_table(cat_target.reset_index(), "categorical_target_association.csv")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

num_bar = numeric_target["spearman_with_target"].sort_values()
colors_num = ["#E45756" if v > 0 else "#4C78A8" for v in num_bar]
axes[0].barh(num_bar.index, num_bar.values, color=colors_num)
axes[0].axvline(0, color="black", lw=0.8)
for i, v in enumerate(num_bar.values):
    axes[0].text(v + (0.008 if v >= 0 else -0.008), i, f"{v:.3f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=9)
axes[0].set_title("Asosiasi numerik dengan Exited (Spearman)")
axes[0].set_xlabel("Spearman ρ")
axes[0].set_xlim(-0.22, 0.42)

cat_bar = cat_target["cramers_v_with_target"].sort_values()
axes[1].barh(cat_bar.index, cat_bar.values, color="#F58518")
for i, v in enumerate(cat_bar.values):
    axes[1].text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=9)
axes[1].set_title("Asosiasi kategorikal dengan Exited (Cramér's V)")
axes[1].set_xlabel("Cramér's V")
axes[1].set_xlim(0, cat_bar.max() * 1.22)

fig.tight_layout()
save_fig(fig, "06_target_associations.png")
plt.show()
"""
    )
    code(
        r"""
onehot_eda = pd.get_dummies(df[CAT].astype(str), prefix=CAT, prefix_sep="_", dtype=float)
onehot_eda[TARGET] = df[TARGET].to_numpy()
onehot_target_corr = (
    onehot_eda.corr()[TARGET]
    .drop(TARGET)
    .rename("pearson_with_target")
    .rename_axis("encoded_feature")
    .reset_index()
    .sort_values("pearson_with_target", key=np.abs, ascending=False)
)
save_table(onehot_target_corr, "onehot_target_correlation.csv")
print("Korelasi Pearson fitur one-hot dengan target (10 teratas):")
display(onehot_target_corr.head(10).round(3))
"""
    )
    md(
        r"""
**Temuan korelasi/asosiasi.**

- Antar fitur numerik, korelasi linier maupun rank **sangat lemah** (|ρ| ≤ 0,04). Tidak ada multikolinearitas numerik yang perlu di-drop, tetapi juga berarti PCA linear mungkin tidak banyak memampatkan informasi—lihat cek PCA di Bagian 8.
- Asosiasi target terkuat berasal dari **NumOfProducts** (Cramér's V ≈ 0,39), **Age** (ρ ≈ 0,32), **Geography** (V ≈ 0,17), **IsActiveMember** (V ≈ 0,16), dan **Gender** (V ≈ 0,11)—kombinasi fitur numerik dan kategorikal, sesuai motivasi PRD.
- `NumOfProducts` menunjukkan bahwa korelasi Pearson/Spearman biasa dapat menyesatkan untuk hubungan non-monoton; ini alasan tambahan untuk representasi non-linear dan evaluasi berbasis klaster/profil.
"""
    )

    # ------------------------------------------------------------------ 6. Scaling
    md(
        r"""
## 6. Keputusan pra-pemrosesan: `RobustScaler` vs `QuantileTransformer`

PRD mengizinkan `QuantileTransformer` **atau** `RobustScaler`. Keputusan tidak diambil dari asumsi, melainkan diuji pada **data Train saja** (7.000 baris pertama hasil split stratified). Kita bandingkan kemiringan setelah transformasi dan posisi nilai nol `Balance`.
"""
    )
    code(
        r"""
from sklearn.preprocessing import RobustScaler, QuantileTransformer

splits_preview = make_splits(df, cfg)
train_raw = splits_preview["train"]
X_train_num = train_raw[NUM]

robust_scaler = RobustScaler().fit(X_train_num)
quantile_scaler = QuantileTransformer(
    n_quantiles=min(int(cfg["preprocessing"]["quantile_n_quantiles"]), len(X_train_num)),
    output_distribution="normal",
    subsample=max(int(cfg["preprocessing"]["quantile_n_quantiles"]), 10_000),
    random_state=SEED,
).fit(X_train_num)

Z_robust = pd.DataFrame(robust_scaler.transform(X_train_num), columns=NUM)
Z_quantile = pd.DataFrame(quantile_scaler.transform(X_train_num), columns=NUM)

scale_rows = []
for col in NUM:
    zero_mask = X_train_num[col].eq(0).to_numpy()
    scale_rows.append({
        "feature": col,
        "skew_raw": X_train_num[col].skew(),
        "skew_robust": Z_robust[col].skew(),
        "skew_quantile_normal": Z_quantile[col].skew(),
        "raw_value_zero_%": zero_mask.mean() * 100,
        "zero_mapped_robust": float(Z_robust.loc[zero_mask, col].iloc[0]) if zero_mask.any() else np.nan,
        "zero_mapped_quantile_normal": float(Z_quantile.loc[zero_mask, col].iloc[0]) if zero_mask.any() else np.nan,
    })
scaling_comparison = pd.DataFrame(scale_rows)
save_table(scaling_comparison, "scaling_comparison.csv")
display(scaling_comparison.round(3))
"""
    )
    code(
        r"""
focus_cols = ["Balance", "CreditScore", "Age"]
methods = [
    ("Mentah", train_raw[focus_cols]),
    ("RobustScaler", Z_robust[focus_cols]),
    ("QuantileTransformer (normal)", Z_quantile[focus_cols]),
]
fig, axes = plt.subplots(len(focus_cols), 3, figsize=(14, 10))
for i, col in enumerate(focus_cols):
    for j, (method_name, frame) in enumerate(methods):
        ax = axes[i, j]
        sns.histplot(frame[col], bins=40, color="#4C78A8", ax=ax)
        ax.set_title(f"{col} — {method_name}")
        ax.set_xlabel("")
        ax.set_ylabel("Frekuensi" if j == 0 else "")
fig.suptitle("Perbandingan scaling pada data Train (fit hanya pada Train)", fontsize=14, y=1.005)
fig.tight_layout()
save_fig(fig, "07_scaling_comparison.png")
plt.show()
"""
    )
    md(
        r"""
**Keputusan: `RobustScaler` (median & IQR) untuk pipeline utama.**

Alasannya berbasis bukti di tabel/plot:

1. **Balance zero-inflated.** `QuantileTransformer(output_distribution="normal")` memetakan seluruh **≈ 2.536 nasabah bersaldo nol di Train (36,2%)** ke satu nilai ekstrem sekitar **−5,2**, menciptakan *point mass* buatan yang jauh dari sebaran lainnya. `RobustScaler` menempatkan nol di sekitar **−0,76**, berdekatan dengan saldo positif rendah, sehingga struktur asli tetap terjaga.
2. **Fitur diskret/ber-tie.** `CreditScore` hanya punya 460 nilai unik; pemetaan kuantil-normal justru menaikkan skewness-nya dari ≈ −0,05 menjadi ≈ 1,45. `RobustScaler` mempertahankan skewness asli (≈ −0,05).
3. **Skewness asli terbatas.** Selain Age (≈ 1,0), fitur kontinu lain hampir simetris; outlier Age adalah nasabah senior yang valid. `RobustScaler` cukup tahan terhadap outlier tanpa mengubah bentuk distribusi secara artifisial.
4. Pipeline tetap mendukung opsi `numeric_transform: quantile_normal` di config untuk ablasi Fase 3/4 bila diperlukan.
"""
    )

    # ------------------------------------------------------------------ 7. Pipeline
    md(
        r"""
## 7. Split & pipeline pra-pemrosesan (anti-leakage)

Langkah yang dijalankan `run_preprocessing`:

1. **Split stratified 70/15/15** berdasarkan `Exited` dengan seed 42 → 7.000 Train, 1.500 Validation, 1.500 Test.
2. Drop `RowNumber`, `CustomerId`, `Surname`; target tidak ikut ke matriks fitur.
3. `ColumnTransformer`:
   - **numerik:** `SimpleImputer(median)` → `RobustScaler` (fit di Train);
   - **kategorikal:** `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` (fit di Train).
4. Transformasi Train/Val/Test memakai preprocessor yang **sama** dan sudah di-fit; output disimpan sebagai `float32`.
"""
    )
    code(
        r"""
metadata = run_preprocessing(cfg)

split_summary = pd.DataFrame.from_dict(metadata["split"]["summary"], orient="index")
split_summary.index.name = "split"
split_summary = split_summary.reset_index()
split_summary["churn_rate_pct"] = split_summary["churn_rate"] * 100
split_summary["share_pct"] = split_summary["share_of_total"] * 100
save_table(split_summary, "split_summary.csv")
display(split_summary[["split", "n", "share_pct", "churn_count", "churn_rate_pct"]].round(3))

print(f"Dimensi fitur masukan : {metadata['features']['n_input_features']} ({len(NUM)} numerik + {len(CAT)} kategorikal)")
print(f"Dimensi setelah OHE   : {metadata['features']['n_output_dimensions']}")
print(f"Preprocessor di-fit pada: {metadata['preprocessing']['fit_on']}")
"""
    )
    code(
        r"""
proc = load_processed_splits(PROCESSED)

features_df = pd.DataFrame({
    "tipe": ["numerik"] * len(NUM) + ["kategorikal (one-hot)"] * (len(proc["feature_names"]) - len(NUM)),
    "fitur_hasil_transformasi": proc["feature_names"],
})
save_table(features_df, "output_features.csv")
display(features_df)

# Verifikasi split dari file CSV yang tersimpan
split_idx = {
    name: set(pd.read_csv(PROCESSED / "splits" / f"{name}.csv")["original_index"].tolist())
    for name in ("train", "val", "test")
}
disjoint_complete = (
    len(split_idx["train"] | split_idx["val"] | split_idx["test"]) == len(df)
    and sum(len(v) for v in split_idx.values()) == len(df)
)

X_all_finite = all(np.isfinite(proc[f"X_{n}"]).all() for n in ("train", "val", "test"))
pii_leaked = any(name.startswith(tuple(DROP)) for name in proc["feature_names"])
target_leaked = TARGET in proc["feature_names"] or any(name.startswith(TARGET + "_") for name in proc["feature_names"])

checks = pd.DataFrame(
    [
        ("Bentuk X_train / X_val / X_test", f"{proc['X_train'].shape} / {proc['X_val'].shape} / {proc['X_test'].shape}"),
        ("Dtype matriks fitur", str(proc["X_train"].dtype)),
        ("Dimensi masukan -> keluaran", f"{len(FEATURES)} -> {len(proc['feature_names'])}"),
        ("Semua nilai finite (tanpa NaN/Inf)", bool(X_all_finite)),
        ("Target tidak ada di fitur", bool(not target_leaked)),
        ("Kolom ID/PII tidak ada di fitur", bool(not pii_leaked)),
        ("Split disjoint & mencakup 10.000 baris", bool(disjoint_complete)),
        ("Preprocessor di-fit hanya pada Train", "Ya — X_train (7.000 baris), tanpa target"),
        ("Rasio churn Train / Val / Test", " / ".join(f"{metadata['split']['summary'][n]['churn_rate']*100:.2f}%" for n in ("train", "val", "test"))),
    ],
    columns=["Pemeriksaan", "Hasil"],
)
save_table(checks, "preprocessing_checks.csv")
display(checks)

stats = pd.DataFrame(metadata["transformed_train_stats"]).T
stats.index.name = "feature"
save_table(stats.reset_index(), "transformed_train_stats.csv")
print("Statistik fitur hasil transformasi pada Train (20 baris pertama):")
display(stats.head(20).round(3))
"""
    )

    # ------------------------------------------------------------------ 8. PCA
    md("## 8. Cek cepat varians PCA (konteks untuk baseline B2)\n\nPCA di-fit pada `X_train` terproses (18 dimensi) hanya untuk melihat seberapa kompak representasi linear yang mungkin diperoleh. Ini bukan evaluasi clustering—hanya informasi perencanaan untuk Fase 2.")
    code(
        r"""
from sklearn.decomposition import PCA

pca_full = PCA(random_state=SEED).fit(proc["X_train"])
evr = pca_full.explained_variance_ratio_
cum_evr = np.cumsum(evr)
pca_table = pd.DataFrame({
    "component": np.arange(1, len(evr) + 1),
    "explained_variance_ratio": evr,
    "cumulative_variance": cum_evr,
})
save_table(pca_table, "pca_explained_variance.csv")

for threshold in (0.80, 0.90, 0.95):
    k = int(np.searchsorted(cum_evr, threshold) + 1)
    print(f"Komponen untuk >= {threshold*100:.0f}% varians: {k} dari {len(evr)}")
print(f"2 komponen pertama menjelaskan: {cum_evr[1]*100:.2f}% varians")

fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(pca_table["component"], cum_evr * 100, marker="o", color="#4C78A8")
ax.axhline(90, color="#E45756", ls="--", lw=1.2, label="90% varians")
ax.axhline(95, color="#54A24B", ls=":", lw=1.4, label="95% varians")
ax.set_xlabel("Jumlah komponen utama")
ax.set_ylabel("Varians kumulatif (%)")
ax.set_title("PCA pada fitur terproses (RobustScaler + One-Hot), Train")
ax.set_xticks(range(1, len(evr) + 1))
ax.legend()
ax.grid(True, alpha=0.3)
save_fig(fig, "08_pca_cumulative_variance.png")
plt.show()
"""
    )
    md(
        r"""
**Implikasi.** Fitur numerik hampir saling independen dan one-hot antar-kelompok menyumbang beberapa arah varians tambahan; karena itu dibutuhkan cukup banyak komponen untuk mencapai 90–95% varians. Artinya, reduksi linear (PCA) belum tentu memberi representasi 2D/3D yang memadai untuk segmentasi—pengujian B2 di Fase 2 akan membuktikannya secara empiris, bukan diasumsikan di sini.
"""
    )

    # ------------------------------------------------------------------ 9. Ringkasan
    md(
        r"""
## 9. Ringkasan Fase 1 & implikasi untuk Fase 2–4

### Kualitas data & target
- Dataset final: **10.000 baris**, 10 fitur masukan (5 numerik + 5 kategorikal), 1 target biner `Exited`; 3 kolom ID/PII dibuang.
- **0 missing value**, **0 duplikat**; outlier ekstrem yang ada valid secara domain (usia senior, credit score rendah) → dipertahankan.
- Target tidak seimbang: **20,37% churn** (2.037) vs 79,63% tidak churn (7.963); split stratified 70/15/15 mempertahankan proporsi (≈ 20,4% / 20,4% / 20,3%).

### Sinyal utama untuk segmentasi & risiko
- **Age** (ρ Spearman ≈ 0,32) dengan pola churn *inverted-U*: puncak di 51–60 tahun, turun di 61+.
- **NumOfProducts** non-monoton dan sangat kuat (Cramér's V ≈ 0,39): 3 produk ≈ 82,7% churn, 4 produk = 100% churn (hanya 60 nasabah).
- **Geography** (Germany ≈ 32,4% vs ≈ 16–17% lainnya), **IsActiveMember** (tidak aktif ≈ 26,9% vs aktif ≈ 14,3%), **Gender** (Female ≈ 25,1% vs Male ≈ 16,5%).
- **Balance = 0** (≈ 36% nasabah) berasosiasi dengan churn lebih rendah (≈ 13,8% vs ≈ 24,1%); ini kelompok perilaku khusus, bukan noise.
- Antar fitur numerik |ρ| ≤ 0,04; tidak ada multikolinearitas numerik.

### Keputusan pra-pemrosesan
- Split stratified **70/15/15** dengan seed 42 → 7.000 / 1.500 / 1.500 baris.
- Numerik: `SimpleImputer(median)` → `RobustScaler` (dipilih setelah membandingkan dengan `QuantileTransformer`; lihat Bagian 6).
- Kategorikal: `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`.
- Dimensi fitur: **10 fitur masukan → 18 dimensi** terproses, semuanya `float32`, finite, tanpa target/ID/PII.
- Semua imputer/scaler/encoder di-fit **hanya pada Train**.

### Implikasi metodologis untuk fase berikutnya
1. **SCARF augmentation sebaiknya bekerja pada level fitur asli/kelompok one-hot**, bukan menukar satu dummy one-hot secara terpisah (mis. `Geography_France` diganti tanpa `Geography_Germany`), agar pasangan positif tetap semantik. Untuk numerik, **marginal sampling** lebih aman daripada Gaussian jitter karena ada lonjakan nol dan batas domain (usia, saldo tidak boleh negatif).
2. **Evaluasi harus melaporkan lebih dari Silhouette**: hubungan non-linear (Age, NumOfProducts) dan klaster risiko ekstrem membuat metrik geometri saja bisa menyesatkan; ARI stabilitas, linear probe ROC-AUC/F1, dan profil risiko segmen wajib dilaporkan bersama.
3. **Class imbalance** → linear probe sebaiknya memakai `class_weight="balanced"` atau strategi setara; laporkan ROC-AUC dan F1 (bukan accuracy).
4. **Baseline PCA** perlu diuji dengan beberapa jumlah komponen (bukan hanya 2D), karena 2 komponen pertama tidak menjelaskan mayoritas varians.

### Artefak yang dihasilkan
- `data/processed/splits/{train,val,test}.csv` — split mentah tanpa ID/PII.
- `data/processed/X_{train,val,test}.npy`, `y_{train,val,test}.npy` — matriks siap pakai Fase 2–4.
- `data/processed/preprocessor.joblib` — preprocessor ter-fit (Train saja).
- `data/processed/feature_names.json`, `preprocessing_metadata.json`.
- `reports/phase1/tables/*.csv` dan `reports/phase1/figures/*.png`.
- `reports/phase1/phase1_report.md` — ringkasan naratif Fase 1.
"""
    )

    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
            "title": "Fase 1 — Data & EDA",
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
