"""Validasi otomatis artefak Fase 3 (M1 contrastive encoder + ablasi).

Skrip ini memeriksa:
- protokol & anti-leakage (Test tidak dipakai, fitur grup/one-hot valid);
- verifikasi komponen SCARF dan NT-Xent;
- reproduksi embedding dari 25 model tersimpan (5 konfigurasi x 5 seed);
- label klaster, metrik geometri, ARI pairwise, dan linear probe;
- tabel ablasi, perbandingan baseline, acceptance, profil, sensitivitas k;
- gambar, notebook tereksekusi, dan laporan naratif.
"""

from __future__ import annotations

import inspect
import json
from itertools import combinations
from pathlib import Path
import sys

import nbformat
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config, project_path  # noqa: E402
from src.contrastive import (  # noqa: E402
    ContrastiveEncoder,
    build_feature_groups,
    encode_representation,
    nt_xent_loss,
    parameter_breakdown,
    scarf_augment,
    train_contrastive_encoder,
    validate_onehot_groups,
)
from src.evaluation import effective_rank, fit_kmeans  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"  [OK] {message}")


def _close(a: float, b: float, tol: float = 1e-7) -> bool:
    return bool(abs(float(a) - float(b)) <= tol)


def main() -> None:
    cfg = load_config(ROOT / "configs" / "phase3.yaml")
    processed_dir = project_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = project_path(cfg, cfg["paths"]["reports_dir"])
    artifacts_dir = project_path(cfg, cfg["paths"]["artifacts_dir"])
    phase2_reports_dir = project_path(cfg, cfg["paths"]["phase2_reports_dir"])
    phase2_artifacts_dir = project_path(cfg, cfg["paths"]["phase2_artifacts_dir"])
    tables_dir = reports_dir / "tables"
    figures_dir = reports_dir / "figures"

    seeds = [int(s) for s in cfg["seeds"]]
    seed_ref = int(cfg["seed"])
    k_main = int(cfg["protocol"]["k_primary"])
    k_candidates = [int(k) for k in cfg["protocol"]["k_candidates"]]
    km_kwargs = {
        "n_init": int(cfg["protocol"]["n_init"]),
        "max_iter": int(cfg["protocol"]["max_iter"]),
        "tol": float(cfg["protocol"]["tol"]),
    }
    probe_kwargs = {
        "C": float(cfg["linear_probe"]["C"]),
        "class_weight": cfg["linear_probe"]["class_weight"],
        "max_iter": int(cfg["linear_probe"]["max_iter"]),
        "solver": cfg["linear_probe"]["solver"],
        "threshold": float(cfg["linear_probe"]["threshold"]),
    }

    print("1) Protokol & anti-leakage")
    with (artifacts_dir / "experiment_metadata.json").open(encoding="utf-8") as fh:
        meta = json.load(fh)
    check(meta["phase"] == 3, "metadata fase = 3")
    check(meta["test_set_used"] is False, "Test set tidak dipakai di Fase 3")
    check(meta["evaluate_on"] == "validation", "evaluasi non-geometri pada Validation")
    check(meta["seeds"] == seeds and len(seeds) == 5, "5 seed sesuai konfigurasi")
    check(meta["k_primary"] == k_main == 5, "k utama = 5")
    check(meta["n_train"] == 7000 and meta["n_val"] == 1500, "ukuran Train/Val = 7000/1500")
    check(meta["main_config_id"] == cfg["main_config"] == "M1_p04_t02", "konfigurasi utama = M1_p04_t02")
    expected_cfg = {c["id"]: c for c in cfg["configs"]}
    meta_cfg = {c["id"]: c for c in meta["configs"]}
    check(set(expected_cfg) == set(meta_cfg) and len(meta_cfg) == 5, "5 konfigurasi M1 tercatat di metadata")
    check(_close(meta_cfg["M1_p04_t02"]["p"], 0.4) and _close(meta_cfg["M1_p04_t02"]["tau"], 0.2), "konfigurasi utama p=0.4, tau=0.2")
    check(meta_cfg["M1_p04_t02"]["role"] == "main", "role konfigurasi utama = main")
    check(
        sorted(meta_cfg[c]["p"] for c in meta_cfg if _close(meta_cfg[c]["tau"], 0.2)) == [0.2, 0.4, 0.6],
        "ablasi p mencakup 0.2, 0.4, 0.6 pada tau=0.2",
    )
    check(
        sorted(meta_cfg[c]["tau"] for c in meta_cfg if _close(meta_cfg[c]["p"], 0.4)) == [0.1, 0.2, 0.5],
        "ablasi tau mencakup 0.1, 0.2, 0.5 pada p=0.4",
    )
    for sub in ("embeddings", "clusters", "models"):
        check(
            not any("test" in p.name.lower() for p in (artifacts_dir / sub).glob("*")),
            f"tidak ada berkas Test di data/phase3/{sub}",
        )
    sig = inspect.signature(train_contrastive_encoder)
    check(
        not any(name in ("y", "y_train", "labels", "target") for name in sig.parameters),
        "train_contrastive_encoder tidak menerima label/target",
    )
    ct_src = (ROOT / "src" / "contrastive.py").read_text(encoding="utf-8")
    ct_code = "\n".join(line.split("#", 1)[0] for line in ct_src.splitlines())
    check("y_train" not in ct_code and "y_val" not in ct_code, "modul contrastive tidak memakai label")

    print("2) Data & grup fitur")
    X_train = np.load(processed_dir / "X_train.npy").astype(np.float64)
    X_val = np.load(processed_dir / "X_val.npy").astype(np.float64)
    y_train = np.load(processed_dir / "y_train.npy").astype(int)
    y_val = np.load(processed_dir / "y_val.npy").astype(int)
    with (processed_dir / "feature_names.json").open(encoding="utf-8") as fh:
        feature_names = list(json.load(fh))
    with (processed_dir / "preprocessing_metadata.json").open(encoding="utf-8") as fh:
        prep_meta = json.load(fh)
    check(X_train.shape == (7000, 18) and X_val.shape == (1500, 18), "bentuk X Train/Val benar")
    check(len(feature_names) == 18 and "Exited" not in feature_names, "18 fitur, target tidak termasuk")
    groups = build_feature_groups(
        feature_names,
        prep_meta["features"]["numerical_features"],
        prep_meta["features"]["categorical_features"],
    )
    check(len(groups) == 10, "10 grup fitur asli (5 numerik + 5 kategorikal)")
    check(
        sorted(i for g in groups for i in g["indices"]) == list(range(18)),
        "grup fitur mempartisi 18 kolom tepat satu kali",
    )
    check(len([i for g in groups for i in g["indices"]]) == 18, "tidak ada kolom duplikat antar grup")
    check(validate_onehot_groups(X_train, groups), "blok one-hot X_train valid")
    check(validate_onehot_groups(X_val, groups), "blok one-hot X_val valid")
    check(meta["feature_groups"] == groups, "grup fitur di metadata sama dengan hasil build")

    print("3) Verifikasi SCARF, NT-Xent, dan arsitektur")
    group_idx = [list(g["indices"]) for g in groups]
    gen = torch.Generator().manual_seed(7)
    Xb = torch.from_numpy(X_train[:4096].astype(np.float32))
    v0 = scarf_augment(Xb, 0.0, group_idx, gen)
    check(torch.allclose(v0, Xb), "SCARF p=0 identik dengan input")
    v1, m1 = scarf_augment(Xb, 1.0, group_idx, gen, return_mask=True)
    check(bool(m1.all()), "SCARF p=1 mengganti semua grup")
    check(validate_onehot_groups(v1, groups), "SCARF p=1 mempertahankan blok one-hot valid")
    vp, mp = scarf_augment(Xb, 0.4, group_idx, gen, return_mask=True)
    rate = float(mp.float().mean())
    check(abs(rate - 0.4) < 0.03, f"SCARF p=0.4 laju korupsi empiris {rate:.4f} dekat 0.4")
    check(validate_onehot_groups(vp, groups), "SCARF p=0.4 mempertahankan blok one-hot valid")
    # Setiap blok kategorikal hasil augmentasi harus sama dengan blok salah satu baris asli.
    ok_donor = True
    for g in groups:
        if g["kind"] != "categorical":
            continue
        original_blocks = {tuple(row) for row in Xb[:, g["indices"]].numpy().round(4).tolist()}
        aug_blocks = {tuple(row) for row in vp[:, g["indices"]].numpy().round(4).tolist()}
        ok_donor = ok_donor and aug_blocks.issubset(original_blocks)
    check(ok_donor, "blok kategorikal hasil SCARF berasal dari blok donor yang valid")

    z = torch.randn(16, 32, generator=gen)
    z2 = torch.randn(16, 32, generator=gen)
    loss_same = float(nt_xent_loss(z, z, 0.2))
    loss_scaled = float(nt_xent_loss(2.0 * z, 3.0 * z, 0.2))
    loss_rand = float(nt_xent_loss(z, z2, 0.2))
    loss_swap = float(nt_xent_loss(z2, z, 0.2))
    check(loss_same < 0.5, f"NT-Xent pasangan identik rendah ({loss_same:.4f})")
    check(abs(loss_same - loss_scaled) < 1e-5, "NT-Xent invarian terhadap skala (ternormalisasi L2)")
    check(abs(loss_rand - loss_swap) < 1e-5, "NT-Xent simetris terhadap z1/z2")
    check(loss_rand > 1.0, f"NT-Xent pasangan acak tinggi ({loss_rand:.4f})")

    enc_cfg = cfg["encoder"]
    model_chk = ContrastiveEncoder(
        input_dim=18,
        hidden_dims=enc_cfg["hidden_dims"],
        projection_hidden_dims=enc_cfg["projection_hidden_dims"],
        projection_dim=enc_cfg["projection_dim"],
        norm=enc_cfg["norm"],
        activation=enc_cfg["activation"],
        dropout=enc_cfg["dropout"],
    )
    parts = parameter_breakdown(model_chk)
    check(parts["total"] == meta["encoder"]["n_params"], "jumlah parameter sesuai metadata")
    check(model_chk.representation_dim == 64 and model_chk.projection_dim == 32, "dimensi h=64 dan z=32")
    with torch.no_grad():
        h_dummy, z_dummy = model_chk(torch.zeros(5, 18))
    check(tuple(h_dummy.shape) == (5, 64) and tuple(z_dummy.shape) == (5, 32), "bentuk output encoder/projection benar")

    print("4) Training summary & riwayat loss")
    train_sum = pd.read_csv(tables_dir / "training_summary.csv")
    history = pd.read_csv(tables_dir / "training_history.csv")
    ordered_ids = list(meta["ordered_config_ids"])
    check(len(train_sum) == 25, "training_summary berisi 25 run")
    check(len(history) == 25 * int(enc_cfg["epochs"]), "training_history berisi 25 x 60 epoch")
    check(
        set(map(tuple, train_sum[["config_id", "seed"]].to_numpy())) == {(c, s) for c in ordered_ids for s in seeds},
        "semua pasangan konfigurasi x seed lengkap",
    )
    check((train_sum["epochs"] == int(enc_cfg["epochs"])).all(), "epoch sesuai konfigurasi")
    check((train_sum["batch_size"] == int(enc_cfg["batch_size"])).all(), "batch size sesuai konfigurasi")
    check((train_sum["torch_threads"] == int(enc_cfg["torch_threads"])).all(), "torch threads sesuai konfigurasi")
    check((train_sum["n_params"] == meta["encoder"]["n_params"]).all(), "n_params konsisten semua run")
    check(np.isfinite(train_sum[["initial_loss", "final_loss", "min_loss"]]).all().all(), "semua loss finite")
    check((train_sum["final_loss"] < train_sum["initial_loss"]).all(), "loss akhir < loss awal pada semua run")
    check(
        np.allclose(
            train_sum["loss_reduction_pct"],
            (train_sum["initial_loss"] - train_sum["final_loss"]) / train_sum["initial_loss"] * 100.0,
            atol=1e-6,
        ),
        "loss_reduction_pct konsisten",
    )
    for cid in ordered_ids:
        for s in seeds:
            sub = history[(history["config_id"] == cid) & (history["seed"] == s)].sort_values("epoch")
            if list(sub["epoch"]) != list(range(1, int(enc_cfg["epochs"]) + 1)):
                raise AssertionError(f"riwayat epoch tidak lengkap untuk {cid} seed {s}")
            if not np.isfinite(sub["train_loss"]).all():
                raise AssertionError(f"loss non-finite di riwayat {cid} seed {s}")
    check(True, "riwayat epoch 1..60 lengkap dan finite untuk semua run")

    print("5) Reproduksi embedding dari model & metrik per seed")
    per_seed = pd.read_csv(tables_dir / "contrastive_per_seed.csv")
    check(len(per_seed) == 25, "contrastive_per_seed berisi 25 baris")
    torch.set_num_threads(1)
    labels_store: dict[str, dict[int, dict[str, np.ndarray]]] = {cid: {} for cid in ordered_ids}
    emb_store: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {cid: {} for cid in ordered_ids}
    max_embed_diff = 0.0
    for cid in ordered_ids:
        for s in seeds:
            model = ContrastiveEncoder(
                input_dim=18,
                hidden_dims=enc_cfg["hidden_dims"],
                projection_hidden_dims=enc_cfg["projection_hidden_dims"],
                projection_dim=enc_cfg["projection_dim"],
                norm=enc_cfg["norm"],
                activation=enc_cfg["activation"],
                dropout=enc_cfg["dropout"],
            )
            state = torch.load(
                artifacts_dir / "models" / f"M1_{cid}_seed{s}.pt", map_location="cpu", weights_only=True
            )
            model.load_state_dict(state)
            model.eval()
            ztr_saved = np.load(artifacts_dir / "embeddings" / f"M1_{cid}_seed{s}_train.npy")
            zva_saved = np.load(artifacts_dir / "embeddings" / f"M1_{cid}_seed{s}_val.npy")
            if ztr_saved.shape != (7000, 64) or zva_saved.shape != (1500, 64):
                raise AssertionError(f"bentuk embedding salah untuk {cid} seed {s}")
            if ztr_saved.dtype != np.float32 or zva_saved.dtype != np.float32:
                raise AssertionError(f"dtype embedding bukan float32 untuk {cid} seed {s}")
            ztr_live = encode_representation(model, X_train.astype(np.float32))
            zva_live = encode_representation(model, X_val.astype(np.float32))
            diff = max(
                float(np.max(np.abs(ztr_live - ztr_saved))),
                float(np.max(np.abs(zva_live - zva_saved))),
            )
            max_embed_diff = max(max_embed_diff, diff)
            if diff > 1e-4:
                raise AssertionError(f"embedding tidak terreproduksi untuk {cid} seed {s}: diff={diff}")
            emb_store[cid][s] = (ztr_saved.astype(np.float64), zva_saved.astype(np.float64))
            if not (np.isfinite(ztr_saved).all() and np.isfinite(zva_saved).all()):
                raise AssertionError(f"embedding non-finite untuk {cid} seed {s}")
    check(max_embed_diff <= 1e-4, f"25 model mereproduksi embedding Train/Val (selisih maks {max_embed_diff:.2e})")

    max_sil_diff = max_dbi_diff = max_inertia_diff = max_probe_diff = 0.0
    for cid in ordered_ids:
        for s in seeds:
            Ztr, Zva = emb_store[cid][s]
            saved_tr = np.load(artifacts_dir / "clusters" / f"M1_{cid}_seed{s}_train.npy").astype(np.int64)
            saved_va = np.load(artifacts_dir / "clusters" / f"M1_{cid}_seed{s}_val.npy").astype(np.int64)
            check_shapes = saved_tr.shape == (7000,) and saved_va.shape == (1500,)
            if not check_shapes:
                raise AssertionError(f"bentuk label salah untuk {cid} seed {s}")
            km = fit_kmeans(Ztr, k=k_main, seed=s, **km_kwargs)
            ari_lbl = float(adjusted_rand_score(saved_tr, km.labels_))
            if ari_lbl < 1.0 - 1e-9:
                raise AssertionError(f"label Train tidak cocok dengan K-Means refit ({cid}, seed {s})")
            labels_store[cid][s] = {"train": saved_tr, "val": saved_va}
            pred_va = km.predict(Zva).astype(np.int64)
            if not np.array_equal(saved_va, pred_va):
                raise AssertionError(f"label Val tidak cocok dengan predict K-Means ({cid}, seed {s})")
            row = per_seed[(per_seed["config_id"] == cid) & (per_seed["seed"] == s)].iloc[0]
            sil = float(silhouette_score(Ztr, km.labels_))
            dbi = float(davies_bouldin_score(Ztr, km.labels_))
            max_sil_diff = max(max_sil_diff, abs(sil - float(row["silhouette_train"])))
            max_dbi_diff = max(max_dbi_diff, abs(dbi - float(row["davies_bouldin_train"])))
            max_inertia_diff = max(max_inertia_diff, abs(float(km.inertia_) - float(row["inertia_train"])))
            if abs(sil - float(row["silhouette_train"])) > 1e-8 or abs(dbi - float(row["davies_bouldin_train"])) > 1e-8:
                raise AssertionError(f"metrik geometri tidak cocok ({cid}, seed {s})")
            clf = LogisticRegression(
                C=float(probe_kwargs["C"]),
                class_weight=probe_kwargs["class_weight"],
                max_iter=int(probe_kwargs["max_iter"]),
                solver=probe_kwargs["solver"],
                random_state=s,
            )
            clf.fit(Ztr, y_train)
            proba = clf.predict_proba(Zva)[:, 1]
            pred = (proba >= float(probe_kwargs["threshold"])).astype(int)
            probe_vals = {
                "probe_roc_auc": float(roc_auc_score(y_val, proba)),
                "probe_f1": float(f1_score(y_val, pred, zero_division=0)),
                "probe_precision": float(precision_score(y_val, pred, zero_division=0)),
                "probe_recall": float(recall_score(y_val, pred, zero_division=0)),
                "probe_accuracy": float(accuracy_score(y_val, pred)),
            }
            for key, val in probe_vals.items():
                diff = abs(val - float(row[key]))
                max_probe_diff = max(max_probe_diff, diff)
                if diff > 1e-8:
                    raise AssertionError(f"{key} tidak cocok ({cid}, seed {s}): {val} vs {row[key]}")
            if not _close(float(row["min_dim_std"]), float(Ztr.std(axis=0).min()), 1e-6):
                raise AssertionError(f"min_dim_std tidak cocok ({cid}, seed {s})")
            if not _close(float(row["effective_rank"]), effective_rank(Ztr), 1e-5):
                raise AssertionError(f"effective_rank tidak cocok ({cid}, seed {s})")
    check(max_sil_diff <= 1e-8 and max_dbi_diff <= 1e-8, f"Silhouette & DBI semua run cocok (selisih maks {max(max_sil_diff, max_dbi_diff):.2e})")
    check(max_inertia_diff <= 1e-5, f"inertia semua run cocok (selisih maks {max_inertia_diff:.2e})")
    check(max_probe_diff <= 1e-8, f"linear probe semua run cocok (selisih maks {max_probe_diff:.2e})")
    check((per_seed["min_dim_std"] > 1e-3).all(), "tidak ada dimensi embedding yang mati total (std > 1e-3)")
    check((per_seed["effective_rank"] > 2.0).all(), "effective rank > 2 (tidak collapse total)")
    print(f"  [INFO] min_dim_std terkecil={per_seed['min_dim_std'].min():.4f}; effective_rank rentang {per_seed['effective_rank'].min():.2f}-{per_seed['effective_rank'].max():.2f}")

    print("6) ARI pairwise & ringkasan")
    summary = pd.read_csv(tables_dir / "contrastive_summary.csv")
    check(len(summary) == 5 and list(summary["config_id"]) == ordered_ids, "urutan/isi contrastive_summary = 5 konfigurasi")
    for cid in ordered_ids:
        saved_tr = {s: labels_store[cid][s]["train"] for s in seeds}
        pairs = pd.read_csv(tables_dir / f"ari_pairs_{cid}.csv")
        mat = pd.read_csv(tables_dir / f"ari_pairwise_{cid}.csv", index_col=0)
        mat.index = mat.index.astype(str)
        mat.columns = mat.columns.astype(str)
        vals = []
        for a, b in combinations(seeds, 2):
            v = float(adjusted_rand_score(saved_tr[a], saved_tr[b]))
            vals.append(v)
            rowp = pairs[(pairs["seed_a"] == a) & (pairs["seed_b"] == b)].iloc[0]
            if abs(float(rowp["ari"]) - v) > 1e-9:
                raise AssertionError(f"ARI pair tidak cocok {cid} {a}-{b}")
            if abs(float(mat.loc[str(a), str(b)]) - v) > 1e-9:
                raise AssertionError(f"matriks ARI tidak cocok {cid} {a}-{b}")
        check(len(pairs) == 10, f"{cid}: 10 pasangan ARI lengkap")
        check(np.allclose(mat.to_numpy(), mat.to_numpy().T) and np.allclose(np.diag(mat.to_numpy()), 1.0), f"{cid}: matriks ARI simetris, diagonal 1")
        row = summary[summary["config_id"] == cid].iloc[0]
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1))
        if not (_close(mean_v, row["ari_mean"], 1e-9) and _close(std_v, row["ari_std"], 1e-9) and _close(min(vals), row["ari_min"], 1e-9) and _close(max(vals), row["ari_max"], 1e-9)):
            raise AssertionError(f"ringkasan ARI tidak cocok untuk {cid}")
        sub = per_seed[per_seed["config_id"] == cid]
        for mean_col, std_col, base_col in [
            ("silhouette_mean", "silhouette_std", "silhouette_train"),
            ("davies_bouldin_mean", "davies_bouldin_std", "davies_bouldin_train"),
            ("probe_roc_auc_mean", "probe_roc_auc_std", "probe_roc_auc"),
            ("probe_f1_mean", "probe_f1_std", "probe_f1"),
            ("effective_rank_mean", "effective_rank_std", "effective_rank"),
        ]:
            if not (_close(sub[base_col].mean(), row[mean_col], 1e-9) and _close(sub[base_col].std(ddof=1), row[std_col], 1e-9)):
                raise AssertionError(f"{mean_col}/{std_col} tidak cocok untuk {cid}")
        check(_close(mean_v, row["ari_mean"], 1e-9) and _close(std_v, row["ari_std"], 1e-9), f"{cid}: ringkasan ARI cocok ({mean_v:.4f} +/- {std_v:.4f})")
    check(True, "semua ringkasan metrik (mean/std) konsisten dengan per-seed")

    print("7) Tabel ablasi")
    ablation_p = pd.read_csv(tables_dir / "ablation_p.csv")
    ablation_tau = pd.read_csv(tables_dir / "ablation_tau.csv")
    check(len(ablation_p) == 3 and list(ablation_p["p"]) == [0.2, 0.4, 0.6], "ablation_p berisi p=0.2,0.4,0.6")
    check((ablation_p["tau"] == 0.2).all(), "ablation_p pada tau=0.2")
    check(len(ablation_tau) == 3 and list(ablation_tau["tau"]) == [0.1, 0.2, 0.5], "ablation_tau berisi tau=0.1,0.2,0.5")
    check((ablation_tau["p"] == 0.4).all(), "ablation_tau pada p=0.4")
    merged = summary.set_index("config_id")
    for df, name in [(ablation_p, "ablation_p"), (ablation_tau, "ablation_tau")]:
        for r in df.itertuples(index=False):
            base = merged.loc[r.config_id]
            for col in ["silhouette_mean", "davies_bouldin_mean", "ari_mean", "probe_roc_auc_mean", "probe_f1_mean"]:
                if not _close(getattr(r, col), base[col], 1e-9):
                    raise AssertionError(f"{name} nilai {col} tidak cocok untuk {r.config_id}")
    check(True, "nilai tabel ablasi cocok dengan ringkasan")

    print("8) Perbandingan baseline & acceptance")
    phase2_summary = pd.read_csv(phase2_reports_dir / "tables" / "baseline_summary.csv")
    phase2_summary["method_id"] = phase2_summary["method_id"].astype(str)
    comparison = pd.read_csv(tables_dir / "baseline_vs_m1.csv")
    check(len(comparison) == 8, "baseline_vs_m1 berisi 3 baseline + 5 konfigurasi M1")
    check(list(comparison["method_id"]) == ["B1", "B2", "B3"] + ordered_ids, "urutan method_id pada tabel komparasi benar")
    for mid in ["B1", "B2", "B3"]:
        row = comparison[comparison["method_id"] == mid].iloc[0]
        base = phase2_summary[phase2_summary["method_id"] == mid].iloc[0]
        for col in ["silhouette_mean", "silhouette_std", "davies_bouldin_mean", "davies_bouldin_std", "ari_mean", "ari_std", "probe_roc_auc_mean", "probe_roc_auc_std", "probe_f1_mean", "probe_f1_std"]:
            if not (_close(row[col], base[col], 1e-9) or (np.isnan(float(row[col])) and np.isnan(float(base[col])))):
                raise AssertionError(f"nilai baseline {mid} kolom {col} tidak cocok dengan Fase 2")
    check(True, "baris baseline di tabel komparasi cocok dengan Fase 2")
    for cid in ordered_ids:
        row = comparison[comparison["method_id"] == cid].iloc[0]
        base = merged.loc[cid]
        for col in ["silhouette_mean", "silhouette_std", "davies_bouldin_mean", "ari_mean", "ari_std", "probe_roc_auc_mean", "probe_roc_auc_std", "probe_f1_mean", "probe_f1_std"]:
            if not _close(row[col], base[col], 1e-9):
                raise AssertionError(f"nilai M1 {cid} kolom {col} tidak cocok dengan ringkasan")
    check(True, "baris M1 di tabel komparasi cocok dengan ringkasan")

    base2 = phase2_summary.set_index("method_id")
    b1_auc, b1_f1, b1_ari = float(base2.loc["B1", "probe_roc_auc_mean"]), float(base2.loc["B1", "probe_f1_mean"]), float(base2.loc["B1", "ari_mean"])
    b2_auc, b2_f1, b2_ari = float(base2.loc["B2", "probe_roc_auc_mean"]), float(base2.loc["B2", "probe_f1_mean"]), float(base2.loc["B2", "ari_mean"])
    acc = pd.read_csv(tables_dir / "acceptance_summary.csv")
    check(len(acc) == 5, "acceptance_summary berisi 5 konfigurasi")
    passed = []
    passed_both = []
    for cid in ordered_ids:
        r = acc[acc["config_id"] == cid].iloc[0]
        srow = merged.loc[cid]
        sub = per_seed[per_seed["config_id"] == cid]
        auc, f1, ari = float(srow["probe_roc_auc_mean"]), float(srow["probe_f1_mean"]), float(srow["ari_mean"])
        exp_flags = {
            "roc_auc_gt_B1": auc > b1_auc,
            "roc_auc_gt_B2": auc > b2_auc,
            "f1_gt_B1": f1 > b1_f1,
            "f1_gt_B2": f1 > b2_f1,
            "downstream_any_beats_b1_b2": (auc > b1_auc and auc > b2_auc) or (f1 > b1_f1 and f1 > b2_f1),
            "downstream_both_beats_b1_b2": (auc > b1_auc and auc > b2_auc and f1 > b1_f1 and f1 > b2_f1),
            "stability_beats_b1_b2": ari > max(b1_ari, b2_ari),
        }
        exp_flags["acceptance_pass"] = exp_flags["downstream_any_beats_b1_b2"] or exp_flags["stability_beats_b1_b2"]
        for key, val in exp_flags.items():
            if bool(r[key]) != bool(val):
                raise AssertionError(f"flag {key} salah untuk {cid}: {r[key]} vs {val}")
        if not (_close(float(r["delta_roc_auc_vs_B1"]), auc - b1_auc, 1e-9) and _close(float(r["delta_f1_vs_B1"]), f1 - b1_f1, 1e-9) and _close(float(r["delta_ari_vs_B2"]), ari - b2_ari, 1e-9)):
            raise AssertionError(f"delta acceptance salah untuk {cid}")
        if int(r["n_seeds_auc_gt_B1"]) != int((sub["probe_roc_auc"].to_numpy() > b1_auc).sum()):
            raise AssertionError(f"n_seeds_auc_gt_B1 salah untuk {cid}")
        if int(r["n_seeds_f1_gt_B1"]) != int((sub["probe_f1"].to_numpy() > b1_f1).sum()):
            raise AssertionError(f"n_seeds_f1_gt_B1 salah untuk {cid}")
        if int(r["n_seeds_auc_gt_B2"]) != int((sub["probe_roc_auc"].to_numpy() > b2_auc).sum()):
            raise AssertionError(f"n_seeds_auc_gt_B2 salah untuk {cid}")
        if int(r["n_seeds_f1_gt_B2"]) != int((sub["probe_f1"].to_numpy() > b2_f1).sum()):
            raise AssertionError(f"n_seeds_f1_gt_B2 salah untuk {cid}")
        if exp_flags["acceptance_pass"]:
            passed.append(cid)
        if exp_flags["downstream_both_beats_b1_b2"]:
            passed_both.append(cid)
    check(True, "semua flag, delta, dan hitungan seed pada acceptance_summary benar")
    acc_meta = meta["acceptance"]
    check(acc_meta["passed_configs"] == passed, f"metadata passed_configs = {passed}")
    check(acc_meta["downstream_both_passed_configs"] == passed_both, f"metadata lulus ketat = {passed_both}")
    check(bool(acc_meta["any_config_passed"]) == bool(passed), "metadata any_config_passed konsisten")
    check(bool(acc_meta["main_config_passed"]) == ("M1_p04_t02" in passed), "metadata main_config_passed konsisten")
    check(bool(acc_meta["main_config_downstream_both"]) == ("M1_p04_t02" in passed_both), "metadata main_config_downstream_both konsisten")
    best_auc = str(summary.loc[summary["probe_roc_auc_mean"].idxmax(), "config_id"])
    best_f1 = str(summary.loc[summary["probe_f1_mean"].idxmax(), "config_id"])
    best_ari = str(summary.loc[summary["ari_mean"].idxmax(), "config_id"])
    best_sil = str(summary.loc[summary["silhouette_mean"].idxmax(), "config_id"])
    check(
        acc_meta["best_by_roc_auc"] == best_auc and acc_meta["best_by_f1"] == best_f1 and acc_meta["best_by_ari"] == best_ari and acc_meta["best_by_silhouette"] == best_sil,
        "metadata best_by_* konsisten",
    )
    print(f"  [INFO] acceptance: passed={passed}; strict={passed_both}; main_passed={meta['acceptance']['main_config_passed']}")

    print("9) Profil klaster (median/IQR, churn Train vs Val)")
    profiles = pd.read_csv(tables_dir / "cluster_profiles.csv")
    check(len(profiles) == 25, "cluster_profiles berisi 5 konfigurasi x 5 klaster")
    split_train_raw = pd.read_csv(processed_dir / "splits" / "train.csv")
    split_val_raw = pd.read_csv(processed_dir / "splits" / "val.csv")
    target_col = cfg["data"]["target"]
    for cid in ordered_ids:
        sub = profiles[profiles["config_id"] == cid]
        ltr = labels_store[cid][seed_ref]["train"]
        lva = labels_store[cid][seed_ref]["val"]
        if sorted(sub["kmeans_cluster"].tolist()) != list(range(k_main)):
            raise AssertionError(f"klaster tidak lengkap untuk {cid}")
        for c in range(k_main):
            row = sub[sub["kmeans_cluster"] == c].iloc[0]
            t = split_train_raw[ltr == c]
            v = split_val_raw[lva == c]
            if int(row["n_train"]) != len(t) or int(row["n_val"]) != len(v):
                raise AssertionError(f"ukuran klaster salah {cid} klaster {c}")
            if not _close(row["churn_rate_train_pct"], t[target_col].mean() * 100.0, 1e-8) or not _close(row["churn_rate_val_pct"], v[target_col].mean() * 100.0, 1e-8):
                raise AssertionError(f"churn rate klaster salah {cid} klaster {c}")
            for col in ["Age", "Balance", "CreditScore", "Tenure", "EstimatedSalary"]:
                q1, med, q3 = v[col].quantile(0.25), v[col].median(), v[col].quantile(0.75)
                if not (_close(row[f"q1_{col}"], q1, 1e-6) and _close(row[f"median_{col}"], med, 1e-6) and _close(row[f"q3_{col}"], q3, 1e-6) and _close(row[f"iqr_{col}"], q3 - q1, 1e-6)):
                    raise AssertionError(f"median/IQR {col} salah {cid} klaster {c}")
                if not (q1 <= med <= q3):
                    raise AssertionError(f"urutan q1<=median<=q3 salah {cid} klaster {c}")
            if not _close(row["share_Germany_pct"], (v["Geography"] == "Germany").mean() * 100.0, 1e-8):
                raise AssertionError(f"share Germany salah {cid} klaster {c}")
            if not _close(row["mean_NumOfProducts"], v["NumOfProducts"].mean(), 1e-8):
                raise AssertionError(f"mean NumOfProducts salah {cid} klaster {c}")
        if list(sub.sort_values("risk_order")["churn_rate_val_pct"]) != sorted(sub["churn_rate_val_pct"].tolist()):
            raise AssertionError(f"urutan risiko tidak menaik untuk {cid}")
        srow = merged.loc[cid]
        if not _close(float(sub["churn_rate_val_pct"].max() - sub["churn_rate_val_pct"].min()), srow["val_churn_rate_gap_pct"], 1e-9):
            raise AssertionError(f"gap churn ringkasan tidak cocok dengan profil untuk {cid}")
    check(True, "profil 5 konfigurasi cocok dengan data Validation (n, churn, median/IQR, share)")

    print("10) Sensitivitas k konfigurasi utama")
    k_sens = pd.read_csv(tables_dir / "k_sensitivity_main.csv")
    check(list(k_sens["k"]) == k_candidates and k_candidates == [2, 3, 4, 5, 6, 7, 8], "k_sensitivity_main mencakup k=2..8")
    main_tr = {s: emb_store["M1_p04_t02"][s][0] for s in seeds}
    for r in k_sens.itertuples(index=False):
        km_ref = fit_kmeans(main_tr[seed_ref], k=int(r.k), seed=seed_ref, **km_kwargs)
        sil = float(silhouette_score(main_tr[seed_ref], km_ref.labels_))
        dbi = float(davies_bouldin_score(main_tr[seed_ref], km_ref.labels_))
        if not (_close(sil, r.silhouette_train, 1e-8) and _close(dbi, r.davies_bouldin_train, 1e-8)):
            raise AssertionError(f"metrik k={r.k} tidak cocok")
        labs = {s: fit_kmeans(main_tr[s], k=int(r.k), seed=s, **km_kwargs).labels_ for s in seeds}
        vals = [float(adjusted_rand_score(labs[a], labs[b])) for a, b in combinations(seeds, 2)]
        if not (_close(np.mean(vals), r.ari_mean, 1e-9) and _close(np.std(vals, ddof=1), r.ari_std, 1e-9)):
            raise AssertionError(f"ARI k={r.k} tidak cocok")
    row_k5 = k_sens[k_sens["k"] == k_main].iloc[0]
    row_ref = per_seed[(per_seed["config_id"] == "M1_p04_t02") & (per_seed["seed"] == seed_ref)].iloc[0]
    check(_close(row_k5["silhouette_train"], row_ref["silhouette_train"], 1e-8) and _close(row_k5["davies_bouldin_train"], row_ref["davies_bouldin_train"], 1e-8), "baris k=5 cocok dengan metrik seed referensi")
    check(_close(row_k5["ari_mean"], merged.loc["M1_p04_t02", "ari_mean"], 1e-9), "ARI k=5 cocok dengan ringkasan utama")
    check(True, "seluruh baris sensitivitas k konfigurasi utama cocok")

    print("11) Gambar, laporan, dan notebook")
    expected_figures = [
        "01_training_loss_curves.png",
        "02_ablation_p.png",
        "03_ablation_tau.png",
        "04_baseline_vs_m1.png",
        "05_embedding_health.png",
        "06_cluster_profiles.png",
        "07_k_sensitivity_main.png",
        "08_probe_roc_curves.png",
        "09_ari_pairwise_heatmaps.png",
    ]
    for fig_name in expected_figures:
        p = figures_dir / fig_name
        if not p.exists():
            raise AssertionError(f"gambar hilang: {fig_name}")
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            w, h = im.size
        if w < 500 or h < 300:
            raise AssertionError(f"gambar terlalu kecil: {fig_name} {w}x{h}")
        print(f"  [OK] gambar valid: {fig_name} ({w}x{h})")

    report_path = reports_dir / "phase3_report.md"
    check(report_path.exists(), "laporan naratif Fase 3 tersedia")
    report_text = report_path.read_text(encoding="utf-8")
    for fig_name in expected_figures:
        check(f"figures/{fig_name}" in report_text, f"laporan merujuk {fig_name}")
    check("Test" in report_text and ("tidak" in report_text.lower()), "laporan menyatakan Test tidak dipakai")
    for token in ("Acceptance", "Failure Modes", "SCARF", "NT-Xent"):
        check(token.lower() in report_text.lower(), f"laporan memuat bagian {token}")
    for cid in ordered_ids:
        check(cid in report_text, f"laporan menyebut konfigurasi {cid}")

    nb_path = ROOT / "notebooks" / "03_contrastive_phase3.ipynb"
    check(nb_path.exists(), "notebook Fase 3 tersedia")
    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    check(len(code_cells) >= 11, f"notebook memiliki >= 11 sel kode ({len(code_cells)})")
    nb_source = "\n".join(c.source for c in nb.cells)
    check("@@" not in nb_source, "tidak ada placeholder narasi yang tertinggal di notebook")
    for c in code_cells:
        if c.outputs == []:
            raise AssertionError("ada sel kode notebook tanpa output")
        for o in c.outputs:
            if o.output_type == "error":
                raise AssertionError(f"sel notebook error: {o.ename}: {o.evalue}")
    executable_lines = [line.split("#", 1)[0] for c in code_cells for line in c.source.splitlines()]
    check(not any("X_test" in line or "y_test" in line for line in executable_lines), "tidak ada kode notebook yang memuat X_test/y_test")
    nb_out = "\n".join(
        o.get("text", "")
        for c in code_cells
        for o in c.get("outputs", [])
        if o.output_type == "stream"
    )
    check("Test set dipakai di Fase 3? False" in nb_out, "output notebook menyatakan Test tidak dipakai")
    check("memuat ulang & mereproduksi embedding Train/Val: OK" in nb_out, "output notebook memverifikasi reproduksi embedding model")
    check("Konfigurasi yang lulus" in nb_out, "output notebook menampilkan status acceptance")
    check("Silhouette, DBI, ARI" in nb_source or "SCARF" in nb_source, "notebook memuat penjelasan metode")

    print("\nSEMUA VALIDASI FASE 3 LULUS.")


if __name__ == "__main__":
    main()
