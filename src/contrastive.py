"""M1: Contrastive Tabular Encoder dengan augmentasi SCARF dan loss NT-Xent.

Komponen utama sesuai PRD:
- **SCARF-style corruption** (p in {0.2, 0.4, 0.6}): mengganti sebagian *fitur asli*
  dengan nilai dari distribusi marginal fitur yang sama pada batch Training.
  Untuk fitur kategorikal, penggantian dilakukan pada **level kelompok one-hot**
  (bukan per dummy) agar vektor hasil augmentasi tetap valid dan semantik.
- **Encoder** MLP 3 lapisan (`256 -> 128 -> 64`, LayerNorm, SiLU, Dropout) yang
  menghasilkan representasi h (64D).
- **Projection head** MLP 2 lapisan (`64 -> 64 -> 32`, ReLU) yang hanya dipakai
  saat menghitung loss NT-Xent.
- **NT-Xent / InfoNCE** dengan temperature tau in {0.1, 0.2, 0.5}.

Seluruh pelatihan self-supervised hanya memakai X_train (tanpa label).
"""

from __future__ import annotations

import random
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

GroupIndices = Sequence[Sequence[int]]


# ---------------------------------------------------------------------------
# Fitur & SCARF
# ---------------------------------------------------------------------------
def build_feature_groups(
    feature_names: Sequence[str],
    numerical_features: Sequence[str],
    categorical_features: Sequence[str],
) -> list[dict[str, Any]]:
    """Bangun grup fitur asli -> indeks kolom pada matriks terproses 18D.

    Setiap fitur numerik menjadi satu grup (1 kolom). Setiap fitur kategorikal
    menjadi satu grup berisi semua kolom one-hot miliknya. Fungsi memastikan
    grup mempartisi seluruh kolom tepat satu kali.
    """
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    groups: list[dict[str, Any]] = []
    for feature in numerical_features:
        if feature not in name_to_idx:
            raise ValueError(f"Fitur numerik {feature!r} tidak ada di feature_names.")
        groups.append({"name": feature, "kind": "numeric", "indices": [int(name_to_idx[feature])]})
    for feature in categorical_features:
        prefix = f"{feature}_"
        indices = [i for i, name in enumerate(feature_names) if name.startswith(prefix)]
        if not indices:
            raise ValueError(f"Kolom one-hot untuk {feature!r} tidak ditemukan.")
        groups.append({"name": feature, "kind": "categorical", "indices": [int(i) for i in indices]})
    covered = sorted(i for g in groups for i in g["indices"])
    if covered != list(range(len(feature_names))):
        raise ValueError("Grup fitur tidak mempartisi seluruh kolom feature_names.")
    return groups


def group_index_lists(groups: Sequence[dict[str, Any]]) -> list[list[int]]:
    """Ambil daftar indeks kolom per grup untuk augmentasi SCARF."""
    return [list(g["indices"]) for g in groups]


def validate_onehot_groups(
    X: np.ndarray | torch.Tensor,
    groups: Sequence[dict[str, Any]],
    tol: float = 1e-4,
) -> bool:
    """True bila setiap grup kategorikal berisi vektor one-hot valid (0/1, jumlah 1)."""
    arr = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
    for g in groups:
        if g["kind"] != "categorical":
            continue
        block = arr[:, g["indices"]]
        binary = np.all((np.abs(block) < tol) | (np.abs(block - 1.0) < tol))
        sums_ok = np.allclose(block.sum(axis=1), 1.0, atol=tol)
        if not (binary and sums_ok):
            return False
    return True


def scarf_augment(
    X: torch.Tensor,
    p: float,
    groups: GroupIndices,
    generator: torch.Generator,
    return_mask: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Buat satu view terkorupsi SCARF untuk setiap baris pada batch X.

    Untuk setiap sampel dan setiap *fitur asli* (grup), dengan probabilitas p
    fitur tersebut diganti dengan nilai milik baris donor acak pada batch yang
    sama (mengaproksimasi distribusi marginal fitur pada batch Training).
    Untuk fitur kategorikal, seluruh blok one-hot disalin dari baris donor
    sehingga tetap valid.

    Returns:
        view (B, D) atau (view, mask (B, F) bool) bila return_mask=True.
    """
    if not 0.0 <= float(p) <= 1.0:
        raise ValueError(f"p harus di [0, 1], didapat {p}.")
    if X.ndim != 2:
        raise ValueError("X harus berdimensi 2 (batch, fitur).")
    batch_size = X.shape[0]
    n_groups = len(groups)
    if batch_size == 0 or n_groups == 0:
        raise ValueError("Batch dan daftar grup harus tidak kosong.")

    if p <= 0.0:
        mask = torch.zeros((batch_size, n_groups), dtype=torch.bool, device=X.device)
    elif p >= 1.0:
        mask = torch.ones((batch_size, n_groups), dtype=torch.bool, device=X.device)
    else:
        probs = torch.full((batch_size, n_groups), float(p), dtype=X.dtype, device=X.device)
        mask = torch.bernoulli(probs, generator=generator).bool()

    donor = torch.randint(0, batch_size, (batch_size, n_groups), generator=generator, device=X.device)
    view = X.clone()
    for f, group in enumerate(groups):
        selected = mask[:, f]
        rows = selected.nonzero(as_tuple=False).squeeze(1)
        if rows.numel() == 0:
            continue
        idx = torch.as_tensor(list(group), dtype=torch.long, device=X.device)
        donors = donor[rows, f]
        view[rows.unsqueeze(1), idx.unsqueeze(0)] = X[donors.unsqueeze(1), idx.unsqueeze(0)]

    if return_mask:
        return view, mask
    return view


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def _make_activation(name: str) -> nn.Module:
    key = str(name).lower()
    if key == "silu":
        return nn.SiLU()
    if key == "relu":
        return nn.ReLU()
    raise ValueError(f"Aktivasi tidak dikenal: {name!r}")


def _make_norm(name: str, dim: int) -> nn.Module:
    key = str(name).lower()
    if key == "layernorm":
        return nn.LayerNorm(dim)
    if key == "batchnorm":
        return nn.BatchNorm1d(dim)
    raise ValueError(f"Normalisasi tidak dikenal: {name!r}")


class ContrastiveEncoder(nn.Module):
    """Encoder MLP + projection head untuk NT-Xent.

    Attributes:
        representation_dim: dimensi h = encoder(x) yang dipakai untuk clustering/probe.
        projection_dim: dimensi z = projector(h) yang hanya dipakai untuk loss.
    """

    def __init__(
        self,
        input_dim: int = 18,
        hidden_dims: Sequence[int] = (256, 128, 64),
        projection_hidden_dims: Sequence[int] = (64,),
        projection_dim: int = 32,
        norm: str = "layernorm",
        activation: str = "silu",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims tidak boleh kosong.")
        hidden_dims = tuple(int(h) for h in hidden_dims)
        projection_hidden_dims = tuple(int(h) for h in projection_hidden_dims)
        self.input_dim = int(input_dim)
        self.hidden_dims = hidden_dims
        self.representation_dim = hidden_dims[-1]
        self.projection_dim = int(projection_dim)
        self.norm = str(norm)
        self.activation = str(activation)
        self.dropout = float(dropout)

        enc_layers: list[nn.Module] = []
        prev = self.input_dim
        for hidden in hidden_dims:
            enc_layers.extend(
                [
                    nn.Linear(prev, hidden),
                    _make_norm(norm, hidden),
                    _make_activation(activation),
                    nn.Dropout(self.dropout),
                ]
            )
            prev = hidden
        self.encoder = nn.Sequential(*enc_layers)

        proj_layers: list[nn.Module] = []
        prev = self.representation_dim
        for hidden in projection_hidden_dims:
            proj_layers.extend([nn.Linear(prev, hidden), nn.ReLU()])
            prev = hidden
        proj_layers.append(nn.Linear(prev, self.projection_dim))
        self.projector = nn.Sequential(*proj_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        return self.projector(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(x)
        z = self.project(h)
        return h, z


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def parameter_breakdown(model: ContrastiveEncoder) -> dict[str, int]:
    return {
        "encoder": int(sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)),
        "projection": int(sum(p.numel() for p in model.projector.parameters() if p.requires_grad)),
        "total": count_parameters(model),
    }


# ---------------------------------------------------------------------------
# Loss & training
# ---------------------------------------------------------------------------
def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """NT-Xent simetris untuk sepasang view (z1, z2) berukuran (B, d)."""
    if z1.shape != z2.shape:
        raise ValueError("z1 dan z2 harus berukuran sama.")
    if float(temperature) <= 0.0:
        raise ValueError("temperature harus > 0.")
    B = z1.shape[0]
    z = torch.cat([F.normalize(z1, dim=1), F.normalize(z2, dim=1)], dim=0)
    N = 2 * B
    logits = (z @ z.t()) / float(temperature)
    diag = torch.eye(N, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(diag, float("-inf"))
    labels = torch.cat(
        [
            torch.arange(B, N, device=z.device),
            torch.arange(0, B, device=z.device),
        ]
    )
    return F.cross_entropy(logits, labels)


def _seed_everything(seed: int, torch_threads: int = 1) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.set_num_threads(max(1, int(torch_threads)))
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:  # pragma: no cover - kompatibilitas versi torch
        pass


def train_contrastive_encoder(
    X_train: np.ndarray,
    groups: Sequence[dict[str, Any]],
    encoder_cfg: dict[str, Any],
    seed: int,
    p: float,
    tau: float,
    device: str = "cpu",
) -> tuple[ContrastiveEncoder, pd.DataFrame, dict[str, Any]]:
    """Latih encoder contrastive pada X_train saja (tanpa label maupun val).

    Setiap epoch: permutasi Train, ambil batch, buat dua view SCARF independen,
    hitung NT-Xent pada projection head, update AdamW + cosine annealing.
    """
    started = time.perf_counter()
    _seed_everything(int(seed), int(encoder_cfg.get("torch_threads", 1)))
    torch_device = torch.device(device)

    X = torch.from_numpy(np.asarray(X_train, dtype=np.float32)).to(torch_device)
    if X.ndim != 2:
        raise ValueError("X_train harus berdimensi 2.")
    n_rows, input_dim = X.shape
    group_indices = group_index_lists(groups)

    hidden_dims = [int(h) for h in encoder_cfg["hidden_dims"]]
    projection_hidden_dims = [int(h) for h in encoder_cfg.get("projection_hidden_dims", [64])]
    projection_dim = int(encoder_cfg.get("projection_dim", 32))
    norm = str(encoder_cfg.get("norm", "layernorm"))
    activation = str(encoder_cfg.get("activation", "silu"))
    dropout = float(encoder_cfg.get("dropout", 0.1))

    model = ContrastiveEncoder(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        projection_hidden_dims=projection_hidden_dims,
        projection_dim=projection_dim,
        norm=norm,
        activation=activation,
        dropout=dropout,
    ).to(torch_device)
    param_counts = parameter_breakdown(model)

    epochs = int(encoder_cfg["epochs"])
    batch_size = int(encoder_cfg["batch_size"])
    lr = float(encoder_cfg["learning_rate"])
    weight_decay = float(encoder_cfg["weight_decay"])
    min_lr = float(encoder_cfg.get("min_learning_rate", 1e-5))
    if batch_size < 2:
        raise ValueError("batch_size >= 2 diperlukan untuk NT-Xent (negatif).")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    data_generator = torch.Generator(device="cpu").manual_seed(int(seed) * 1000 + 42)

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_rows, generator=data_generator).to(torch_device)
        loss_sum = 0.0
        rows_seen = 0
        for start in range(0, n_rows, batch_size):
            batch = X[perm[start : start + batch_size]]
            if batch.shape[0] < 2:
                continue
            view1 = scarf_augment(batch, float(p), group_indices, data_generator)
            view2 = scarf_augment(batch, float(p), group_indices, data_generator)
            # Satu forward untuk kedua view (2B baris); LayerNorm per sampel.
            z = model.project(model.encode(torch.cat([view1, view2], dim=0)))
            z1, z2 = z[: batch.shape[0]], z[batch.shape[0] :]
            loss = nt_xent_loss(z1, z2, float(tau))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * batch.shape[0]
            rows_seen += batch.shape[0]
        scheduler.step()
        epoch_loss = loss_sum / max(1, rows_seen)
        if not np.isfinite(epoch_loss):
            raise FloatingPointError(f"Loss tidak finite pada seed {seed}, epoch {epoch}.")
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(epoch_loss),
                "learning_rate": float(scheduler.get_last_lr()[0]),
            }
        )

    model.eval()
    history_df = pd.DataFrame(history)
    duration = time.perf_counter() - started
    info: dict[str, Any] = {
        "seed": int(seed),
        "p": float(p),
        "tau": float(tau),
        "input_dim": int(input_dim),
        "hidden_dims": hidden_dims,
        "projection_hidden_dims": projection_hidden_dims,
        "projection_dim": projection_dim,
        "representation_dim": int(model.representation_dim),
        "norm": norm,
        "activation": activation,
        "dropout": dropout,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "min_learning_rate": min_lr,
        "torch_threads": int(encoder_cfg.get("torch_threads", 1)),
        "n_params": int(param_counts["total"]),
        "encoder_params": int(param_counts["encoder"]),
        "projection_params": int(param_counts["projection"]),
        "initial_loss": float(history_df["train_loss"].iloc[0]),
        "final_loss": float(history_df["train_loss"].iloc[-1]),
        "min_loss": float(history_df["train_loss"].min()),
        "final_learning_rate": float(history_df["learning_rate"].iloc[-1]),
        "duration_seconds": float(duration),
    }
    return model, history_df, info


def encode_representation(
    model: ContrastiveEncoder,
    X: np.ndarray,
    batch_size: int = 2048,
) -> np.ndarray:
    """Ambil representasi h = encoder(x) (bukan output projection head)."""
    model.eval()
    X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_tensor), batch_size):
            h = model.encode(X_tensor[start : start + batch_size])
            chunks.append(h.cpu().numpy().astype(np.float32))
    if not chunks:
        return np.empty((0, model.representation_dim), dtype=np.float32)
    return np.concatenate(chunks, axis=0)
