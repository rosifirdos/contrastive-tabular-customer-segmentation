"""Baseline B3: Autoencoder tabular (MSE) dengan PyTorch.

Encoder dan decoder simetris: input -> hidden_dims -> latent_dim -> hidden_dims -> input.
Tidak ada label yang digunakan selama pelatihan; X_val hanya dipakai untuk
early stopping berdasarkan reconstruction loss (tanpa label).
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class TabularAutoencoder(nn.Module):
    """MLP autoencoder simetris untuk fitur tabular terproses."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] | list[int] = (64, 32), latent_dim: int = 8):
        super().__init__()
        hidden_dims = tuple(int(h) for h in hidden_dims)
        self.input_dim = int(input_dim)
        self.hidden_dims = hidden_dims
        self.latent_dim = int(latent_dim)

        encoder_layers: list[nn.Module] = []
        prev = self.input_dim
        for hidden in hidden_dims:
            encoder_layers.extend([nn.Linear(prev, hidden), nn.ReLU()])
            prev = hidden
        encoder_layers.append(nn.Linear(prev, self.latent_dim))

        decoder_layers: list[nn.Module] = []
        prev = self.latent_dim
        for hidden in reversed(hidden_dims):
            decoder_layers.extend([nn.Linear(prev, hidden), nn.ReLU()])
            prev = hidden
        decoder_layers.append(nn.Linear(prev, self.input_dim))

        self.encoder = nn.Sequential(*encoder_layers)
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _seed_everything(seed: int, torch_threads: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(torch_threads)))
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:  # pragma: no cover - hanya untuk kompatibilitas versi torch
        pass


def _mse_loss(model: nn.Module, X: torch.Tensor, batch_size: int = 1024) -> float:
    """MSE per elemen pada seluruh dataset (mode eval, tanpa grad)."""
    model.eval()
    total_loss = 0.0
    total_rows = 0
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = X[start : start + batch_size]
            recon = model.decode(model.encode(xb))
            loss = torch.mean((recon - xb) ** 2, dim=1)  # MSE per baris
            total_loss += float(loss.sum().item())
            total_rows += len(xb)
    return total_loss / max(1, total_rows)


def train_autoencoder(
    X_train: np.ndarray,
    X_val: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
    device: str = "cpu",
) -> tuple[TabularAutoencoder, pd.DataFrame, dict[str, Any]]:
    """Latih autoencoder dengan Adam + early stopping pada X_val (tanpa label)."""
    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    _seed_everything(int(seed), int(cfg.get("torch_threads", 1)))
    torch_device = torch.device(device)

    Xtr = torch.from_numpy(X_train).to(torch_device)
    Xva = torch.from_numpy(X_val).to(torch_device)

    model = TabularAutoencoder(
        input_dim=X_train.shape[1],
        hidden_dims=cfg["hidden_dims"],
        latent_dim=cfg["latent_dim"],
    ).to(torch_device)

    generator = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(
        TensorDataset(Xtr),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    epochs = int(cfg["epochs"])
    patience_max = int(cfg["early_stopping_patience"])
    min_delta = float(cfg["early_stopping_min_delta"])

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    patience = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_sum = 0.0
        running_rows = 0
        for (xb,) in loader:
            optimizer.zero_grad(set_to_none=True)
            recon, _ = model(xb)
            loss = torch.mean((recon - xb) ** 2)
            loss.backward()
            optimizer.step()
            running_sum += float(loss.item()) * len(xb)
            running_rows += len(xb)

        train_mse = running_sum / max(1, running_rows)
        val_mse = _mse_loss(model, Xva)
        if not np.isfinite(train_mse) or not np.isfinite(val_mse):
            raise FloatingPointError(f"Loss tidak finite pada seed {seed}, epoch {epoch}.")
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse})

        if val_mse < best_val - min_delta:
            best_val = val_mse
            best_epoch = epoch
            best_state = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= patience_max:
                break

    if best_state is None:
        raise RuntimeError("Tidak ada state autoencoder yang tersimpan.")
    model.load_state_dict(best_state)
    model.eval()

    history_df = pd.DataFrame(history)
    best_row = history_df.loc[history_df["epoch"] == best_epoch].iloc[0]
    info = {
        "seed": int(seed),
        "input_dim": int(X_train.shape[1]),
        "hidden_dims": [int(h) for h in cfg["hidden_dims"]],
        "latent_dim": int(cfg["latent_dim"]),
        "n_params": count_parameters(model),
        "epochs_max": epochs,
        "epochs_run": int(len(history_df)),
        "best_epoch": int(best_epoch),
        "best_val_mse": float(best_val),
        "train_mse_at_best_epoch": float(best_row["train_mse"]),
        "val_mse_after_restore": float(_mse_loss(model, Xva)),
        "batch_size": int(cfg["batch_size"]),
        "learning_rate": float(cfg["learning_rate"]),
        "weight_decay": float(cfg["weight_decay"]),
        "patience": patience_max,
    }
    return model, history_df, info


def encode_latent(model: TabularAutoencoder, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Ambil representasi bottleneck (latent) dalam mode eval, tanpa grad."""
    model.eval()
    X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X_tensor), batch_size):
            z = model.encode(X_tensor[start : start + batch_size])
            chunks.append(z.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, model.latent_dim), dtype=np.float32)


def reconstruction_mse_per_feature(
    model: TabularAutoencoder, X: np.ndarray, batch_size: int = 1024
) -> np.ndarray:
    """MSE rekonstruksi per fitur (rata-rata seluruh baris)."""
    model.eval()
    X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
    n_features = X_tensor.shape[1]
    squared_sum = torch.zeros(n_features, dtype=torch.float64)
    total_rows = 0
    with torch.no_grad():
        for start in range(0, len(X_tensor), batch_size):
            xb = X_tensor[start : start + batch_size]
            recon = model.decode(model.encode(xb))
            squared_sum += torch.sum((recon - xb).double() ** 2, dim=0).cpu()
            total_rows += len(xb)
    return (squared_sum.numpy() / max(1, total_rows)).astype(np.float64)
