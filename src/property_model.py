"""PyTorch models and utilities for latent property prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class LatentPropertyDataset(Dataset):
    """Dataset of latent vectors and scalar molecular property targets."""

    def __init__(self, latents: np.ndarray, targets: np.ndarray) -> None:
        """Create a latent-property dataset.

        Args:
            latents: Array with shape ``[n_samples, latent_dim]``.
            targets: Array with shape ``[n_samples]`` or ``[n_samples, 1]``.

        Raises:
            ValueError: If shapes are incompatible.
        """
        latents_array = np.asarray(latents, dtype=np.float32)
        targets_array = np.asarray(targets, dtype=np.float32)

        if latents_array.ndim != 2:
            raise ValueError(f"latents must be a 2D array, got shape {latents_array.shape}")
        if targets_array.ndim == 1:
            targets_array = targets_array.reshape(-1, 1)
        elif targets_array.ndim != 2 or targets_array.shape[1] != 1:
            raise ValueError(
                "targets must be a 1D array or a 2D array with shape [n_samples, 1], "
                f"got shape {targets_array.shape}"
            )
        if latents_array.shape[0] != targets_array.shape[0]:
            raise ValueError(
                "latents and targets must contain the same number of samples; "
                f"got {latents_array.shape[0]} and {targets_array.shape[0]}"
            )

        self.latents = torch.as_tensor(latents_array, dtype=torch.float32)
        self.targets = torch.as_tensor(targets_array, dtype=torch.float32)

    def __len__(self) -> int:
        """Return the number of samples."""
        return int(self.latents.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one latent vector and target tensor."""
        return self.latents[index], self.targets[index]


class PropertyMLP(nn.Module):
    """MLP regressor from molecular latent vectors to objective scores."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
    ) -> None:
        """Build an MLP regression model.

        Args:
            latent_dim: Input latent dimension.
            hidden_dims: Hidden layer widths.
            dropout: Dropout probability after each ReLU.

        Raises:
            ValueError: If dimensions or dropout are invalid.
        """
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim must be a positive integer")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        hidden_dims = hidden_dims if hidden_dims is not None else [256, 128]
        if any(dim <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers")

        self.latent_dim = int(latent_dim)
        self.hidden_dims = [int(dim) for dim in hidden_dims]
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        input_dim = self.latent_dim
        for hidden_dim in self.hidden_dims:
            layers.extend(
                [
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                ]
            )
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Predict scalar objective scores from latent vectors."""
        if z.ndim != 2:
            raise ValueError(f"Expected input tensor with shape [batch, latent_dim], got {z.shape}")
        if z.shape[1] != self.latent_dim:
            raise ValueError(f"Expected latent_dim {self.latent_dim}, got {z.shape[1]}")
        return self.network(z.float())


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: str | torch.device,
) -> float:
    """Train a model for one epoch and return mean loss."""
    torch_device = torch.device(device)
    model.to(torch_device)
    model.train()

    total_loss = 0.0
    total_samples = 0
    for z_batch, y_batch in dataloader:
        z_batch = z_batch.to(torch_device, dtype=torch.float32)
        y_batch = y_batch.to(torch_device, dtype=torch.float32)

        optimizer.zero_grad(set_to_none=True)
        predictions = model(z_batch)
        loss = loss_fn(predictions, y_batch)
        loss.backward()
        optimizer.step()

        batch_size = z_batch.shape[0]
        total_loss += float(loss.detach().cpu().item()) * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Cannot train on an empty dataloader")
    return total_loss / total_samples


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: str | torch.device,
) -> dict[str, float]:
    """Evaluate regression metrics on a dataloader."""
    torch_device = torch.device(device)
    model.to(torch_device)
    model.eval()

    total_loss = 0.0
    total_samples = 0
    predictions_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []

    with torch.no_grad():
        for z_batch, y_batch in dataloader:
            z_batch = z_batch.to(torch_device, dtype=torch.float32)
            y_batch = y_batch.to(torch_device, dtype=torch.float32)
            predictions = model(z_batch)
            loss = loss_fn(predictions, y_batch)

            batch_size = z_batch.shape[0]
            total_loss += float(loss.detach().cpu().item()) * batch_size
            total_samples += batch_size
            predictions_list.append(predictions.detach().cpu().numpy().reshape(-1))
            targets_list.append(y_batch.detach().cpu().numpy().reshape(-1))

    if total_samples == 0:
        raise ValueError("Cannot evaluate on an empty dataloader")

    y_pred = np.concatenate(predictions_list)
    y_true = np.concatenate(targets_list)
    mse = total_loss / total_samples
    mae = float(np.mean(np.abs(y_true - y_pred)))
    target_variance = float(np.sum((y_true - np.mean(y_true)) ** 2))
    residual = float(np.sum((y_true - y_pred) ** 2))
    r2 = 0.0 if np.isclose(target_variance, 0.0) else 1.0 - residual / target_variance

    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": mae,
        "r2": float(r2),
    }


def predict(
    model: nn.Module,
    latents: np.ndarray,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Predict objective scores for latent vectors.

    Args:
        model: Trained PyTorch model.
        latents: Array with shape ``[n_samples, latent_dim]``.
        device: Torch device string or object.

    Returns:
        NumPy array with shape ``[n_samples]``.
    """
    latents_array = np.asarray(latents, dtype=np.float32)
    if latents_array.ndim != 2:
        raise ValueError(f"latents must be a 2D array, got shape {latents_array.shape}")

    torch_device = torch.device(device)
    model.to(torch_device)
    model.eval()
    with torch.no_grad():
        z = torch.as_tensor(latents_array, dtype=torch.float32, device=torch_device)
        predictions = model(z).detach().cpu().numpy().reshape(-1)
    return predictions


def save_model(
    model: PropertyMLP,
    path: str | Path,
    metadata: dict[str, Any],
) -> None:
    """Save a property model checkpoint with metadata."""
    file_path = Path(path)
    if file_path.parent != Path("."):
        file_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_metadata = dict(metadata)
    checkpoint_metadata.setdefault("latent_dim", model.latent_dim)
    checkpoint_metadata.setdefault("hidden_dims", model.hidden_dims)
    checkpoint_metadata.setdefault("dropout", model.dropout)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "metadata": checkpoint_metadata,
        },
        file_path,
    )


def load_model(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[PropertyMLP, dict[str, Any]]:
    """Load a property model checkpoint and metadata."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {file_path}")

    torch_device = torch.device(device)
    checkpoint = torch.load(file_path, map_location=torch_device)
    if "state_dict" not in checkpoint or "metadata" not in checkpoint:
        raise ValueError(f"Invalid model checkpoint format: {file_path}")

    metadata = dict(checkpoint["metadata"])
    try:
        latent_dim = int(metadata["latent_dim"])
        hidden_dims = [int(dim) for dim in metadata.get("hidden_dims", [256, 128])]
        dropout = float(metadata.get("dropout", 0.1))
    except KeyError as exc:
        raise ValueError("Model metadata must include latent_dim") from exc

    model = PropertyMLP(latent_dim=latent_dim, hidden_dims=hidden_dims, dropout=dropout)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(torch_device)
    model.eval()
    return model, metadata
