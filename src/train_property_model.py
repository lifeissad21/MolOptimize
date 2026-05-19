"""Train a PyTorch property predictor from latent vectors to objective scores."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from src.io_utils import load_numpy_array, load_table, load_yaml, save_table
from src.property_model import (
    LatentPropertyDataset,
    PropertyMLP,
    evaluate_model,
    save_model,
    train_one_epoch,
)
from src.torch_utils import resolve_torch_device


def resolve_device(device_config: str) -> torch.device:
    """Resolve a configured device string to a usable torch device."""
    return resolve_torch_device(device_config)


def _validate_training_config(config: dict[str, Any]) -> dict[str, Any]:
    """Extract and validate the nested training configuration."""
    training = dict(config.get("training", {}))
    required_top_level = [
        "latent_path",
        "scored_csv_path",
        "target_column",
        "model_output_path",
        "metrics_output_path",
    ]
    missing = [key for key in required_top_level if key not in config]
    if missing:
        raise ValueError(f"Property model config is missing required keys: {missing}")

    defaults = {
        "seed": 42,
        "test_size": 0.15,
        "val_size": 0.15,
        "batch_size": 128,
        "epochs": 100,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "hidden_dims": [256, 128],
        "dropout": 0.1,
        "device": "auto",
        "early_stopping_patience": 15,
        "epoch_checkpoint_dir": "models/property_model_epochs",
        "epoch_metrics_output_path": "results/property_model_epoch_metrics.parquet",
        "save_epoch_checkpoints": True,
    }
    defaults.update(training)
    training = defaults

    test_size = float(training["test_size"])
    val_size = float(training["val_size"])
    if not 0.0 < test_size < 1.0:
        raise ValueError("training.test_size must be between 0 and 1")
    if not 0.0 < val_size < 1.0:
        raise ValueError("training.val_size must be between 0 and 1")
    if test_size + val_size >= 1.0:
        raise ValueError("training.test_size + training.val_size must be less than 1")
    if int(training["batch_size"]) <= 0:
        raise ValueError("training.batch_size must be positive")
    if int(training["epochs"]) <= 0:
        raise ValueError("training.epochs must be positive")
    if int(training["early_stopping_patience"]) <= 0:
        raise ValueError("training.early_stopping_patience must be positive")

    return training


def _split_indices(
    n_samples: int,
    test_size: float,
    val_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split row indices into train, validation, and test sets."""
    if n_samples < 3:
        raise ValueError("At least 3 labeled samples are required for train/val/test splitting")

    indices = np.arange(n_samples)
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
    )
    relative_val_size = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val_size,
        random_state=seed,
        shuffle=True,
    )

    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            "Train/validation/test split produced an empty split; provide more labeled samples "
            "or reduce training.test_size/training.val_size"
        )
    return train_idx, val_idx, test_idx


def _make_dataloader(
    latents: np.ndarray,
    targets: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Create a DataLoader for selected rows."""
    dataset = LatentPropertyDataset(latents[indices], targets[indices])
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def _prepare_arrays(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Load latents and target values, validating row alignment."""
    latents = load_numpy_array(config["latent_path"]).astype(np.float32)
    df = load_table(config["scored_csv_path"])

    if latents.ndim != 2:
        raise ValueError(f"Latents must be a 2D array, got shape {latents.shape}")
    if len(latents) != len(df):
        raise ValueError(
            "Latent count does not match scored CSV row count: "
            f"{len(latents)} latent rows vs {len(df)} CSV rows"
        )

    target_column = str(config["target_column"])
    if target_column not in df.columns:
        raise ValueError(f"Scored CSV must contain target column '{target_column}'")

    targets = df.get_column(target_column).cast(pl.Float32, strict=False).to_numpy().astype(np.float32)
    finite_latent_mask = np.isfinite(latents).all(axis=1)
    valid_mask = (~np.isnan(targets)) & finite_latent_mask
    if not np.any(valid_mask):
        raise ValueError(
            f"No usable rows found: target column '{target_column}' must be non-missing and "
            "latent rows must be finite"
        )

    return latents[valid_mask], targets[valid_mask]


def train_property_model(config: dict[str, Any]) -> dict[str, float]:
    """Train a property predictor and save the best checkpoint plus test metrics."""
    training = _validate_training_config(config)
    seed = int(training["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)

    latents, targets = _prepare_arrays(config)
    train_idx, val_idx, test_idx = _split_indices(
        n_samples=len(targets),
        test_size=float(training["test_size"]),
        val_size=float(training["val_size"]),
        seed=seed,
    )

    batch_size = int(training["batch_size"])
    train_loader = _make_dataloader(latents, targets, train_idx, batch_size, True, seed)
    val_loader = _make_dataloader(latents, targets, val_idx, batch_size, False, seed)
    test_loader = _make_dataloader(latents, targets, test_idx, batch_size, False, seed)

    device = resolve_device(str(training["device"]))
    print(f"Using PyTorch device: {device}")
    latent_dim = int(latents.shape[1])
    hidden_dims = [int(dim) for dim in training["hidden_dims"]]
    dropout = float(training["dropout"])
    model = PropertyMLP(latent_dim=latent_dim, hidden_dims=hidden_dims, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    patience = int(training["early_stopping_patience"])
    epoch_history: list[dict[str, Any]] = []
    epoch_checkpoint_dir = Path(str(training["epoch_checkpoint_dir"]))
    epoch_metrics_output_path = Path(str(training["epoch_metrics_output_path"]))
    save_epoch_checkpoints = bool(training["save_epoch_checkpoints"])
    if save_epoch_checkpoints:
        epoch_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, int(training["epochs"]) + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_metrics = evaluate_model(model, val_loader, loss_fn, device)
        val_loss = val_metrics["mse"]
        print(
            f"epoch={epoch:03d} train_mse={train_loss:.6f} "
            f"val_mse={val_loss:.6f} val_rmse={val_metrics['rmse']:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        epoch_row = {
            "epoch": epoch,
            "train_mse": float(train_loss),
            "val_mse": float(val_metrics["mse"]),
            "val_rmse": float(val_metrics["rmse"]),
            "val_mae": float(val_metrics["mae"]),
            "val_r2": float(val_metrics["r2"]),
            "best_val_loss": float(best_val_loss),
            "is_best": bool(np.isclose(val_loss, best_val_loss)),
        }
        epoch_history.append(epoch_row)
        save_table(pl.DataFrame(epoch_history), epoch_metrics_output_path)
        if save_epoch_checkpoints:
            epoch_metadata = {
                "latent_dim": latent_dim,
                "hidden_dims": hidden_dims,
                "dropout": dropout,
                "target_column": str(config["target_column"]),
                "train_size": int(len(train_idx)),
                "val_size": int(len(val_idx)),
                "test_size": int(len(test_idx)),
                "epoch": epoch,
                "train_mse": float(train_loss),
                "val_mse": float(val_metrics["mse"]),
                "val_rmse": float(val_metrics["rmse"]),
                "val_mae": float(val_metrics["mae"]),
                "val_r2": float(val_metrics["r2"]),
                "best_val_loss": float(best_val_loss),
            }
            save_model(
                model,
                epoch_checkpoint_dir / f"property_predictor_epoch_{epoch:03d}.pt",
                epoch_metadata,
            )

        if epochs_without_improvement >= patience:
            print(f"Early stopping after epoch {epoch}; best_val_loss={best_val_loss:.6f}")
            break

    if best_state_dict is None:
        raise RuntimeError("Training did not produce a best model state")

    model.load_state_dict(best_state_dict)
    metadata = {
        "latent_dim": latent_dim,
        "hidden_dims": hidden_dims,
        "dropout": dropout,
        "target_column": str(config["target_column"]),
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "best_val_loss": float(best_val_loss),
    }
    save_model(model, config["model_output_path"], metadata)

    test_metrics = evaluate_model(model, test_loader, loss_fn, device)
    metrics_row = {**test_metrics, **metadata}
    save_table(pl.DataFrame([metrics_row]), config["metrics_output_path"])
    print(
        "test "
        f"mse={test_metrics['mse']:.6f} rmse={test_metrics['rmse']:.6f} "
        f"mae={test_metrics['mae']:.6f} r2={test_metrics['r2']:.6f}"
    )
    return test_metrics


def main() -> None:
    """Run property model training from the command line."""
    parser = argparse.ArgumentParser(description="Train a PyTorch property predictor.")
    parser.add_argument("--config", required=True, help="Path to property_model.yaml.")
    args = parser.parse_args()

    config = load_yaml(Path(args.config))
    train_property_model(config)


if __name__ == "__main__":
    main()
