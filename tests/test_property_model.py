"""Tests for PyTorch latent property prediction models."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.property_model import (
    LatentPropertyDataset,
    PropertyMLP,
    load_model,
    predict,
    save_model,
    train_one_epoch,
)


def test_model_forward_maps_batch_to_single_output():
    """PropertyMLP should map [batch, latent_dim] to [batch, 1]."""
    model = PropertyMLP(latent_dim=8, hidden_dims=[16], dropout=0.0)
    z = torch.randn(4, 8)

    output = model(z)

    assert output.shape == (4, 1)


def test_predict_returns_flat_numpy_array():
    """predict should return shape [n_samples]."""
    model = PropertyMLP(latent_dim=8, hidden_dims=[16], dropout=0.0)
    latents = np.random.default_rng(0).normal(size=(5, 8)).astype(np.float32)

    predictions = predict(model, latents)

    assert isinstance(predictions, np.ndarray)
    assert predictions.shape == (5,)


def test_save_and_load_model_preserve_metadata(tmp_path):
    """Model checkpoints should preserve metadata and reconstruct architecture."""
    model = PropertyMLP(latent_dim=8, hidden_dims=[16], dropout=0.0)
    metadata = {"latent_dim": 8, "hidden_dims": [16], "dropout": 0.0, "target": "objective_score"}
    path = tmp_path / "property_model.pt"

    save_model(model, path, metadata)
    loaded_model, loaded_metadata = load_model(path)

    assert isinstance(loaded_model, PropertyMLP)
    assert loaded_metadata["target"] == "objective_score"
    assert loaded_metadata["latent_dim"] == 8


def test_tiny_training_loop_runs_and_decreases_loss():
    """A tiny overfitting setup should reduce MSE after several epochs."""
    rng = np.random.default_rng(1)
    latents = rng.normal(size=(32, 4)).astype(np.float32)
    targets = (2.0 * latents[:, 0] - 0.5 * latents[:, 1]).astype(np.float32)
    dataset = LatentPropertyDataset(latents, targets)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    model = PropertyMLP(latent_dim=4, hidden_dims=[32, 16], dropout=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = torch.nn.MSELoss()

    initial_loss = train_one_epoch(model, dataloader, optimizer, loss_fn, device="cpu")
    final_loss = initial_loss
    for _ in range(30):
        final_loss = train_one_epoch(model, dataloader, optimizer, loss_fn, device="cpu")

    assert final_loss < initial_loss
