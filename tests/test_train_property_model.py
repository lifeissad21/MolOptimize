"""Tests for the property model training CLI logic."""

import numpy as np
import polars as pl
import pytest

from src.io_utils import load_dataframe, save_dataframe, save_numpy_array
from src.property_model import load_model
from src.train_property_model import train_property_model


def _write_training_inputs(tmp_path, n_samples=24, latent_dim=6):
    rng = np.random.default_rng(0)
    latents = rng.normal(size=(n_samples, latent_dim)).astype(np.float32)
    targets = (latents[:, 0] - 0.25 * latents[:, 1]).astype(np.float32)
    latent_path = tmp_path / "data" / "latent" / "dummy_latents.npy"
    csv_path = tmp_path / "data" / "processed" / "scored_molecules.csv"
    save_numpy_array(latents, latent_path)
    save_dataframe(pl.DataFrame({"objective_score": targets}), csv_path)
    return latent_path, csv_path


def _config(tmp_path, latent_path, csv_path):
    return {
        "latent_path": str(latent_path),
        "scored_csv_path": str(csv_path),
        "target_column": "objective_score",
        "model_output_path": str(tmp_path / "models" / "property_predictor.pt"),
        "metrics_output_path": str(tmp_path / "results" / "property_model_metrics.parquet"),
        "training": {
            "seed": 42,
            "test_size": 0.2,
            "val_size": 0.2,
            "batch_size": 8,
            "epochs": 3,
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "hidden_dims": [16, 8],
            "dropout": 0.0,
            "device": "cpu",
            "early_stopping_patience": 3,
        },
    }


def test_training_runs_on_dummy_latents_and_writes_outputs(tmp_path):
    """Training should create a model checkpoint and metrics table."""
    latent_path, csv_path = _write_training_inputs(tmp_path)
    config = _config(tmp_path, latent_path, csv_path)

    train_property_model(config)

    model_path = tmp_path / "models" / "property_predictor.pt"
    metrics_path = tmp_path / "results" / "property_model_metrics.parquet"
    assert model_path.is_file()
    assert metrics_path.is_file()

    _, metadata = load_model(model_path)
    assert metadata["target_column"] == "objective_score"


def test_metrics_table_contains_regression_metrics(tmp_path):
    """Metrics output should include mse, rmse, mae, and r2."""
    latent_path, csv_path = _write_training_inputs(tmp_path)
    config = _config(tmp_path, latent_path, csv_path)

    train_property_model(config)
    metrics = load_dataframe(tmp_path / "results" / "property_model_metrics.parquet")

    for column in ["mse", "rmse", "mae", "r2"]:
        assert column in metrics.columns


def test_latent_count_mismatch_fails_clearly(tmp_path):
    """Mismatched latent and CSV row counts should raise a clear ValueError."""
    latent_path, csv_path = _write_training_inputs(tmp_path, n_samples=10)
    df = pl.DataFrame({"objective_score": np.arange(9, dtype=np.float32)})
    save_dataframe(df, csv_path)
    config = _config(tmp_path, latent_path, csv_path)

    with pytest.raises(ValueError, match="Latent count does not match scored CSV row count"):
        train_property_model(config)
