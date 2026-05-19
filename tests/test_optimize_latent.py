"""Tests for evolutionary latent-space optimization."""

import numpy as np
import polars as pl

from src.io_utils import load_dataframe, load_numpy_array, save_dataframe, save_numpy_array
from src.optimize_latent import optimize_latent
from src.property_model import PropertyMLP, save_model


def _write_inputs(tmp_path, n_samples=20, latent_dim=6):
    rng = np.random.default_rng(7)
    latents = rng.normal(size=(n_samples, latent_dim)).astype(np.float32)
    scores = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)

    latent_path = tmp_path / "data" / "latent" / "dummy_latents.npy"
    scored_path = tmp_path / "data" / "processed" / "scored_molecules.csv"
    model_path = tmp_path / "models" / "property_predictor.pt"

    save_numpy_array(latents, latent_path)
    save_dataframe(pl.DataFrame({"objective_score": scores}), scored_path)
    model = PropertyMLP(latent_dim=latent_dim, hidden_dims=[8], dropout=0.0)
    save_model(
        model,
        model_path,
        {"latent_dim": latent_dim, "hidden_dims": [8], "dropout": 0.0, "target_column": "objective_score"},
    )
    return latent_path, scored_path, model_path


def _config(tmp_path, latent_path, scored_path, model_path, population_size=12):
    return {
        "latent_path": str(latent_path),
        "scored_csv_path": str(scored_path),
        "property_model_path": str(model_path),
        "output": {
            "optimized_latents_path": str(tmp_path / "results" / "optimized_latents.npy"),
            "generated_smiles_path": str(tmp_path / "results" / "generated_molecules.smi"),
            "raw_results_path": str(tmp_path / "results" / "raw_generated_candidates.csv"),
        },
        "optimization": {
            "seed": 42,
            "population_size": population_size,
            "generations": 3,
            "elite_fraction": 0.25,
            "mutation_sigma": 0.05,
            "initial_seed_strategy": "top_k",
            "top_k": 8,
            "device": "cpu",
        },
        "jtvae": {
            "use_dummy": True,
            "latent_dim": 6,
            "model_path": None,
            "vocab_path": None,
        },
    }


def test_optimization_runs_with_dummy_jtvae_and_writes_outputs(tmp_path):
    """Optimization should run end-to-end with the dummy JT-VAE wrapper."""
    latent_path, scored_path, model_path = _write_inputs(tmp_path)
    config = _config(tmp_path, latent_path, scored_path, model_path)

    results = optimize_latent(config)

    assert (tmp_path / "results" / "optimized_latents.npy").is_file()
    assert (tmp_path / "results" / "generated_molecules.smi").is_file()
    assert (tmp_path / "results" / "raw_generated_candidates.csv").is_file()
    assert len(results) == config["optimization"]["population_size"]
    assert "smiles" in results.columns
    assert results.get_column("smiles").len() == config["optimization"]["population_size"]


def test_population_size_is_preserved_across_generations(tmp_path):
    """Final latent and raw result counts should match configured population size."""
    population_size = 9
    latent_path, scored_path, model_path = _write_inputs(tmp_path)
    config = _config(tmp_path, latent_path, scored_path, model_path, population_size=population_size)

    optimize_latent(config)
    optimized_latents = load_numpy_array(tmp_path / "results" / "optimized_latents.npy")
    raw_results = load_dataframe(tmp_path / "results" / "raw_generated_candidates.csv")

    assert optimized_latents.shape[0] == population_size
    assert len(raw_results) == population_size
    assert set(["candidate_id", "smiles", "predicted_score", "generation", "parent_rank"]).issubset(
        raw_results.columns
    )
