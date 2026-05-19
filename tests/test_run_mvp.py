"""Tests for the end-to-end MVP pipeline runner."""

import importlib.util

import pytest

from src.io_utils import load_dataframe, save_yaml
from src.run_mvp import run_mvp


def _write_configs(workdir):
    (workdir / "configs").mkdir(parents=True, exist_ok=True)
    save_yaml(
        {
            "min_mw": 0,
            "max_mw": 800,
            "min_heavy_atoms": 1,
            "max_heavy_atoms": 100,
            "allowed_atoms": ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"],
            "max_abs_formal_charge": 2,
            "keep_largest_fragment": True,
            "remove_duplicates": True,
        },
        workdir / "configs" / "preprocessing.yaml",
    )
    save_yaml(
        {
            "use_qed": True,
            "use_logp": True,
            "use_sa_score": False,
            "weights": {"qed": 0.50, "logp_score": 0.30, "sa_score": -0.20},
            "logp_ideal_range": {"low": 1.0, "high": 3.0},
            "required_columns": ["qed", "logp"],
        },
        workdir / "configs" / "scoring.yaml",
    )
    save_yaml(
        {
            "latent_path": "data/latent/dummy_latents.npy",
            "scored_csv_path": "data/processed/scored_molecules.csv",
            "target_column": "objective_score",
            "model_output_path": "models/property_predictor.pt",
            "metrics_output_path": "results/property_model_metrics.csv",
            "training": {
                "seed": 42,
                "test_size": 0.2,
                "val_size": 0.2,
                "batch_size": 4,
                "epochs": 2,
                "learning_rate": 0.01,
                "weight_decay": 0.0,
                "hidden_dims": [16],
                "dropout": 0.0,
                "device": "cpu",
                "early_stopping_patience": 2,
            },
        },
        workdir / "configs" / "property_model.yaml",
    )
    save_yaml(
        {
            "latent_path": "data/latent/dummy_latents.npy",
            "scored_csv_path": "data/processed/scored_molecules.csv",
            "property_model_path": "models/property_predictor.pt",
            "output": {
                "optimized_latents_path": "results/optimized_latents.npy",
                "generated_smiles_path": "results/generated_molecules.smi",
                "raw_results_path": "results/raw_generated_candidates.csv",
            },
            "optimization": {
                "seed": 42,
                "population_size": 8,
                "generations": 1,
                "elite_fraction": 0.25,
                "mutation_sigma": 0.1,
                "initial_seed_strategy": "top_k",
                "top_k": 8,
                "device": "cpu",
            },
            "jtvae": {"use_dummy": True, "latent_dim": 8, "model_path": None, "vocab_path": None},
        },
        workdir / "configs" / "optimization.yaml",
    )


def _write_tiny_smi(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "CCO mol_1",
                "CCN mol_2",
                "CCC mol_3",
                "c1ccccc1 mol_4",
                "CC(=O)O mol_5",
                "CCCO mol_6",
                "CCCC mol_7",
                "CCCl mol_8",
                "CCBr mol_9",
                "CC(C)O mol_10",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


@pytest.mark.skipif(importlib.util.find_spec("rdkit") is None, reason="RDKit is not installed")
@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_runner_works_on_tiny_smi_with_dummy_jtvae(tmp_path):
    """The MVP runner should create all expected outputs on a tiny input file."""
    _write_configs(tmp_path)
    input_path = tmp_path / "data" / "raw" / "molecules.smi"
    _write_tiny_smi(input_path)

    run_mvp(
        input_path=input_path,
        workdir=tmp_path,
        use_dummy_jtvae=True,
        overwrite=True,
        train_epochs=2,
        generations=1,
        population_size=8,
    )

    expected = [
        "data/processed/clean_molecules.parquet",
        "data/processed/descriptors.parquet",
        "data/processed/scored_molecules.parquet",
        "data/latent/dummy_latents.npy",
        "models/property_predictor.pt",
        "results/raw_generated_candidates.parquet",
        "results/ranked_candidates.parquet",
        "results/evaluation_summary.parquet",
    ]
    for relative_path in expected:
        assert (tmp_path / relative_path).is_file()

    ranked = load_dataframe(tmp_path / "results" / "ranked_candidates.parquet")
    assert "canonical_smiles" in ranked.columns
    assert "valid" in ranked.columns


def test_runner_fails_clearly_if_rdkit_is_missing(monkeypatch, tmp_path):
    """The runner should fail before pipeline execution when RDKit is unavailable."""
    input_path = tmp_path / "molecules.smi"
    input_path.write_text("CCO ethanol\n", encoding="utf-8")

    original_find_spec = importlib.util.find_spec

    def fake_find_spec(name):
        if name == "rdkit":
            return None
        return original_find_spec(name)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    with pytest.raises(ImportError, match="RDKit is required"):
        run_mvp(input_path=input_path, workdir=tmp_path, use_dummy_jtvae=True)
