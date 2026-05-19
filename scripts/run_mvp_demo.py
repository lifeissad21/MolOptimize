"""Create a tiny local MVP demo workspace and run the dummy JT-VAE pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_utils import save_yaml
from src.run_mvp import run_mvp


def write_demo_configs(workdir: Path) -> None:
    """Write permissive tiny-data configs for the demo pipeline."""
    config_dir = workdir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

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
        config_dir / "preprocessing.yaml",
    )
    save_yaml(
        {
            "use_qed": True,
            "use_logp": True,
            "use_sa_score": False,
            "weights": {"qed": 0.5, "logp_score": 0.3, "sa_score": -0.2},
            "logp_ideal_range": {"low": 1.0, "high": 3.0},
            "required_columns": ["qed", "logp"],
        },
        config_dir / "scoring.yaml",
    )
    save_yaml(
        {
            "latent_path": "data/latent/dummy_latents.npy",
            "scored_csv_path": "data/processed/scored_molecules.parquet",
            "target_column": "objective_score",
            "model_output_path": "models/property_predictor.pt",
            "metrics_output_path": "results/property_model_metrics.parquet",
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
        config_dir / "property_model.yaml",
    )
    save_yaml(
        {
            "latent_path": "data/latent/dummy_latents.npy",
            "scored_csv_path": "data/processed/scored_molecules.parquet",
            "property_model_path": "models/property_predictor.pt",
            "output": {
                "optimized_latents_path": "results/optimized_latents.npy",
                "generated_smiles_path": "results/generated_molecules.smi",
                "raw_results_path": "results/raw_generated_candidates.parquet",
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
        config_dir / "optimization.yaml",
    )


def main() -> None:
    """Run the tiny dummy-backend MVP demo."""
    workdir = Path(".mvp_demo")
    input_path = Path("data/raw/tiny_mvp.smi").resolve()
    write_demo_configs(workdir)
    run_mvp(
        input_path=input_path,
        workdir=workdir,
        use_dummy_jtvae=True,
        overwrite=True,
        train_epochs=2,
        generations=1,
        population_size=8,
    )
    print(f"Demo outputs written under {workdir.resolve()}")


if __name__ == "__main__":
    main()
