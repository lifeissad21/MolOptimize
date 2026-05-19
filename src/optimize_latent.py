"""Evolutionary black-box optimization in molecular latent space."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from src.io_utils import load_numpy_array, load_table, load_yaml, save_table, save_numpy_array
from src.jtvae_wrapper import DummyJTVAEWrapper, JTVAESubprocessWrapper, JTVAEWrapper
from src.property_model import load_model, predict
from src.torch_utils import resolve_torch_device


def resolve_device(device_config: str) -> torch.device:
    """Resolve an optimization device setting."""
    return resolve_torch_device(device_config)


def choose_seed_latents(
    latents: np.ndarray,
    scored_df: pl.DataFrame,
    strategy: str,
    top_k: int,
    population_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Choose initial latent vectors by top-k objective score or random rows."""
    if latents.ndim != 2:
        raise ValueError(f"Latents must be a 2D array, got shape {latents.shape}")
    if len(latents) != len(scored_df):
        raise ValueError(
            "Latent count does not match scored CSV row count: "
            f"{len(latents)} latent rows vs {len(scored_df)} CSV rows"
        )
    if population_size <= 0:
        raise ValueError("population_size must be positive")

    if strategy == "top_k":
        if "objective_score" not in scored_df.columns:
            raise ValueError("top_k seed strategy requires scored CSV column 'objective_score'")
        scores = scored_df.get_column("objective_score").cast(pl.Float64, strict=False).to_numpy()
        valid_indices = np.where(np.isfinite(scores))[0]
        valid_indices = valid_indices[np.argsort(scores[valid_indices])[::-1]][:top_k]
        if len(valid_indices) == 0:
            raise ValueError("No valid objective_score values available for top_k seeding")
        seed_indices = valid_indices
    elif strategy == "random":
        seed_indices = np.arange(len(latents))
    else:
        raise ValueError(f"Unsupported initial_seed_strategy '{strategy}'; expected top_k or random")

    replace = len(seed_indices) < population_size
    selected = rng.choice(seed_indices, size=population_size, replace=replace)
    return latents[selected].astype(np.float32, copy=True)


def score_population(
    model_path: str | Path,
    population: np.ndarray,
    device: str | torch.device,
) -> np.ndarray:
    """Predict property scores for a latent population without gradients."""
    model, _ = load_model(model_path, device=device)
    with torch.no_grad():
        scores = predict(model, population, device=device)
    return scores.astype(np.float32)


def evolve_population(
    population: np.ndarray,
    scores: np.ndarray,
    elite_fraction: float,
    mutation_sigma: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Select elites and create the next population by Gaussian mutation."""
    if population.ndim != 2:
        raise ValueError(f"population must be 2D, got shape {population.shape}")
    if len(population) != len(scores):
        raise ValueError("population and scores must have the same length")
    if not 0.0 < elite_fraction <= 1.0:
        raise ValueError("elite_fraction must be in the range (0, 1]")
    if mutation_sigma < 0.0:
        raise ValueError("mutation_sigma must be non-negative")

    population_size = len(population)
    elite_count = max(1, int(np.ceil(population_size * elite_fraction)))
    elite_order = np.argsort(scores)[::-1][:elite_count]
    elites = population[elite_order]

    parent_ranks = rng.integers(0, elite_count, size=population_size)
    next_population = elites[parent_ranks].copy()
    noise = rng.normal(loc=0.0, scale=mutation_sigma, size=next_population.shape).astype(np.float32)
    next_population = (next_population + noise).astype(np.float32)
    return next_population, parent_ranks.astype(int)


def build_jtvae_wrapper(config: dict[str, Any]) -> JTVAEWrapper:
    """Build the configured JT-VAE wrapper."""
    jtvae_config = dict(config.get("jtvae", {}))
    if bool(jtvae_config.get("use_dummy", False)):
        return DummyJTVAEWrapper(
            model_path=jtvae_config.get("model_path"),
            vocab_path=jtvae_config.get("vocab_path"),
            config=jtvae_config,
            latent_dim=int(jtvae_config.get("latent_dim", 56)),
        )
    scripts = dict(jtvae_config.get("scripts", {}))
    return JTVAESubprocessWrapper(
        repo_path=jtvae_config.get("repo_path"),
        model_path=jtvae_config.get("model_path"),
        vocab_path=jtvae_config.get("vocab_path"),
        python_executable=str(jtvae_config.get("python_executable", "python")),
        encode_script=scripts.get("encode_script"),
        decode_script=scripts.get("decode_script"),
        device=str(jtvae_config.get("device", "cpu")),
        batch_size=int(jtvae_config.get("batch_size", 32)),
        latent_layout=dict(jtvae_config.get("latent_layout", {})),
    )


def save_smiles(smiles: list[str], path: str | Path) -> None:
    """Save generated SMILES to a simple ``.smi`` file."""
    file_path = Path(path)
    if file_path.parent != Path("."):
        file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for index, value in enumerate(smiles):
            handle.write(f"{value}\tcandidate_{index:06d}\n")


def optimize_latent(config: dict[str, Any]) -> pl.DataFrame:
    """Run evolutionary latent optimization and save raw generated candidates."""
    required_keys = ["latent_path", "scored_csv_path", "property_model_path", "output", "optimization"]
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise ValueError(f"Optimization config is missing required keys: {missing}")

    optimization = dict(config["optimization"])
    output = dict(config["output"])
    seed = int(optimization.get("seed", 42))
    population_size = int(optimization.get("population_size", 256))
    generations = int(optimization.get("generations", 25))
    elite_fraction = float(optimization.get("elite_fraction", 0.10))
    mutation_sigma = float(optimization.get("mutation_sigma", 0.20))
    strategy = str(optimization.get("initial_seed_strategy", "top_k"))
    top_k = int(optimization.get("top_k", 100))
    device = resolve_device(str(optimization.get("device", "auto")))
    print(f"Using PyTorch device for optimization scoring: {device}")

    if generations < 0:
        raise ValueError("generations must be non-negative")

    rng = np.random.default_rng(seed)
    latents = load_numpy_array(config["latent_path"]).astype(np.float32)
    scored_df = load_table(config["scored_csv_path"])
    finite_latent_mask = np.isfinite(latents).all(axis=1)
    if not np.any(finite_latent_mask):
        raise ValueError("No finite latent rows are available for optimization")
    if not np.all(finite_latent_mask):
        print(
            "Filtering non-finite latent rows before optimization: "
            f"keeping {int(finite_latent_mask.sum())} of {len(finite_latent_mask)}"
        )
        latents = latents[finite_latent_mask]
        scored_df = scored_df.filter(pl.Series(finite_latent_mask))
    population = choose_seed_latents(
        latents=latents,
        scored_df=scored_df,
        strategy=strategy,
        top_k=top_k,
        population_size=population_size,
        rng=rng,
    )
    parent_ranks = np.full(population_size, -1, dtype=int)

    for generation in range(generations):
        scores = score_population(config["property_model_path"], population, device=device)
        print(
            f"generation={generation:03d} best={float(np.max(scores)):.6f} "
            f"mean={float(np.mean(scores)):.6f} population_size={len(population)}"
        )
        population, parent_ranks = evolve_population(
            population=population,
            scores=scores,
            elite_fraction=elite_fraction,
            mutation_sigma=mutation_sigma,
            rng=rng,
        )

    final_scores = score_population(config["property_model_path"], population, device=device)
    print(
        f"generation={generations:03d} best={float(np.max(final_scores)):.6f} "
        f"mean={float(np.mean(final_scores)):.6f} population_size={len(population)}"
    )

    jtvae = build_jtvae_wrapper(config)
    smiles = jtvae.decode(population)
    if len(smiles) != population_size:
        raise ValueError(
            "JT-VAE decoder returned an unexpected number of SMILES: "
            f"{len(smiles)} vs expected {population_size}"
        )

    save_numpy_array(population, output["optimized_latents_path"])
    save_smiles(smiles, output["generated_smiles_path"])

    results = pl.DataFrame(
        {
            "candidate_id": [f"candidate_{index:06d}" for index in range(population_size)],
            "smiles": smiles,
            "predicted_score": final_scores,
            "generation": generations,
            "parent_rank": parent_ranks,
        }
    )
    save_table(results, output["raw_results_path"])
    return results


def main() -> None:
    """Run latent optimization from the command line."""
    parser = argparse.ArgumentParser(description="Optimize molecular latent vectors.")
    parser.add_argument("--config", required=True, help="Path to optimization YAML config.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    optimize_latent(config)


if __name__ == "__main__":
    main()
