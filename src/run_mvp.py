"""Run the end-to-end MVP molecular latent optimization pipeline."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

import polars as pl

from src.io_utils import load_table, load_yaml, save_dataframe


def _require_pipeline_dependencies() -> None:
    """Fail early with clear messages when required MVP dependencies are unavailable."""
    if importlib.util.find_spec("rdkit") is None:
        raise ImportError(
            "RDKit is required for the MVP pipeline but is not installed. "
            "Install the conda environment with `conda env create -f environment.yml`."
        )
    if importlib.util.find_spec("torch") is None:
        raise ImportError(
            "PyTorch is required for property model training and latent optimization but is not installed. "
            "Install the conda environment with `conda env create -f environment.yml`."
        )


def _load_config(path: Path) -> dict[str, Any]:
    """Load a YAML config or return an empty dict if it is absent."""
    return load_yaml(path) if path.is_file() else {}


def _should_skip(path: Path, overwrite: bool, label: str) -> bool:
    """Return whether an output-producing step should be skipped."""
    if path.exists() and not overwrite:
        print(f"{label}: found existing {path}; skipping. Use --overwrite to regenerate.")
        return True
    return False


def _resolve(path: str | Path, workdir: Path) -> Path:
    """Resolve project-relative paths against the MVP workdir."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else workdir / candidate


def _load_molecule_records(input_path: Path) -> list[dict[str, str]]:
    """Load molecule records from supported raw input formats."""
    from src.preprocess import load_sdf, load_smi

    suffix = input_path.suffix.lower()
    if suffix == ".smi":
        return load_smi(input_path)
    if suffix == ".sdf":
        return load_sdf(input_path)
    raise ValueError(f"Unsupported input molecule file {input_path}; expected .smi or .sdf")


def _smiles_column(df: pl.DataFrame) -> str:
    """Return the preferred SMILES column from a molecule table."""
    for column in ["canonical_smiles", "smiles", "raw_smiles"]:
        if column in df.columns:
            return column
    raise ValueError("Expected a molecule table with canonical_smiles, smiles, or raw_smiles")


def _pipeline_paths(workdir: Path) -> dict[str, Path]:
    """Return standard MVP output paths."""
    return {
        "clean": workdir / "data" / "processed" / "clean_molecules.parquet",
        "descriptors": workdir / "data" / "processed" / "descriptors.parquet",
        "scored": workdir / "data" / "processed" / "scored_molecules.parquet",
        "dummy_latents": workdir / "data" / "latent" / "dummy_latents.npy",
        "real_latents": workdir / "data" / "latent" / "jtvae_latents.npy",
        "model": workdir / "models" / "property_predictor.pt",
        "metrics": workdir / "results" / "property_model_metrics.parquet",
        "optimized_latents": workdir / "results" / "optimized_latents.npy",
        "raw_candidates": workdir / "results" / "raw_generated_candidates.parquet",
        "generated_smi": workdir / "results" / "generated_molecules.smi",
        "ranked": workdir / "results" / "ranked_candidates.parquet",
        "summary": workdir / "results" / "evaluation_summary.parquet",
        "sdf": workdir / "results" / "generated_molecules.sdf",
    }


def run_mvp(
    input_path: str | Path,
    workdir: str | Path = ".",
    use_dummy_jtvae: bool = False,
    overwrite: bool = False,
    train_epochs: int | None = None,
    generations: int | None = None,
    population_size: int | None = None,
) -> dict[str, Path]:
    """Run the MVP pipeline and return standard output paths.

    Args:
        input_path: Raw molecule ``.smi`` or ``.sdf`` path.
        workdir: Project working directory containing ``configs/``.
        use_dummy_jtvae: Use deterministic dummy JT-VAE latents and decoding.
        overwrite: Regenerate outputs that already exist.
        train_epochs: Optional override for property model epochs.
        generations: Optional override for optimization generations.
        population_size: Optional override for optimization population size.

    Returns:
        Mapping of named output paths.
    """
    _require_pipeline_dependencies()

    workdir_path = Path(workdir).resolve()
    input_file = _resolve(input_path, workdir_path)
    if not input_file.is_file():
        raise FileNotFoundError(f"Input molecule file not found: {input_file}")

    paths = _pipeline_paths(workdir_path)
    config_dir = workdir_path / "configs"

    print("[1/8] Preprocessing")
    if not _should_skip(paths["clean"], overwrite, "[1/8] Preprocessing"):
        from src.preprocess import preprocess_records

        preprocessing_config = _load_config(config_dir / "preprocessing.yaml")
        records = _load_molecule_records(input_file)
        clean_df = preprocess_records(records, preprocessing_config)
        if clean_df.is_empty():
            raise ValueError("Preprocessing produced zero valid molecules; check filters or input data.")
        save_dataframe(clean_df, paths["clean"])

    print("[2/8] Computing descriptors")
    if not _should_skip(paths["descriptors"], overwrite, "[2/8] Computing descriptors"):
        from src.descriptors import add_descriptors_to_dataframe

        clean_df = load_table(paths["clean"])
        descriptor_df = add_descriptors_to_dataframe(clean_df, smiles_col="canonical_smiles")
        save_dataframe(descriptor_df, paths["descriptors"])

    print("[3/8] Computing objective scores")
    if not _should_skip(paths["scored"], overwrite, "[3/8] Computing objective scores"):
        from src.scoring import add_objective_score

        scoring_config = _load_config(config_dir / "scoring.yaml")
        descriptor_df = load_table(paths["descriptors"])
        scored_df = add_objective_score(descriptor_df, scoring_config)
        save_dataframe(scored_df, paths["scored"])

    print("[4/8] Encoding latents")
    latent_path = paths["real_latents"] if paths["real_latents"].is_file() else paths["dummy_latents"]
    if paths["real_latents"].is_file():
        print(f"[4/8] Encoding latents: found existing real latents at {paths['real_latents']}; using them.")
    else:
        if not use_dummy_jtvae:
            raise NotImplementedError(
                "No real JT-VAE latents were found. Re-run with --use-dummy-jtvae for MVP testing "
                "or create data/latent/jtvae_latents.npy from a real JT-VAE implementation."
            )
        if not _should_skip(paths["dummy_latents"], overwrite, "[4/8] Encoding latents"):
            from src.jtvae_wrapper import DummyJTVAEWrapper, save_latents

            property_config = _load_config(config_dir / "property_model.yaml")
            optimization_config = _load_config(config_dir / "optimization.yaml")
            latent_dim = int(
                optimization_config.get("jtvae", {}).get(
                    "latent_dim",
                    property_config.get("latent_dim", 56),
                )
            )
            scored_df = load_table(paths["scored"])
            wrapper = DummyJTVAEWrapper(latent_dim=latent_dim)
            smiles = [str(value) for value in scored_df.get_column(_smiles_column(scored_df)).to_list()]
            save_latents(wrapper.encode(smiles), paths["dummy_latents"])
        latent_path = paths["dummy_latents"]

    print("[5/8] Training property predictor")
    if not _should_skip(paths["model"], overwrite, "[5/8] Training property predictor"):
        from src.train_property_model import train_property_model

        property_config = _load_config(config_dir / "property_model.yaml")
        property_config.update(
            {
                "latent_path": str(latent_path),
                "scored_csv_path": str(paths["scored"]),
                "target_column": property_config.get("target_column", "objective_score"),
                "model_output_path": str(paths["model"]),
                "metrics_output_path": str(paths["metrics"]),
            }
        )
        property_config.setdefault("training", {})
        if train_epochs is not None:
            property_config["training"]["epochs"] = train_epochs
            property_config["training"]["early_stopping_patience"] = max(1, min(train_epochs, 5))
        train_property_model(property_config)

    print("[6/8] Optimizing latent space")
    if not _should_skip(paths["raw_candidates"], overwrite, "[6/8] Optimizing latent space"):
        from src.optimize_latent import optimize_latent

        optimization_config = _load_config(config_dir / "optimization.yaml")
        optimization_config.update(
            {
                "latent_path": str(latent_path),
                "scored_csv_path": str(paths["scored"]),
                "property_model_path": str(paths["model"]),
                "output": {
                    "optimized_latents_path": str(paths["optimized_latents"]),
                    "generated_smiles_path": str(paths["generated_smi"]),
                    "raw_results_path": str(paths["raw_candidates"]),
                },
            }
        )
        optimization_config.setdefault("optimization", {})
        optimization_config.setdefault("jtvae", {})
        optimization_config["jtvae"]["use_dummy"] = bool(use_dummy_jtvae)
        if population_size is not None:
            optimization_config["optimization"]["population_size"] = population_size
        if generations is not None:
            optimization_config["optimization"]["generations"] = generations
        optimize_latent(optimization_config)

    print("[7/8] Evaluating generated molecules")
    if not _should_skip(paths["ranked"], overwrite, "[7/8] Evaluating generated molecules"):
        from src.evaluate import evaluate_generated

        evaluate_generated(
            generated_path=paths["raw_candidates"],
            training_path=paths["scored"],
            output_path=paths["ranked"],
            summary_path=paths["summary"],
            sdf_path=paths["sdf"],
            config={},
        )

    print("[8/8] Final ranked candidates")
    print(f"Final ranked candidates: {paths['ranked']}")
    return paths


def main() -> None:
    """Run the MVP pipeline from the command line."""
    parser = argparse.ArgumentParser(description="Run the molecular latent optimization MVP.")
    parser.add_argument("--input", required=True, help="Input raw .smi or .sdf file.")
    parser.add_argument("--workdir", default=".", help="Project working directory.")
    parser.add_argument(
        "--use-dummy-jtvae",
        action="store_true",
        help="Use the deterministic dummy JT-VAE wrapper for encode/decode.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing outputs.")
    parser.add_argument("--train-epochs", type=int, default=None, help="Optional training epoch override.")
    parser.add_argument("--generations", type=int, default=None, help="Optional optimization generation override.")
    parser.add_argument("--population-size", type=int, default=None, help="Optional optimization population override.")
    args = parser.parse_args()

    run_mvp(
        input_path=args.input,
        workdir=args.workdir,
        use_dummy_jtvae=args.use_dummy_jtvae,
        overwrite=args.overwrite,
        train_epochs=args.train_epochs,
        generations=args.generations,
        population_size=args.population_size,
    )


if __name__ == "__main__":
    main()
