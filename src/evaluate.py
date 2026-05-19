"""Generated molecule validation, evaluation, ranking, and export utilities."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from rdkit import Chem

from src.descriptors import add_descriptors_to_dataframe
from src.fingerprints import add_similarity_metrics as add_fingerprint_similarity_metrics
from src.fingerprints import max_similarity_to_set
from src.io_utils import load_table, load_yaml, save_table
from src.scoring import clipped_score, minmax_normalize_series


def load_generated_smiles(path: str | Path) -> list[str]:
    """Load generated SMILES from `.smi`, `.csv`, `.tsv`, or `.parquet`."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Generated molecule file not found: {file_path}")
    if file_path.suffix.lower() == ".smi":
        smiles: list[str] = []
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    smiles.append(stripped.split()[0])
        return smiles
    df = load_table(file_path)
    for column in ["smiles", "canonical_smiles", "raw_smiles"]:
        if column in df.columns:
            return ["" if value is None else str(value) for value in df.get_column(column).to_list()]
    raise ValueError(f"Generated table {file_path} must contain smiles, canonical_smiles, or raw_smiles")


def _load_generated_table(path: str | Path) -> tuple[list[str], pl.DataFrame | None]:
    """Load generated SMILES and optional metadata table."""
    file_path = Path(path)
    if file_path.suffix.lower() == ".smi":
        return load_generated_smiles(file_path), None
    df = load_table(file_path)
    for column in ["smiles", "canonical_smiles", "raw_smiles"]:
        if column in df.columns:
            return ["" if value is None else str(value) for value in df.get_column(column).to_list()], df
    raise ValueError(f"Generated table {file_path} must contain smiles, canonical_smiles, or raw_smiles")


def _canonicalize(smiles: str) -> str | None:
    """Canonicalize a SMILES string or return ``None`` if invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip(), sanitize=True)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def validate_generated_smiles(smiles_list: list[str], training_smiles: set[str]) -> pl.DataFrame:
    """Validate, canonicalize, de-duplicate, and mark novelty for generated SMILES."""
    canonical_training = {
        canonical for smiles in training_smiles if (canonical := _canonicalize(str(smiles))) is not None
    }
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for raw_smiles in smiles_list:
        canonical = _canonicalize(raw_smiles)
        valid = canonical is not None
        unique = bool(valid and canonical not in seen)
        novel = bool(valid and canonical not in canonical_training)
        duplicate_reason = None
        if not valid:
            unique = False
            novel = False
            duplicate_reason = "invalid_smiles"
        elif canonical in seen:
            duplicate_reason = "duplicate_generated"
        elif canonical in canonical_training:
            duplicate_reason = "training_set"
        if valid:
            seen.add(str(canonical))
        rows.append(
            {
                "raw_smiles": raw_smiles,
                "canonical_smiles": canonical,
                "valid": valid,
                "unique": unique,
                "novel": novel,
                "duplicate_reason": duplicate_reason,
            }
        )
    return pl.DataFrame(rows)


def add_descriptor_metrics(df: pl.DataFrame) -> pl.DataFrame:
    """Append RDKit descriptor columns."""
    return add_descriptors_to_dataframe(df, smiles_col="canonical_smiles")


def add_similarity_metrics(
    df: pl.DataFrame,
    training_smiles: list[str],
    seed_smiles: list[str] | None = None,
) -> pl.DataFrame:
    """Append fingerprint similarity metrics."""
    return add_fingerprint_similarity_metrics(df, training_smiles, seed_smiles=seed_smiles)


def _add_candidate_diversity(df: pl.DataFrame) -> pl.DataFrame:
    """Append a per-candidate diversity proxy."""
    valid_smiles = [
        str(row["canonical_smiles"])
        for row in df.select(["canonical_smiles", "valid"]).to_dicts()
        if row["valid"] and row["canonical_smiles"] is not None
    ]
    diversities: list[float] = []
    for smiles in df.get_column("canonical_smiles").to_list():
        if smiles is None or len(valid_smiles) <= 1:
            diversities.append(np.nan)
            continue
        refs = [reference for reference in valid_smiles if reference != smiles]
        max_similarity = max_similarity_to_set(str(smiles), refs)
        diversities.append(np.nan if max_similarity is None else 1.0 - max_similarity)
    return df.with_columns(pl.Series("candidate_diversity", diversities))


def _ensure_logp_score(df: pl.DataFrame, config: dict[str, Any]) -> pl.DataFrame:
    """Append logP score if possible."""
    if "logp_score" in df.columns or "logp" not in df.columns:
        return df
    ranking_config = dict(config.get("ranking", config))
    ideal = ranking_config.get("logp_ideal_range", {"low": 1.0, "high": 3.0})
    ideal_low = float(ideal.get("low", 1.0))
    ideal_high = float(ideal.get("high", 3.0))
    margin = max(ideal_high - ideal_low, 1.0)
    values = df.get_column("logp").cast(pl.Float64, strict=False).to_numpy()
    raw_scores = np.array(
        [
            clipped_score(
                value,
                low=ideal_low - margin,
                high=ideal_high + margin,
                ideal_low=ideal_low,
                ideal_high=ideal_high,
            )
            for value in values
        ],
        dtype=float,
    )
    return df.with_columns(minmax_normalize_series(pl.Series("logp_score", raw_scores)))


def rank_candidates(df: pl.DataFrame, config: dict[str, Any]) -> pl.DataFrame:
    """Rank candidates while keeping invalid and duplicate rows."""
    missing = [column for column in ["valid", "unique", "novel"] if column not in df.columns]
    if missing:
        raise ValueError(f"Cannot rank candidates; missing columns: {missing}")

    output = _add_candidate_diversity(_ensure_logp_score(df, config))
    ranking_config = dict(config.get("ranking", {}))
    weights = {
        "objective_score": 0.30,
        "predicted_score": 0.30,
        "qed": 0.20,
        "logp_score": 0.10,
        "candidate_diversity": 0.10,
        "max_similarity_to_training": -0.20,
    }
    weights.update(ranking_config.get("weights", {}))

    rank_score = np.zeros(output.height, dtype=float)
    used_metric = False
    for column, weight in weights.items():
        if column not in output.columns:
            continue
        norm = minmax_normalize_series(
            output.get_column(column), higher_is_better=float(weight) >= 0
        ).to_numpy()
        rank_score += abs(float(weight)) * np.nan_to_num(norm, nan=0.0)
        used_metric = True
    if not used_metric:
        rank_score = (
            output.get_column("valid").cast(pl.Int8).to_numpy()
            + output.get_column("unique").cast(pl.Int8).to_numpy()
            + output.get_column("novel").cast(pl.Int8).to_numpy()
        )

    ranked = (
        output.with_columns(pl.Series("rank_score", rank_score))
        .sort(["valid", "unique", "novel", "rank_score"], descending=[True, True, True, True])
        .with_row_index("rank", offset=1)
    )
    return ranked


def save_sdf(df: pl.DataFrame, path: str | Path) -> None:
    """Save valid canonical SMILES from an evaluation table to SDF."""
    file_path = Path(path)
    if file_path.parent != Path("."):
        file_path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(file_path))
    try:
        for row in df.to_dicts():
            if not bool(row.get("valid", False)) or row.get("canonical_smiles") is None:
                continue
            mol = Chem.MolFromSmiles(str(row["canonical_smiles"]))
            if mol is None:
                continue
            for column, value in row.items():
                if column == "canonical_smiles" or value is None:
                    continue
                try:
                    mol.SetProp(str(column), str(value))
                except Exception:
                    continue
            writer.write(mol)
    finally:
        writer.close()


def summarize_evaluation(df: pl.DataFrame) -> dict[str, float | int]:
    """Summarize generated molecule validity, uniqueness, novelty, and quality."""
    total_generated = int(df.height)
    valid_count = int(df.get_column("valid").sum()) if "valid" in df.columns else 0
    unique_count = int(df.get_column("unique").sum()) if "unique" in df.columns else 0
    novel_count = int(df.get_column("novel").sum()) if "novel" in df.columns else 0

    def mean_or_nan(column: str) -> float:
        if column not in df.columns:
            return float("nan")
        return float(df.get_column(column).cast(pl.Float64, strict=False).mean())

    return {
        "total_generated": total_generated,
        "valid_count": valid_count,
        "valid_fraction": valid_count / total_generated if total_generated else 0.0,
        "unique_count": unique_count,
        "unique_fraction": unique_count / total_generated if total_generated else 0.0,
        "novel_count": novel_count,
        "novel_fraction": novel_count / total_generated if total_generated else 0.0,
        "mean_qed": mean_or_nan("qed"),
        "mean_logp": mean_or_nan("logp"),
        "mean_max_similarity_to_training": mean_or_nan("max_similarity_to_training"),
    }


def _extract_reference_smiles(df: pl.DataFrame) -> list[str]:
    """Extract reference SMILES from a molecule table."""
    for column in ["canonical_smiles", "smiles", "raw_smiles"]:
        if column in df.columns:
            return [str(value) for value in df.get_column(column).drop_nulls().to_list()]
    raise ValueError("Reference molecule table must contain canonical_smiles, smiles, or raw_smiles")


def evaluate_generated(
    generated_path: str | Path,
    training_path: str | Path,
    output_path: str | Path,
    summary_path: str | Path,
    sdf_path: str | Path | None = None,
    seed_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """Run generated molecule evaluation and save ranked outputs."""
    config = config or {}
    generated_smiles, generated_metadata = _load_generated_table(generated_path)
    training_smiles = _extract_reference_smiles(load_table(training_path))
    seed_smiles = _extract_reference_smiles(load_table(seed_path)) if seed_path is not None else None

    df = validate_generated_smiles(generated_smiles, set(training_smiles))
    if generated_metadata is not None:
        metadata = generated_metadata.drop(
            [column for column in ["smiles", "canonical_smiles", "raw_smiles"] if column in generated_metadata.columns]
        )
        metadata = metadata.drop([column for column in metadata.columns if column in df.columns])
        df = df.hstack(metadata)
    df = add_descriptor_metrics(df)
    df = add_similarity_metrics(df, training_smiles=training_smiles, seed_smiles=seed_smiles)
    ranked = rank_candidates(df, config)
    summary = summarize_evaluation(ranked)
    save_table(ranked, output_path)
    save_table(pl.DataFrame([summary]), summary_path)
    if sdf_path is not None:
        save_sdf(ranked, sdf_path)
    return ranked


def main() -> None:
    """Run generated molecule evaluation from the command line."""
    parser = argparse.ArgumentParser(description="Evaluate generated molecules.")
    parser.add_argument("--generated", required=True, help="Generated .smi or table file.")
    parser.add_argument("--training", required=True, help="Training/scored molecule table.")
    parser.add_argument("--output", required=True, help="Ranked candidates table output.")
    parser.add_argument("--summary", required=True, help="Evaluation summary table output.")
    parser.add_argument("--sdf", default=None, help="Optional generated molecule SDF output.")
    parser.add_argument("--seed", default=None, help="Optional seed molecule table.")
    parser.add_argument("--config", default=None, help="Optional evaluation YAML config.")
    args = parser.parse_args()

    config = load_yaml(args.config) if args.config is not None else {}
    evaluate_generated(
        generated_path=args.generated,
        training_path=args.training,
        output_path=args.output,
        summary_path=args.summary,
        sdf_path=args.sdf,
        seed_path=args.seed,
        config=config,
    )


if __name__ == "__main__":
    main()
