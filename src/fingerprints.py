"""RDKit Morgan fingerprint and Tanimoto similarity utilities."""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Any

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.DataStructs.cDataStructs import ExplicitBitVect


@lru_cache(maxsize=16)
def _morgan_generator(radius: int, n_bits: int):
    """Return a cached RDKit Morgan fingerprint generator."""
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def morgan_fingerprint(
    smiles: str,
    radius: int = 2,
    n_bits: int = 2048,
) -> ExplicitBitVect | None:
    """Compute a Morgan fingerprint for a SMILES string.

    Args:
        smiles: Input SMILES.
        radius: Morgan radius. Radius 2 is ECFP4-like.
        n_bits: Fingerprint bit length.

    Returns:
        RDKit ``ExplicitBitVect`` fingerprint, or ``None`` if invalid.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip(), sanitize=True)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return _morgan_generator(radius, n_bits).GetFingerprint(mol)
    except Exception:
        return None


def tanimoto_similarity(smiles_a: str, smiles_b: str) -> float | None:
    """Compute Tanimoto similarity between two SMILES strings.

    Args:
        smiles_a: First SMILES.
        smiles_b: Second SMILES.

    Returns:
        Similarity in ``[0, 1]``, or ``None`` if either molecule is invalid.
    """
    fp_a = morgan_fingerprint(smiles_a)
    fp_b = morgan_fingerprint(smiles_b)
    if fp_a is None or fp_b is None:
        return None
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def max_similarity_to_set(
    smiles: str,
    reference_smiles: list[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> float | None:
    """Compute maximum Tanimoto similarity to a reference SMILES set.

    Invalid reference molecules are ignored.
    """
    query_fp = morgan_fingerprint(smiles, radius=radius, n_bits=n_bits)
    if query_fp is None:
        return None

    reference_fps = [
        fp
        for fp in (
            morgan_fingerprint(reference, radius=radius, n_bits=n_bits)
            for reference in reference_smiles
        )
        if fp is not None
    ]
    if not reference_fps:
        return None

    similarities = DataStructs.BulkTanimotoSimilarity(query_fp, reference_fps)
    return float(max(similarities))


def average_pairwise_tanimoto(
    smiles_list: list[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> float:
    """Compute average pairwise Tanimoto similarity for valid molecules.

    Returns ``0.0`` when fewer than two valid molecules are available.
    """
    fingerprints = [
        fp
        for fp in (
            morgan_fingerprint(smiles, radius=radius, n_bits=n_bits) for smiles in smiles_list
        )
        if fp is not None
    ]
    if len(fingerprints) < 2:
        return 0.0

    similarities = [
        float(DataStructs.TanimotoSimilarity(fp_a, fp_b))
        for fp_a, fp_b in itertools.combinations(fingerprints, 2)
    ]
    return float(np.mean(similarities)) if similarities else 0.0


def average_pairwise_diversity(
    smiles_list: list[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> float:
    """Compute average pairwise diversity as ``1 - average_pairwise_tanimoto``."""
    return float(1.0 - average_pairwise_tanimoto(smiles_list, radius=radius, n_bits=n_bits))


def _nearest_smiles(
    smiles: str,
    reference_smiles: list[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> tuple[float | None, str | None]:
    """Return the maximum similarity and nearest valid reference SMILES."""
    query_fp = morgan_fingerprint(smiles, radius=radius, n_bits=n_bits)
    if query_fp is None:
        return None, None

    best_similarity: float | None = None
    best_smiles: str | None = None
    for reference in reference_smiles:
        reference_fp = morgan_fingerprint(reference, radius=radius, n_bits=n_bits)
        if reference_fp is None:
            continue
        similarity = float(DataStructs.TanimotoSimilarity(query_fp, reference_fp))
        if best_similarity is None or similarity > best_similarity:
            best_similarity = similarity
            best_smiles = reference
    return best_similarity, best_smiles


def _average_similarity_to_set(
    smiles: str,
    reference_smiles: list[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> float | None:
    """Return average similarity from one molecule to a reference set."""
    query_fp = morgan_fingerprint(smiles, radius=radius, n_bits=n_bits)
    if query_fp is None:
        return None

    reference_fps = [
        fp
        for fp in (
            morgan_fingerprint(reference, radius=radius, n_bits=n_bits)
            for reference in reference_smiles
        )
        if fp is not None
    ]
    if not reference_fps:
        return None

    similarities = DataStructs.BulkTanimotoSimilarity(query_fp, reference_fps)
    return float(np.mean(similarities))


def add_similarity_metrics(
    generated_df: pl.DataFrame,
    training_smiles: list[str],
    seed_smiles: list[str] | None = None,
) -> pl.DataFrame:
    """Append novelty-related similarity metrics to generated candidates.

    The input DataFrame must contain ``canonical_smiles`` if available, otherwise
    ``smiles`` is used.

    Args:
        generated_df: Generated molecule table.
        training_smiles: Reference training molecules.
        seed_smiles: Optional seed molecules for average similarity reporting.

    Returns:
        Copy of ``generated_df`` with similarity metric columns appended.

    Raises:
        ValueError: If neither ``canonical_smiles`` nor ``smiles`` is present.
    """
    if "canonical_smiles" in generated_df.columns:
        smiles_col = "canonical_smiles"
    elif "smiles" in generated_df.columns:
        smiles_col = "smiles"
    else:
        raise ValueError("generated_df must contain 'canonical_smiles' or 'smiles'")

    rows: list[dict[str, Any]] = []
    for smiles in generated_df.get_column(smiles_col).to_list():
        max_similarity, nearest = _nearest_smiles(str(smiles), training_smiles)
        row: dict[str, Any] = {
            "max_similarity_to_training": np.nan if max_similarity is None else max_similarity,
            "nearest_training_smiles": nearest,
        }
        if seed_smiles is not None:
            average_seed_similarity = _average_similarity_to_set(str(smiles), seed_smiles)
            row["average_similarity_to_seed"] = (
                np.nan if average_seed_similarity is None else average_seed_similarity
            )
        rows.append(row)

    metrics_df = pl.DataFrame(rows)
    return generated_df.hstack(metrics_df)
