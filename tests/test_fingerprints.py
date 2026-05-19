"""Tests for Morgan fingerprints and Tanimoto utilities."""

import polars as pl

from src.fingerprints import (
    add_similarity_metrics,
    average_pairwise_diversity,
    morgan_fingerprint,
    tanimoto_similarity,
)


def test_identical_molecules_have_similarity_one():
    """Identical SMILES should have Tanimoto similarity 1.0."""
    assert tanimoto_similarity("CCO", "CCO") == 1.0


def test_different_molecules_have_similarity_below_one():
    """Different valid molecules should have similarity below 1.0."""
    similarity = tanimoto_similarity("CCO", "c1ccccc1")

    assert similarity is not None
    assert similarity < 1.0


def test_invalid_molecules_return_none():
    """Invalid molecules should not crash fingerprint or similarity helpers."""
    assert morgan_fingerprint("not_a_smiles") is None
    assert tanimoto_similarity("CCO", "not_a_smiles") is None


def test_diversity_is_between_zero_and_one():
    """Average pairwise diversity should be bounded between 0 and 1."""
    diversity = average_pairwise_diversity(["CCO", "c1ccccc1", "CCN"])

    assert 0.0 <= diversity <= 1.0


def test_add_similarity_metrics_appends_expected_columns():
    """Generated candidate tables should get training and seed similarity metrics."""
    generated = pl.DataFrame({"canonical_smiles": ["CCO", "c1ccccc1", "not_a_smiles"]})

    output = add_similarity_metrics(generated, training_smiles=["CCO", "CCN"], seed_smiles=["CCO"])

    assert "max_similarity_to_training" in output.columns
    assert "nearest_training_smiles" in output.columns
    assert "average_similarity_to_seed" in output.columns
    assert output.get_column("max_similarity_to_training")[0] == 1.0
    assert output.get_column("nearest_training_smiles")[0] == "CCO"
    invalid_similarity = output.get_column("max_similarity_to_training")[2]
    assert invalid_similarity != invalid_similarity
