"""Tests for RDKit descriptor utilities."""

import polars as pl
import pytest

from src.descriptors import (
    DESCRIPTOR_COLUMNS,
    add_descriptors_to_dataframe,
    compute_descriptors_from_smiles,
    estimate_sa_score,
)


def test_cco_qed_is_between_zero_and_one():
    """CCO should return a valid QED probability-like value."""
    descriptors = compute_descriptors_from_smiles("CCO")

    assert descriptors is not None
    assert 0.0 <= descriptors["qed"] <= 1.0


def test_cco_molecular_weight_is_approximately_correct():
    """CCO molecular weight should match the expected RDKit value."""
    descriptors = compute_descriptors_from_smiles("CCO")

    assert descriptors is not None
    assert descriptors["mol_weight"] == pytest.approx(46.069, abs=0.01)


def test_invalid_smiles_returns_none():
    """Invalid fake SMILES should return None."""
    assert compute_descriptors_from_smiles("not_a_smiles") is None


def test_benzene_descriptors_include_aromatic_ring():
    """Benzene should have one aromatic ring."""
    descriptors = compute_descriptors_from_smiles("c1ccccc1")

    assert descriptors is not None
    assert descriptors["aromatic_ring_count"] == 1
    assert descriptors["ring_count"] == 1


def test_dataframe_function_appends_descriptor_columns():
    """Descriptor columns should be appended while preserving input columns."""
    df = pl.DataFrame(
        {
            "molecule_id": ["ethanol", "benzene", "bad"],
            "canonical_smiles": ["CCO", "c1ccccc1", "not_a_smiles"],
        }
    )

    output = add_descriptors_to_dataframe(df)

    assert list(output.columns[: len(df.columns)]) == list(df.columns)
    for column in DESCRIPTOR_COLUMNS:
        assert column in output.columns
    assert output.get_column("qed")[2] != output.get_column("qed")[2]


def test_sa_score_placeholder_requires_explicit_implementation():
    """SA scoring should not be silently faked."""
    with pytest.raises(NotImplementedError, match="RDKit Contrib sascorer.py"):
        estimate_sa_score("CCO")
