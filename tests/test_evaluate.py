"""Tests for generated molecule evaluation."""

import polars as pl

from src.evaluate import (
    evaluate_generated,
    rank_candidates,
    save_sdf,
    summarize_evaluation,
    validate_generated_smiles,
)
from src.io_utils import load_dataframe, save_dataframe


def test_valid_fraction_is_calculated_correctly():
    """Three valid molecules out of four generated rows should yield 0.75."""
    df = validate_generated_smiles(["CCO", "CCO", "not_a_smiles", "c1ccccc1"], set())
    summary = summarize_evaluation(df)

    assert summary["valid_count"] == 3
    assert summary["valid_fraction"] == 0.75


def test_duplicates_are_identified():
    """Repeated generated canonical SMILES should be marked non-unique."""
    df = validate_generated_smiles(["CCO", "OCC"], set())

    assert bool(df.get_column("unique")[0]) is True
    assert bool(df.get_column("unique")[1]) is False
    assert df.get_column("duplicate_reason")[1] == "duplicate_generated"


def test_training_set_molecules_are_marked_not_novel():
    """Generated molecules present in training should have novel=False."""
    df = validate_generated_smiles(["CCO", "c1ccccc1"], {"CCO"})

    assert bool(df.get_column("novel")[0]) is False
    assert df.get_column("duplicate_reason")[0] == "training_set"
    assert bool(df.get_column("novel")[1]) is True


def test_rank_candidates_places_valid_unique_novel_first():
    """Ranking should prioritize valid, unique, novel molecules."""
    df = pl.DataFrame(
        {
            "canonical_smiles": ["CCO", "c1ccccc1", None],
            "valid": [True, True, False],
            "unique": [True, True, False],
            "novel": [False, True, False],
            "qed": [0.9, 0.4, None],
            "logp": [0.0, 2.0, None],
            "max_similarity_to_training": [1.0, 0.2, None],
        }
    )

    ranked = rank_candidates(df, {})

    assert ranked.get_column("canonical_smiles")[0] == "c1ccccc1"


def test_evaluate_generated_creates_ranked_csv_and_summary(tmp_path):
    """End-to-end evaluation should create ranked and summary CSV outputs."""
    generated_path = tmp_path / "raw_generated_candidates.csv"
    training_path = tmp_path / "scored_molecules.csv"
    output_path = tmp_path / "ranked_candidates.csv"
    summary_path = tmp_path / "evaluation_summary.csv"

    save_dataframe(pl.DataFrame({"smiles": ["CCO", "CCO", "not_a_smiles", "c1ccccc1"]}), generated_path)
    save_dataframe(pl.DataFrame({"canonical_smiles": ["CCO"]}), training_path)

    evaluate_generated(generated_path, training_path, output_path, summary_path)

    ranked = load_dataframe(output_path)
    summary = load_dataframe(summary_path)
    assert output_path.is_file()
    assert len(ranked) == 4
    assert summary.get_column("valid_fraction")[0] == 0.75


def test_save_sdf_creates_file_for_valid_molecules(tmp_path):
    """SDF export should create a file containing valid molecules."""
    df = validate_generated_smiles(["CCO", "not_a_smiles", "c1ccccc1"], set())
    sdf_path = tmp_path / "generated_molecules.sdf"

    save_sdf(df, sdf_path)

    assert sdf_path.is_file()
    assert sdf_path.stat().st_size > 0
