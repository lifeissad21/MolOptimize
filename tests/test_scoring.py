"""Tests for molecular objective scoring utilities."""

import polars as pl
import pytest

from src.scoring import add_objective_score, clipped_score, minmax_normalize_series


def _config(**overrides):
    config = {
        "use_qed": True,
        "use_logp": True,
        "use_sa_score": False,
        "weights": {"qed": 0.50, "logp_score": 0.30, "sa_score": -0.20},
        "logp_ideal_range": {"low": 1.0, "high": 3.0},
        "required_columns": ["qed", "logp"],
    }
    config.update(overrides)
    return config


def test_objective_score_column_is_added():
    """Objective scoring should append objective_score."""
    df = pl.DataFrame({"qed": [0.2, 0.8], "logp": [0.5, 2.0]})

    output = add_objective_score(df, _config())

    assert "objective_score" in output.columns
    assert "normalized_qed" in output.columns
    assert "normalized_logp_score" in output.columns


def test_qed_contributes_positively():
    """With logP disabled, higher QED should increase objective score."""
    df = pl.DataFrame({"qed": [0.2, 0.8], "logp": [2.0, 2.0]})
    config = _config(use_logp=False, required_columns=["qed"])

    output = add_objective_score(df, config)

    scores = output.get_column("objective_score")
    assert scores[1] > scores[0]


def test_missing_required_columns_raise_value_error():
    """Missing configured descriptor columns should fail clearly."""
    df = pl.DataFrame({"qed": [0.5]})

    with pytest.raises(ValueError, match="missing required scoring columns"):
        add_objective_score(df, _config())


def test_sa_score_not_required_when_disabled():
    """SA score should not be required when use_sa_score is false."""
    df = pl.DataFrame({"qed": [0.5, 0.7], "logp": [2.0, 4.0]})

    output = add_objective_score(df, _config())

    assert "objective_score" in output.columns
    assert "normalized_sa_score" not in output.columns


def test_sa_score_required_when_enabled():
    """SA score should be required only when enabled."""
    df = pl.DataFrame({"qed": [0.5], "logp": [2.0]})
    config = _config(use_sa_score=True)

    with pytest.raises(ValueError, match="sa_score"):
        add_objective_score(df, config)


def test_clipped_score_prefers_ideal_range():
    """Clipped scoring should give ideal range values a higher score."""
    ideal = clipped_score(2.0, low=-1.0, high=6.0, ideal_low=1.0, ideal_high=3.0)
    outside = clipped_score(5.0, low=-1.0, high=6.0, ideal_low=1.0, ideal_high=3.0)

    assert ideal == 1.0
    assert 0.0 <= outside < ideal


def test_minmax_normalize_series_can_invert_scale():
    """Lower-is-better normalization should invert the scale."""
    series = pl.Series("values", [1.0, 2.0, 3.0])

    normalized = minmax_normalize_series(series, higher_is_better=False)

    assert list(normalized) == [1.0, 0.5, 0.0]
