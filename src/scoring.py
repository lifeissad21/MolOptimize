"""Weighted molecular objective scoring utilities."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.io_utils import load_table, load_yaml, save_table


def minmax_normalize_series(
    series: pl.Series,
    higher_is_better: bool = True,
) -> pl.Series:
    """Normalize a numeric Polars series to ``[0, 1]``."""
    values = series.cast(pl.Float64, strict=False).to_numpy()
    normalized = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not np.any(valid):
        return pl.Series(series.name, normalized)
    min_value = float(np.nanmin(values[valid]))
    max_value = float(np.nanmax(values[valid]))
    if np.isclose(min_value, max_value):
        normalized[valid] = 1.0
    else:
        normalized[valid] = (values[valid] - min_value) / (max_value - min_value)
    if not higher_is_better:
        normalized[valid] = 1.0 - normalized[valid]
    return pl.Series(series.name, normalized)


def clipped_score(
    value: float,
    low: float,
    high: float,
    ideal_low: float | None = None,
    ideal_high: float | None = None,
) -> float:
    """Score a value against hard bounds and an optional ideal range."""
    if value is None or not np.isfinite(float(value)):
        return float("nan")
    numeric_value = float(value)
    if low >= high:
        raise ValueError("low must be less than high")

    ideal_low = low if ideal_low is None else ideal_low
    ideal_high = high if ideal_high is None else ideal_high
    if not low <= ideal_low <= ideal_high <= high:
        raise ValueError("Expected low <= ideal_low <= ideal_high <= high")

    if numeric_value < low or numeric_value > high:
        return 0.0
    if ideal_low <= numeric_value <= ideal_high:
        return 1.0
    if numeric_value < ideal_low:
        denominator = ideal_low - low
        return 1.0 if np.isclose(denominator, 0.0) else (numeric_value - low) / denominator
    denominator = high - ideal_high
    return 1.0 if np.isclose(denominator, 0.0) else (high - numeric_value) / denominator


def _required_columns(config: dict[str, Any]) -> list[str]:
    """Resolve required columns from config and enabled components."""
    required = list(config.get("required_columns", []))
    if config.get("use_qed", False) and "qed" not in required:
        required.append("qed")
    if config.get("use_logp", False) and "logp" not in required:
        required.append("logp")
    if config.get("use_sa_score", False) and "sa_score" not in required:
        required.append("sa_score")
    return required


def _validate_required_columns(df: pl.DataFrame, config: dict[str, Any]) -> None:
    """Raise a clear error if required columns are missing."""
    missing = [column for column in _required_columns(config) if column not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required scoring columns: {missing}")


def _logp_scores(logp_values: pl.Series, config: dict[str, Any]) -> pl.Series:
    """Create normalized logP ideal-range scores."""
    ideal_range = config.get("logp_ideal_range", {})
    ideal_low = float(ideal_range.get("low", 1.0))
    ideal_high = float(ideal_range.get("high", 3.0))

    values = logp_values.cast(pl.Float64, strict=False).to_numpy()
    valid = np.isfinite(values)
    if not np.any(valid):
        return pl.Series("logp_score", np.full(values.shape, np.nan))

    observed_min = float(np.nanmin(values[valid]))
    observed_max = float(np.nanmax(values[valid]))
    margin = max(ideal_high - ideal_low, 1.0)
    low = min(observed_min, ideal_low - margin)
    high = max(observed_max, ideal_high + margin)
    raw = np.array(
        [
            clipped_score(value, low=low, high=high, ideal_low=ideal_low, ideal_high=ideal_high)
            for value in values
        ],
        dtype=float,
    )
    return minmax_normalize_series(pl.Series("logp_score", raw), higher_is_better=True)


def add_objective_score(
    df: pl.DataFrame,
    config: dict[str, Any],
) -> pl.DataFrame:
    """Append normalized component scores and a weighted objective score."""
    _validate_required_columns(df, config)
    weights = config.get("weights", {})
    output = df.clone()
    objective = np.zeros(output.height, dtype=float)
    active_weight_sum = 0.0

    if config.get("use_qed", False):
        normalized_qed = minmax_normalize_series(output.get_column("qed"), higher_is_better=True).alias(
            "normalized_qed"
        )
        output = output.with_columns(normalized_qed)
        weight = float(weights.get("qed", 0.0))
        objective += weight * np.nan_to_num(output.get_column("normalized_qed").to_numpy(), nan=0.0)
        active_weight_sum += abs(weight)

    if config.get("use_logp", False):
        logp_score = _logp_scores(output.get_column("logp"), config).alias("logp_score")
        output = output.with_columns(logp_score)
        normalized_logp = minmax_normalize_series(
            output.get_column("logp_score"), higher_is_better=True
        ).alias("normalized_logp_score")
        output = output.with_columns(normalized_logp)
        weight = float(weights.get("logp_score", 0.0))
        objective += weight * np.nan_to_num(output.get_column("normalized_logp_score").to_numpy(), nan=0.0)
        active_weight_sum += abs(weight)

    if config.get("use_sa_score", False):
        normalized_sa = minmax_normalize_series(
            output.get_column("sa_score"), higher_is_better=False
        ).alias("normalized_sa_score")
        output = output.with_columns(normalized_sa)
        weight = float(weights.get("sa_score", 0.0))
        objective += weight * np.nan_to_num(output.get_column("normalized_sa_score").to_numpy(), nan=0.0)
        active_weight_sum += abs(weight)

    if np.isclose(active_weight_sum, 0.0):
        raise ValueError("At least one enabled scoring component must have a non-zero weight")

    return output.with_columns(pl.Series("objective_score", objective))


def main() -> None:
    """Run objective scoring from the command line."""
    parser = argparse.ArgumentParser(description="Add molecular objective scores to descriptors.")
    parser.add_argument("--input", required=True, help="Input Parquet/CSV/TSV descriptor table.")
    parser.add_argument("--output", required=True, help="Output Parquet/CSV/TSV scored table.")
    parser.add_argument("--config", required=True, help="Scoring YAML config path.")
    args = parser.parse_args()

    config = load_yaml(args.config)
    df = load_table(Path(args.input))
    scored = add_objective_score(df, config)
    save_table(scored, Path(args.output))


if __name__ == "__main__":
    main()
