"""Shared input/output helpers for configs, Polars tables, and arrays."""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a ``Path``."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _require_existing_file(path: str | Path) -> Path:
    """Return an existing file path or raise a clear ``FileNotFoundError``."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
    return file_path


def _ensure_parent(path: Path) -> None:
    """Create the parent directory for a file path."""
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    file_path = _require_existing_file(path)
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {file_path}, got {type(data).__name__}")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    """Save a dictionary as YAML."""
    file_path = Path(path)
    _ensure_parent(file_path)
    with file_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def _to_polars(df: pl.DataFrame | Any) -> pl.DataFrame:
    """Convert a DataFrame-like object to Polars when possible."""
    if isinstance(df, pl.DataFrame):
        return df
    if hasattr(df, "to_dict"):
        try:
            return pl.DataFrame(df.to_dict(orient="list"))
        except TypeError:
            pass
    return pl.DataFrame(df)


def save_table(df: pl.DataFrame | Any, path: str | Path) -> None:
    """Save a table as Parquet, CSV, or TSV based on extension."""
    file_path = Path(path)
    _ensure_parent(file_path)
    table = _to_polars(df)
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        table.write_parquet(file_path)
    elif suffix == ".csv":
        table.write_csv(file_path)
    elif suffix == ".tsv":
        table.write_csv(file_path, separator="\t")
    else:
        raise ValueError(
            f"Unsupported table extension for {file_path}; expected .parquet, .csv, or .tsv"
        )


def load_table(path: str | Path) -> pl.DataFrame:
    """Load a Parquet, CSV, or TSV file into a Polars DataFrame."""
    file_path = _require_existing_file(path)
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        return pl.read_parquet(file_path)
    if suffix == ".csv":
        return pl.read_csv(file_path)
    if suffix == ".tsv":
        return pl.read_csv(file_path, separator="\t")
    raise ValueError(
        f"Unsupported table extension for {file_path}; expected .parquet, .csv, or .tsv"
    )


def save_dataframe(df: pl.DataFrame | Any, path: str | Path) -> None:
    """Backward-compatible alias for ``save_table`` using Polars internally."""
    save_table(df, path)


def load_dataframe(path: str | Path) -> pl.DataFrame:
    """Backward-compatible alias for ``load_table`` returning a Polars DataFrame."""
    return load_table(path)


def save_numpy_array(array: np.ndarray, path: str | Path) -> None:
    """Save a NumPy array to a ``.npy`` file."""
    file_path = Path(path)
    if file_path.suffix != ".npy":
        raise ValueError(f"Unsupported NumPy extension for {file_path}; expected .npy")
    _ensure_parent(file_path)
    np.save(file_path, array)


def load_numpy_array(path: str | Path) -> np.ndarray:
    """Load a NumPy array from a ``.npy`` file."""
    file_path = _require_existing_file(path)
    if file_path.suffix != ".npy":
        raise ValueError(f"Unsupported NumPy extension for {file_path}; expected .npy")
    return np.load(file_path)
