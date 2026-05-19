"""Tests for shared I/O utilities."""

import numpy as np
import pandas as pd
import pytest

from src.io_utils import (
    load_dataframe,
    load_numpy_array,
    load_yaml,
    save_dataframe,
    save_numpy_array,
    save_yaml,
)


def test_save_and_load_yaml_round_trip(tmp_path):
    """Saving and loading YAML should preserve dictionary content."""
    data = {"input": ["a.smi", "b.sdf"], "settings": {"standardize": True, "seed": 42}}
    path = tmp_path / "nested" / "config.yaml"

    save_yaml(data, path)

    assert load_yaml(path) == data


def test_save_and_load_csv_preserves_columns(tmp_path):
    """Saving and loading CSV should preserve column names."""
    df = pd.DataFrame({"smiles": ["CCO", "c1ccccc1"], "score": [1.2, 3.4]})
    path = tmp_path / "tables" / "molecules.csv"

    save_dataframe(df, path)
    loaded = load_dataframe(path)

    assert list(loaded.columns) == list(df.columns)


def test_save_and_load_numpy_array_preserves_shape_and_values(tmp_path):
    """Saving and loading a NumPy array should preserve shape and values."""
    array = np.array([[1.0, 2.0], [3.5, 4.5]], dtype=np.float32)
    path = tmp_path / "arrays" / "latents.npy"

    save_numpy_array(array, path)
    loaded = load_numpy_array(path)

    assert loaded.shape == array.shape
    np.testing.assert_allclose(loaded, array)


def test_missing_file_raises_file_not_found(tmp_path):
    """Loading a missing file should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="File not found"):
        load_yaml(tmp_path / "missing.yaml")
