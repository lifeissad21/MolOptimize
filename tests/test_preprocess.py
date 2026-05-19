"""Tests for molecule preprocessing utilities."""

import subprocess
import sys

import pandas as pd

from src.preprocess import canonicalize_smiles, load_csv, mol_from_smiles, preprocess_records


def _test_config(**overrides):
    config = {
        "min_mw": 0,
        "max_mw": 600,
        "min_heavy_atoms": 1,
        "max_heavy_atoms": 80,
        "allowed_atoms": ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"],
        "max_abs_formal_charge": 2,
        "keep_largest_fragment": True,
        "remove_duplicates": True,
    }
    config.update(overrides)
    return config


def test_cco_canonicalizes_successfully():
    """CCO should produce a canonical RDKit SMILES."""
    assert canonicalize_smiles("CCO") == "CCO"


def test_invalid_smiles_returns_none():
    """Invalid fake SMILES should not produce a molecule."""
    assert mol_from_smiles("not_a_smiles") is None
    assert canonicalize_smiles("not_a_smiles") is None


def test_duplicates_are_removed():
    """Duplicate canonical molecules should be excluded by default."""
    records = [
        {"molecule_id": "ethanol_1", "smiles": "CCO", "source": "memory"},
        {"molecule_id": "ethanol_2", "smiles": "OCC", "source": "memory"},
        {"molecule_id": "benzene", "smiles": "c1ccccc1", "source": "memory"},
    ]

    df = preprocess_records(records, _test_config())

    assert list(df["canonical_smiles"]) == ["CCO", "c1ccccc1"]


def test_molecules_outside_filter_ranges_are_excluded():
    """Molecules failing configured ranges should not appear in valid-only output."""
    records = [
        {"molecule_id": "ethanol", "smiles": "CCO", "source": "memory"},
        {"molecule_id": "benzene", "smiles": "c1ccccc1", "source": "memory"},
    ]

    df = preprocess_records(records, _test_config(min_heavy_atoms=5))

    assert list(df["molecule_id"]) == ["benzene"]


def test_include_invalid_retains_failure_reasons():
    """Invalid, duplicate, and disconnected salt records should retain reasons when requested."""
    records = [
        {"molecule_id": "ethanol", "smiles": "CCO", "source": "memory"},
        {"molecule_id": "ethanol_dup", "smiles": "OCC", "source": "memory"},
        {"molecule_id": "bad", "smiles": "not_a_smiles", "source": "memory"},
        {"molecule_id": "salt", "smiles": "CCO.Cl", "source": "memory"},
    ]

    df = preprocess_records(records, _test_config(include_invalid=True))

    reasons = dict(zip(df["molecule_id"], df["filter_reason"]))
    assert reasons["ethanol"] == "ok"
    assert reasons["ethanol_dup"] == "duplicate"
    assert reasons["bad"] == "invalid_smiles"
    assert reasons["salt"] == "duplicate"


def test_load_csv_accepts_multiline_smiles_and_extra_columns(tmp_path):
    """ZINC-style CSV files can contain quoted SMILES cells with embedded newlines."""
    input_path = tmp_path / "zinc.csv"
    input_path.write_text(
        "\n".join(
            [
                "smiles,logP,qed,SAS",
                '"CC(C)(C)c1ccc2occ(CC(=O)Nc3ccccc3F)c2c1',
                '",5.0506,0.702012232801,2.0840945720726807',
            ]
        ),
        encoding="utf-8",
    )

    records = load_csv(input_path)

    assert len(records) == 1
    assert records[0]["smiles"] == "CC(C)(C)c1ccc2occ(CC(=O)Nc3ccccc3F)c2c1"
    assert records[0]["logP"] == "5.0506"
    assert records[0]["qed"] == "0.702012232801"


def test_cli_processes_tiny_smi_file(tmp_path):
    """The CLI should process a tiny .smi file and write valid-only output."""
    input_path = tmp_path / "molecules.smi"
    output_path = tmp_path / "clean_molecules.csv"
    config_path = tmp_path / "preprocessing.yaml"
    input_path.write_text("CCO ethanol\nc1ccccc1 benzene\nnot_a_smiles bad\n", encoding="utf-8")
    config_path.write_text(
        "\n".join(
            [
                "min_mw: 0",
                "max_mw: 600",
                "min_heavy_atoms: 1",
                "max_heavy_atoms: 80",
                "allowed_atoms: [C, H, N, O, S, P, F, Cl, Br, I]",
                "max_abs_formal_charge: 2",
                "keep_largest_fragment: true",
                "remove_duplicates: true",
            ]
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.preprocess",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--config",
            str(config_path),
        ],
        check=True,
    )

    df = pd.read_csv(output_path)
    assert list(df["molecule_id"]) == ["ethanol", "benzene"]


def test_cli_processes_csv_when_smiles_is_first_column(tmp_path):
    """The CLI should accept CSV input with extra columns after the smiles column."""
    input_path = tmp_path / "molecules.csv"
    output_path = tmp_path / "clean_molecules.csv"
    config_path = tmp_path / "preprocessing.yaml"
    input_path.write_text(
        "\n".join(
            [
                "smiles,logP,qed,SAS",
                '"CCO',
                '",0.1,0.2,1.0',
                '"c1ccccc1',
                '",1.1,0.3,2.0',
                '"not_a_smiles',
                '",2.1,0.4,3.0',
            ]
        ),
        encoding="utf-8",
    )
    config_path.write_text(
        "\n".join(
            [
                "min_mw: 0",
                "max_mw: 600",
                "min_heavy_atoms: 1",
                "max_heavy_atoms: 80",
                "allowed_atoms: [C, H, N, O, S, P, F, Cl, Br, I]",
                "max_abs_formal_charge: 2",
                "keep_largest_fragment: true",
                "remove_duplicates: true",
            ]
        ),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.preprocess",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--config",
            str(config_path),
        ],
        check=True,
    )

    df = pd.read_csv(output_path)
    assert list(df["canonical_smiles"]) == ["CCO", "c1ccccc1"]
