"""Molecule loading, cleaning, canonicalization, and filtering utilities."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import polars as pl
from rdkit import Chem
from rdkit.Chem import Descriptors

from src.io_utils import load_yaml, save_dataframe


def load_smi(path: str | Path) -> list[dict[str, str]]:
    """Load molecule records from a whitespace-delimited SMILES file.

    The first column is interpreted as SMILES and the optional second column as
    the molecule ID. Blank lines are ignored.

    Args:
        path: Path to a ``.smi`` file.

    Returns:
        Records with ``molecule_id``, ``smiles``, and ``source`` fields.

    Raises:
        FileNotFoundError: If the input file does not exist.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"SMI file not found: {file_path}")

    records: list[dict[str, str]] = []
    generated_id = 0
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            columns = stripped.split()
            if len(columns) > 1:
                molecule_id = columns[1]
            else:
                molecule_id = f"mol_{generated_id:06d}"
                generated_id += 1
            records.append(
                {
                    "molecule_id": molecule_id,
                    "smiles": columns[0],
                    "source": str(file_path),
                }
            )
    return records


def load_sdf(path: str | Path) -> list[dict[str, str]]:
    """Load valid molecule records from an SDF file.

    Args:
        path: Path to an ``.sdf`` file.

    Returns:
        Records with ``molecule_id``, canonical ``smiles``, and ``source`` fields.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: If RDKit cannot open the SDF file.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"SDF file not found: {file_path}")

    supplier = Chem.SDMolSupplier(str(file_path), sanitize=True, removeHs=False)
    if supplier is None:
        raise ValueError(f"Could not open SDF file: {file_path}")

    records: list[dict[str, str]] = []
    for index, mol in enumerate(supplier):
        if mol is None:
            continue
        molecule_id = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        if not molecule_id:
            molecule_id = f"mol_{index:06d}"
        smiles = Chem.MolToSmiles(mol, canonical=True)
        records.append(
            {
                "molecule_id": molecule_id,
                "smiles": smiles,
                "source": str(file_path),
            }
        )
    return records


def load_csv(path: str | Path) -> list[dict[str, str]]:
    """Load molecule records from a CSV whose first column is ``smiles``.

    Additional columns are allowed and retained in each returned record. Quoted
    multiline SMILES cells are parsed with Python's CSV reader and stripped
    before preprocessing.

    Args:
        path: Path to a ``.csv`` file.

    Returns:
        Records with at least ``molecule_id``, ``smiles``, and ``source`` fields.

    Raises:
        FileNotFoundError: If the input file does not exist.
        ValueError: If the CSV is empty or the first column is not ``smiles``.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    records: list[dict[str, str]] = []
    with file_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if not fieldnames:
            raise ValueError(f"CSV file is empty or missing a header: {file_path}")

        first_column = fieldnames[0].strip().removeprefix("\ufeff")
        if first_column.lower() != "smiles":
            raise ValueError(
                f"CSV file {file_path} must have 'smiles' as the first column; "
                f"found '{fieldnames[0]}'"
            )

        for index, row in enumerate(reader):
            smiles = str(row.get(fieldnames[0]) or "").strip()
            molecule_id = str(row.get("molecule_id") or row.get("id") or f"mol_{index:06d}")
            record = {
                str(key).strip().removeprefix("\ufeff"): "" if value is None else str(value).strip()
                for key, value in row.items()
                if key is not None
            }
            record.update(
                {
                    "molecule_id": molecule_id,
                    "smiles": smiles,
                    "source": str(file_path),
                }
            )
            records.append(record)

    return records


def mol_from_smiles(smiles: str) -> Chem.Mol | None:
    """Parse and sanitize a SMILES string.

    Args:
        smiles: Input SMILES.

    Returns:
        Sanitized RDKit molecule, or ``None`` if parsing or sanitization fails.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip(), sanitize=True)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return mol


def canonicalize_smiles(smiles: str) -> str | None:
    """Return canonical RDKit SMILES for a valid input SMILES string.

    Args:
        smiles: Input SMILES.

    Returns:
        Canonical SMILES, or ``None`` if invalid.
    """
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def keep_largest_fragment(mol: Chem.Mol) -> Chem.Mol | None:
    """Keep the largest disconnected fragment by heavy atom count.

    Args:
        mol: Input RDKit molecule.

    Returns:
        Largest fragment molecule, or ``None`` if no fragments are available.
    """
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not fragments:
        return None
    return max(fragments, key=lambda fragment: fragment.GetNumHeavyAtoms())


def has_allowed_atoms(mol: Chem.Mol, allowed_atoms: set[str]) -> bool:
    """Check whether all atoms in a molecule are in an allowed element set."""
    return all(atom.GetSymbol() in allowed_atoms for atom in mol.GetAtoms())


def passes_basic_filters(
    mol: Chem.Mol,
    min_mw: float,
    max_mw: float,
    min_heavy_atoms: int,
    max_heavy_atoms: int,
    allowed_atoms: set[str],
    max_abs_formal_charge: int,
) -> bool:
    """Return whether a molecule passes basic size, atom, and charge filters."""
    molecular_weight = Descriptors.MolWt(mol)
    heavy_atoms = mol.GetNumHeavyAtoms()
    formal_charge = Chem.GetFormalCharge(mol)

    return (
        min_mw <= molecular_weight <= max_mw
        and min_heavy_atoms <= heavy_atoms <= max_heavy_atoms
        and has_allowed_atoms(mol, allowed_atoms)
        and abs(formal_charge) <= max_abs_formal_charge
    )


def _filter_reason(
    mol: Chem.Mol,
    min_mw: float,
    max_mw: float,
    min_heavy_atoms: int,
    max_heavy_atoms: int,
    allowed_atoms: set[str],
    max_abs_formal_charge: int,
) -> str:
    """Return the first basic filter failure reason, or ``ok``."""
    molecular_weight = Descriptors.MolWt(mol)
    if not min_mw <= molecular_weight <= max_mw:
        return "molecular_weight_out_of_range"

    heavy_atoms = mol.GetNumHeavyAtoms()
    if not min_heavy_atoms <= heavy_atoms <= max_heavy_atoms:
        return "heavy_atom_count_out_of_range"

    if not has_allowed_atoms(mol, allowed_atoms):
        return "disallowed_atoms"

    if abs(Chem.GetFormalCharge(mol)) > max_abs_formal_charge:
        return "formal_charge_out_of_range"

    return "ok"


def preprocess_records(records: list[dict[str, Any]], config: dict[str, Any]) -> pl.DataFrame:
    """Clean, canonicalize, deduplicate, and filter molecule records.

    Args:
        records: Input records containing at least ``molecule_id`` and ``smiles``.
        config: Preprocessing settings.

    Returns:
        Polars DataFrame with ``molecule_id``, ``smiles``, ``canonical_smiles``,
        ``source``, ``valid``, and ``filter_reason``. By default this contains
        valid records only. Set ``include_invalid: true`` in config to retain all
        records with failure reasons.
    """
    allowed_atoms = set(config.get("allowed_atoms", []))
    if not allowed_atoms:
        raise ValueError("preprocessing config must define a non-empty allowed_atoms list")

    min_mw = float(config.get("min_mw", 0.0))
    max_mw = float(config.get("max_mw", float("inf")))
    min_heavy_atoms = int(config.get("min_heavy_atoms", 0))
    max_heavy_atoms = int(config.get("max_heavy_atoms", 1_000_000))
    max_abs_formal_charge = int(config.get("max_abs_formal_charge", 1_000_000))
    keep_largest = bool(config.get("keep_largest_fragment", True))
    remove_duplicates = bool(config.get("remove_duplicates", True))
    include_invalid = bool(config.get("include_invalid", False))

    output_records: list[dict[str, Any]] = []
    seen_canonical_smiles: set[str] = set()

    for index, record in enumerate(records):
        molecule_id = str(record.get("molecule_id") or f"mol_{index:06d}")
        smiles = str(record.get("smiles") or "")
        source = str(record.get("source") or "")
        output_record: dict[str, Any] = {
            "molecule_id": molecule_id,
            "smiles": smiles,
            "canonical_smiles": None,
            "source": source,
            "valid": False,
            "filter_reason": "invalid_smiles",
        }

        mol = mol_from_smiles(smiles)
        if mol is None:
            output_records.append(output_record)
            continue

        if keep_largest:
            mol = keep_largest_fragment(mol)
            if mol is None:
                output_record["filter_reason"] = "no_fragments"
                output_records.append(output_record)
                continue

        canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        output_record["canonical_smiles"] = canonical_smiles

        reason = _filter_reason(
            mol,
            min_mw=min_mw,
            max_mw=max_mw,
            min_heavy_atoms=min_heavy_atoms,
            max_heavy_atoms=max_heavy_atoms,
            allowed_atoms=allowed_atoms,
            max_abs_formal_charge=max_abs_formal_charge,
        )
        if reason != "ok":
            output_record["filter_reason"] = reason
            output_records.append(output_record)
            continue

        if remove_duplicates and canonical_smiles in seen_canonical_smiles:
            output_record["filter_reason"] = "duplicate"
            output_records.append(output_record)
            continue

        seen_canonical_smiles.add(canonical_smiles)
        output_record["valid"] = True
        output_record["filter_reason"] = "ok"
        output_records.append(output_record)

    df = pl.DataFrame(
        output_records,
        schema=["molecule_id", "smiles", "canonical_smiles", "source", "valid", "filter_reason"],
    )
    if include_invalid:
        return df
    return df.filter(pl.col("valid"))


def _load_records_from_path(path: str | Path) -> list[dict[str, str]]:
    """Load molecule records from a supported file extension."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".smi":
        return load_smi(file_path)
    if suffix == ".csv":
        return load_csv(file_path)
    if suffix == ".sdf":
        return load_sdf(file_path)
    raise ValueError(f"Unsupported molecule file extension for {file_path}; expected .smi, .csv, or .sdf")


def main() -> None:
    """Run molecule preprocessing from the command line."""
    parser = argparse.ArgumentParser(description="Preprocess molecular SMILES or SDF files.")
    parser.add_argument("--input", required=True, nargs="+", help="Input .smi, .csv, or .sdf file(s).")
    parser.add_argument("--output", required=True, help="Output CSV or TSV path.")
    parser.add_argument("--config", required=True, help="Preprocessing YAML config path.")
    parser.add_argument(
        "--include-invalid",
        action="store_true",
        help="Write all records, including invalid and filtered molecules.",
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    if args.include_invalid:
        config["include_invalid"] = True

    records: list[dict[str, str]] = []
    for input_path in args.input:
        records.extend(_load_records_from_path(input_path))
    if not records:
        raise ValueError("No molecule records were loaded from the provided input file(s).")

    max_records = config.get("max_records")
    if max_records is not None:
        max_records = int(max_records)
        if max_records <= 0:
            raise ValueError("preprocessing config max_records must be a positive integer when set")
        records = records[:max_records]

    df = preprocess_records(records, config)
    save_dataframe(df, args.output)


if __name__ == "__main__":
    main()
