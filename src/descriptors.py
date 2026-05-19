"""RDKit molecular descriptor utilities."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors

from src.io_utils import load_dataframe, save_dataframe


DESCRIPTOR_COLUMNS = [
    "qed",
    "logp",
    "mol_weight",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "heavy_atoms",
    "formal_charge",
    "ring_count",
    "aromatic_ring_count",
]


def compute_descriptors_from_mol(mol: Chem.Mol) -> dict[str, float | int]:
    """Compute a standard set of RDKit molecular descriptors.

    Args:
        mol: Sanitized RDKit molecule.

    Returns:
        Descriptor dictionary with stable column names.

    Raises:
        ValueError: If ``mol`` is ``None``.
    """
    if mol is None:
        raise ValueError("Cannot compute descriptors for None molecule")

    return {
        "qed": float(QED.qed(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "mol_weight": float(Descriptors.MolWt(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
        "hba": int(rdMolDescriptors.CalcNumHBA(mol)),
        "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "formal_charge": int(Chem.GetFormalCharge(mol)),
        "ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
        "aromatic_ring_count": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
    }


def compute_descriptors_from_smiles(smiles: str) -> dict[str, float | int] | None:
    """Compute descriptors from a SMILES string.

    Args:
        smiles: Input SMILES.

    Returns:
        Descriptor dictionary, or ``None`` if parsing or descriptor calculation fails.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip(), sanitize=True)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return compute_descriptors_from_mol(mol)
    except Exception:
        return None


def estimate_sa_score(smiles: str) -> float | None:
    """Placeholder for synthetic accessibility score estimation.

    Args:
        smiles: Input SMILES.

    Raises:
        NotImplementedError: Always, until a real SA score implementation is connected.
    """
    raise NotImplementedError(
        "SA score requires a known implementation such as RDKit Contrib sascorer.py. "
        "Connect it explicitly before use."
    )


def add_descriptors_to_dataframe(
    df: pl.DataFrame,
    smiles_col: str = "canonical_smiles",
) -> pl.DataFrame:
    """Append RDKit descriptor columns to a DataFrame.

    Invalid SMILES or descriptor failures produce ``NaN`` descriptor values for
    that row rather than raising.

    Args:
        df: Input DataFrame.
        smiles_col: Column containing canonical SMILES strings.

    Returns:
        Copy of the input DataFrame with descriptor columns appended.

    Raises:
        ValueError: If ``smiles_col`` is not present.
    """
    if smiles_col not in df.columns:
        raise ValueError(f"Input DataFrame must contain column '{smiles_col}'")

    descriptor_rows: list[dict[str, Any]] = []
    for smiles in df.get_column(smiles_col).to_list():
        descriptors = compute_descriptors_from_smiles(smiles)
        if descriptors is None:
            descriptor_rows.append({column: np.nan for column in DESCRIPTOR_COLUMNS})
        else:
            descriptor_rows.append(descriptors)

    descriptor_df = pl.DataFrame(descriptor_rows, schema=DESCRIPTOR_COLUMNS)
    return df.hstack(descriptor_df)


def main() -> None:
    """Run descriptor calculation from the command line."""
    parser = argparse.ArgumentParser(description="Compute RDKit descriptors for a molecule table.")
    parser.add_argument("--input", required=True, help="Input CSV or TSV containing canonical_smiles.")
    parser.add_argument("--output", required=True, help="Output CSV or TSV with appended descriptors.")
    parser.add_argument(
        "--smiles-col",
        default="canonical_smiles",
        help="Column containing SMILES strings. Defaults to canonical_smiles.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    df = load_dataframe(input_path)
    if args.smiles_col not in df.columns:
        raise ValueError(f"Input file {input_path} must contain column '{args.smiles_col}'")
    descriptor_df = add_descriptors_to_dataframe(df, smiles_col=args.smiles_col)
    save_dataframe(descriptor_df, output_path)


if __name__ == "__main__":
    main()
