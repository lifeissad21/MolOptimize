"""Encode SMILES with the croningp/JTNN-VAE backend in a subprocess environment."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm


def _warn(message: str) -> None:
    """Print a backend warning to stderr."""
    print(f"WARNING: {message}", file=sys.stderr)


def _add_repo_to_path(repo_path: Path) -> None:
    """Expose the external JTNN-VAE repo to this backend process."""
    if not repo_path.is_dir():
        raise FileNotFoundError(f"JTNN-VAE repo path not found: {repo_path}")
    sys.path.insert(0, str(repo_path))
    print(f"loaded repo path: {repo_path}")


def _load_state_dict(torch: Any, model_path: Path, device: str) -> dict[str, Any]:
    """Load a PyTorch state_dict from a JTNN-VAE checkpoint."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"JTNN-VAE checkpoint not found: {model_path}. "
            "Pass --model-path pointing to an existing checkpoint, for example "
            "external/JTNN-VAE/fast_molvae/moses-h450z56/model.iter-400000."
        )
    try:
        checkpoint = torch.load(model_path, map_location=torch.device(device), weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=torch.device(device))

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise ValueError(f"Unsupported checkpoint format at {model_path}")
    return {key.removeprefix("module."): value for key, value in state_dict.items()}


def _infer_architecture(state_dict: dict[str, Any]) -> tuple[int, int, int]:
    """Infer hidden size, tree latent dim, and graph latent dim from checkpoint tensors."""
    hidden_size = None
    tree_dim = None
    graph_dim = None
    for key, value in state_dict.items():
        if key.endswith("embedding.weight") and getattr(value, "ndim", 0) == 2:
            hidden_size = int(value.shape[1])
        if key == "T_mean.weight" and getattr(value, "ndim", 0) == 2:
            tree_dim = int(value.shape[0])
        if key == "G_mean.weight" and getattr(value, "ndim", 0) == 2:
            graph_dim = int(value.shape[0])

    if hidden_size is None:
        raise ValueError("Could not infer hidden_size from checkpoint embedding weights")
    if tree_dim is None or graph_dim is None:
        raise ValueError("Could not infer tree/graph latent dimensions from checkpoint")
    return hidden_size, tree_dim, graph_dim


def _configure_device(torch: Any, device: str) -> Any:
    """Configure old JTNN-VAE CUDA helper behavior for this backend process."""
    requested = torch.device(device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested but torch.cuda.is_available() is false")

    import fast_jtnn.nnutils as nnutils

    nnutils.use_cuda = requested.type == "cuda"
    if requested.type == "cpu":
        # The repo contains a few hard-coded `.cuda()` calls in decode-related
        # paths. In this subprocess we make them no-ops for CPU execution instead
        # of modifying the external architecture code.
        torch.Tensor.cuda = lambda self, *args, **kwargs: self
    return requested


def _patch_feature_dimensions_from_checkpoint(state_dict: dict[str, Any], hidden_size: int) -> None:
    """Patch fast_jtnn feature constants to match the selected checkpoint.

    Older bundled checkpoints use the original 23-element feature layout, while
    checkpoints trained with the local Python 3 port use its wider element list.
    We infer the feature dimensions from the checkpoint and patch module
    constants before constructing ``JTNNVAE``.
    """
    import fast_jtnn.jtmpn as jtmpn_module
    import fast_jtnn.mpn as mpn_module

    legacy_elem_list = [
        "C",
        "N",
        "O",
        "S",
        "F",
        "Si",
        "P",
        "Cl",
        "Br",
        "Mg",
        "Na",
        "Ca",
        "Fe",
        "As",
        "Al",
        "I",
        "B",
        "V",
        "K",
        "Tl",
        "Yb",
        "Sb",
        "Sn",
    ]

    mpn_atom_dim = int(state_dict["mpn.W_o.weight"].shape[1]) - hidden_size
    mpn_bond_dim = int(state_dict["mpn.W_i.weight"].shape[1]) - mpn_atom_dim
    jtmpn_atom_dim = int(state_dict["jtmpn.W_o.weight"].shape[1]) - hidden_size
    jtmpn_bond_dim = int(state_dict["jtmpn.W_i.weight"].shape[1]) - jtmpn_atom_dim

    mpn_elem_count = mpn_atom_dim - (6 + 5 + 4 + 1)
    jtmpn_elem_count = jtmpn_atom_dim - (6 + 5 + 1)
    if mpn_elem_count != jtmpn_elem_count:
        raise ValueError(
            "Could not infer a consistent JT-VAE element vocabulary size from checkpoint: "
            f"MPN={mpn_elem_count}, JTMPN={jtmpn_elem_count}"
        )
    if mpn_elem_count == len(mpn_module.ELEM_LIST):
        elem_list = list(mpn_module.ELEM_LIST)
    elif mpn_elem_count == len(legacy_elem_list):
        elem_list = legacy_elem_list
    else:
        raise ValueError(
            "Unsupported JT-VAE checkpoint feature layout. Inferred "
            f"{mpn_elem_count} elements, but the local backend supports "
            f"{len(mpn_module.ELEM_LIST)}-element and {len(legacy_elem_list)}-element layouts."
        )

    mpn_module.ELEM_LIST = elem_list
    mpn_module.ATOM_FDIM = mpn_atom_dim
    mpn_module.BOND_FDIM = mpn_bond_dim
    jtmpn_module.ELEM_LIST = elem_list
    jtmpn_module.ATOM_FDIM = jtmpn_atom_dim
    jtmpn_module.BOND_FDIM = jtmpn_bond_dim
    print(
        "patched feature dims from checkpoint: "
        f"mpn_atom={mpn_atom_dim} mpn_bond={mpn_bond_dim} "
        f"jtmpn_atom={jtmpn_atom_dim} jtmpn_bond={jtmpn_bond_dim}"
    )


def _load_model(repo_path: Path, model_path: Path, vocab_path: Path, device: str):
    """Load Vocab and JTNNVAE using actual croningp/JTNN-VAE classes."""
    _add_repo_to_path(repo_path)
    import torch
    from fast_jtnn import JTNNVAE, Vocab

    torch_device = _configure_device(torch, device)
    state_dict = _load_state_dict(torch, model_path, device)
    hidden_size, tree_dim, graph_dim = _infer_architecture(state_dict)
    latent_size = tree_dim + graph_dim
    _patch_feature_dimensions_from_checkpoint(state_dict, hidden_size)
    vocab = Vocab([line.strip() for line in vocab_path.open("r", encoding="utf-8") if line.strip()])

    # Actual repo constructor: JTNNVAE(vocab, hidden_size, latent_size, depthT, depthG).
    # The fast_molvae training script defaults to depthT=20 and depthG=3; depth
    # affects message passing iterations and is not represented in state_dict.
    model = JTNNVAE(vocab, hidden_size=hidden_size, latent_size=latent_size, depthT=20, depthG=3)
    model.load_state_dict(state_dict)
    model.to(torch_device)
    model.eval()
    print(f"loaded vocab path: {vocab_path}")
    print(f"loaded model path: {model_path}")
    print(f"inferred hidden_size={hidden_size} tree_dim={tree_dim} graph_dim={graph_dim}")
    return torch, model, vocab, torch_device, tree_dim, graph_dim


def _encode_batch(torch: Any, model: Any, vocab: Any, smiles_batch: list[str], device: Any):
    """Encode a valid batch using MolTree, tensorize, model.encode, T_mean, and G_mean."""
    from fast_jtnn import MolTree
    from fast_jtnn.datautils import tensorize

    trees = [MolTree(smiles) for smiles in smiles_batch]
    tree_batch, jtenc_holder, mpn_holder = tensorize(trees, vocab, assm=False)
    good_positions = [index for index, tree in enumerate(tree_batch) if not tree.out_of_vocab]
    if not good_positions:
        return {}, ["out_of_vocab"] * len(smiles_batch)

    with torch.no_grad():
        tree_vecs, _, mol_vecs = model.encode(jtenc_holder, mpn_holder)
        tree_mean = model.T_mean(tree_vecs)
        graph_mean = model.G_mean(mol_vecs)
        combined = torch.cat([tree_mean, graph_mean], dim=1).detach().cpu().numpy().astype(np.float32)

    encoded_by_position = {position: combined[offset] for offset, position in enumerate(good_positions)}
    errors = ["" if index in encoded_by_position else "out_of_vocab" for index in range(len(smiles_batch))]
    return encoded_by_position, errors


def _prevalidate_jtvae_smiles(smiles_list: list[str]) -> tuple[list[int], list[str]]:
    """Return JTNN-compatible row indices and row-level validation errors."""
    from fast_jtnn import MolTree
    from rdkit import RDLogger

    RDLogger.logger().setLevel(RDLogger.CRITICAL)
    compatible_indices: list[int] = []
    row_errors = [""] * len(smiles_list)
    print(f"Prevalidating {len(smiles_list)} molecules for JTNN tree decomposition...", flush=True)
    for index, smiles in tqdm(enumerate(smiles_list), total=len(smiles_list), desc="JTNN prevalidation", unit="mol"):
        try:
            MolTree(smiles)
            compatible_indices.append(index)
        except Exception as exc:
            row_errors[index] = f"jtvae_incompatible: {exc}"
    skipped = len(smiles_list) - len(compatible_indices)
    print(
        f"JTNN prevalidation complete: compatible={len(compatible_indices)} skipped={skipped}",
        flush=True,
    )
    return compatible_indices, row_errors


def encode_file(args: argparse.Namespace) -> None:
    """Encode an input CSV file to a latent .npy matrix."""
    repo_path = Path(args.repo_path)
    model_path = Path(args.model_path)
    vocab_path = Path(args.vocab_path)
    input_path = Path(args.input)
    output_path = Path(args.output)
    diagnostics_path = (
        Path(args.diagnostics_output)
        if args.diagnostics_output is not None
        else output_path.with_suffix(".diagnostics.csv")
    )

    torch, model, vocab, device, inferred_tree_dim, inferred_graph_dim = _load_model(
        repo_path, model_path, vocab_path, args.device
    )
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "smiles" not in reader.fieldnames:
            raise ValueError(f"Input CSV must contain a smiles column: {input_path}")
        smiles_list = [str(row.get("smiles") or "") for row in reader]
    print(f"Number of input molecules: {len(smiles_list)}", flush=True)

    results: list[np.ndarray | None] = [None] * len(smiles_list)
    compatible_indices, row_errors = _prevalidate_jtvae_smiles(smiles_list)
    successes = 0
    print(
        f"Encoding {len(compatible_indices)} JTNN-compatible molecules "
        f"in batches of {args.batch_size}...",
        flush=True,
    )
    for start in tqdm(
        range(0, len(compatible_indices), args.batch_size),
        total=(len(compatible_indices) + args.batch_size - 1) // args.batch_size,
        desc="JT-VAE encode",
        unit="batch",
    ):
        batch_indices = compatible_indices[start : start + args.batch_size]
        batch = [smiles_list[index] for index in batch_indices]
        try:
            encoded_by_position, errors = _encode_batch(torch, model, vocab, batch, device)
        except Exception as exc:
            for offset, smiles in enumerate(batch):
                row_index = batch_indices[offset]
                try:
                    encoded_by_position, errors = _encode_batch(torch, model, vocab, [smiles], device)
                    if 0 in encoded_by_position:
                        results[row_index] = encoded_by_position[0]
                        successes += 1
                    else:
                        row_errors[row_index] = errors[0] or str(exc)
                        _warn(f"failed to encode row {row_index}: {row_errors[row_index]}")
                except Exception as row_exc:
                    row_errors[row_index] = str(row_exc)
                    _warn(f"failed to encode row {row_index} ({smiles}): {row_exc}")
            continue

        for offset, error in enumerate(errors):
            row_index = batch_indices[offset]
            if offset in encoded_by_position:
                results[row_index] = encoded_by_position[offset]
                successes += 1
            else:
                row_errors[row_index] = error
                _warn(f"failed to encode row {row_index} ({batch[offset]}): {error}")

    first_success = next((row for row in results if row is not None), None)
    if first_success is None:
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        with diagnostics_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["row_index", "smiles", "encoded", "error"])
            writer.writeheader()
            for index, smiles in enumerate(smiles_list):
                writer.writerow(
                    {
                        "row_index": index,
                        "smiles": smiles,
                        "encoded": False,
                        "error": row_errors[index] or "not_encoded",
                    }
                )
        raise RuntimeError("No molecules could be encoded; no latent dimension could be established")

    latent_dim = int(first_success.shape[0]) if first_success is not None else inferred_tree_dim + inferred_graph_dim
    output = np.full((len(smiles_list), latent_dim), np.nan, dtype=np.float32)
    for index, row in enumerate(results):
        if row is not None:
            output[index] = row.astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, output)
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    with diagnostics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_index", "smiles", "encoded", "error"])
        writer.writeheader()
        for index, smiles in enumerate(smiles_list):
            writer.writerow(
                {
                    "row_index": index,
                    "smiles": smiles,
                    "encoded": results[index] is not None,
                    "error": row_errors[index],
                }
            )
    metadata_path = output_path.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(
            {
                "combine_method": "concat",
                "tree_dim": inferred_tree_dim,
                "graph_dim": inferred_graph_dim,
                "total_dim": inferred_tree_dim + inferred_graph_dim,
                "latent_shape": list(output.shape),
                "successfully_encoded": successes,
                "failed_to_encode": len(smiles_list) - successes,
                "diagnostics_path": str(diagnostics_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Number successfully encoded: {successes}", flush=True)
    print(f"Number skipped/failed: {len(smiles_list) - successes}", flush=True)
    print(f"Latent shape: {output.shape}", flush=True)
    print(f"Output path: {output_path}", flush=True)
    print(f"Metadata path: {metadata_path}", flush=True)
    print(f"Diagnostics path: {diagnostics_path}", flush=True)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Encode SMILES with croningp/JTNN-VAE.")
    parser.add_argument("--repo-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--vocab-path", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--diagnostics-output")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    encode_file(args)


if __name__ == "__main__":
    main()
