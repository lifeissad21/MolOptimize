"""Decode JT-VAE latent vectors with croningp/JTNN-VAE in a subprocess environment."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np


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
        # The repo has hard-coded `.cuda()` calls in `JTNNVAE.decode`. In the
        # subprocess CPU path this local monkeypatch avoids editing external code.
        torch.Tensor.cuda = lambda self, *args, **kwargs: self
    return requested


def _patch_feature_dimensions_from_checkpoint(state_dict: dict[str, Any], hidden_size: int) -> None:
    """Patch fast_jtnn feature constants to match the selected checkpoint."""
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
    _patch_feature_dimensions_from_checkpoint(state_dict, hidden_size)
    vocab = Vocab([line.strip() for line in vocab_path.open("r", encoding="utf-8") if line.strip()])

    # Actual repo constructor and decoder: JTNNVAE(...), model.decode(z_tree, z_mol, prob_decode).
    model = JTNNVAE(
        vocab,
        hidden_size=hidden_size,
        latent_size=tree_dim + graph_dim,
        depthT=20,
        depthG=3,
    )
    model.load_state_dict(state_dict)
    model.to(torch_device)
    model.eval()
    print(f"loaded vocab path: {vocab_path}")
    print(f"loaded model path: {model_path}")
    print(f"inferred hidden_size={hidden_size} tree_dim={tree_dim} graph_dim={graph_dim}")
    return torch, model, torch_device, tree_dim, graph_dim


def _resolve_split_dims(
    z: np.ndarray,
    inferred_tree_dim: int,
    inferred_graph_dim: int,
    tree_dim_arg: int | None,
    graph_dim_arg: int | None,
) -> tuple[int, int]:
    """Resolve and validate latent split dimensions."""
    tree_dim = inferred_tree_dim if tree_dim_arg is None else int(tree_dim_arg)
    graph_dim = inferred_graph_dim if graph_dim_arg is None else int(graph_dim_arg)
    if tree_dim <= 0 or graph_dim <= 0:
        raise ValueError("tree_dim and graph_dim must be positive")
    if tree_dim + graph_dim != z.shape[1]:
        raise ValueError(
            "Latent width does not match tree_dim + graph_dim: "
            f"{z.shape[1]} vs {tree_dim} + {graph_dim}"
        )
    return tree_dim, graph_dim


def decode_file(args: argparse.Namespace) -> None:
    """Decode a latent .npy matrix to a CSV."""
    repo_path = Path(args.repo_path)
    model_path = Path(args.model_path)
    vocab_path = Path(args.vocab_path)
    input_path = Path(args.input)
    output_path = Path(args.output)

    torch, model, device, inferred_tree_dim, inferred_graph_dim = _load_model(
        repo_path, model_path, vocab_path, args.device
    )
    z = np.load(input_path).astype(np.float32)
    if z.ndim != 2:
        raise ValueError(f"Input latent array must be 2D, got shape {z.shape}")
    tree_dim, graph_dim = _resolve_split_dims(
        z, inferred_tree_dim, inferred_graph_dim, args.tree_dim, args.graph_dim
    )
    print(f"latent input shape: {z.shape}")

    rows: list[dict[str, Any]] = []
    successes = 0
    for index, row in enumerate(z):
        try:
            z_tree = torch.tensor(row[:tree_dim].reshape(1, tree_dim), dtype=torch.float32, device=device)
            z_graph = torch.tensor(
                row[tree_dim : tree_dim + graph_dim].reshape(1, graph_dim),
                dtype=torch.float32,
                device=device,
            )
            with torch.no_grad():
                smiles = model.decode(z_tree, z_graph, prob_decode=False)
            if smiles is None:
                rows.append(
                    {
                        "candidate_id": f"candidate_{index:06d}",
                        "smiles": "",
                        "decode_success": False,
                        "error": "decoder returned None",
                    }
                )
            else:
                rows.append(
                    {
                        "candidate_id": f"candidate_{index:06d}",
                        "smiles": str(smiles),
                        "decode_success": True,
                        "error": "",
                    }
                )
                successes += 1
        except Exception as exc:
            rows.append(
                {
                    "candidate_id": f"candidate_{index:06d}",
                    "smiles": "",
                    "decode_success": False,
                    "error": str(exc)[:300],
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["candidate_id", "smiles", "decode_success", "error"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"number attempted: {len(z)}")
    print(f"number decoded successfully: {successes}")
    print(f"output path: {output_path}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Decode latents with croningp/JTNN-VAE.")
    parser.add_argument("--repo-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--vocab-path", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tree-dim", type=int, default=None)
    parser.add_argument("--graph-dim", type=int, default=None)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    decode_file(args)


if __name__ == "__main__":
    main()
