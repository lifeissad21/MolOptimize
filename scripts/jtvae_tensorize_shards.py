"""Create JT-VAE MolTree tensor shards from a SMILES text file."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

from tqdm import tqdm


def _write_chunk(lines: list[str], path: Path) -> None:
    """Write a temporary SMILES chunk for the external tensorizer."""
    path.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    """Tensorize a SMILES text file into ``*.p`` shards for fast JTNN training."""
    parser = argparse.ArgumentParser(description="Create JT-VAE tensor shards.")
    parser.add_argument("--repo-path", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-size", type=int, default=5000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    repo_path = Path(args.repo_path).resolve()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    if args.shard_size <= 0:
        raise ValueError("--shard-size must be positive")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input SMILES file not found: {input_path}")
    if not repo_path.is_dir():
        raise FileNotFoundError(f"JTNN-VAE repo path not found: {repo_path}")

    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.glob("*.p")) and not args.overwrite:
        raise FileExistsError(f"Tensor shards already exist in {output_dir}; pass --overwrite")

    sys.path.insert(0, str(repo_path))
    preprocess_path = repo_path / "fast_molvae" / "preprocess.py"
    spec = importlib.util.spec_from_file_location("jtvae_fast_preprocess", preprocess_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load JT-VAE preprocess module from {preprocess_path}")
    preprocess_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preprocess_module)
    create_tensor_pickle = preprocess_module.create_tensor_pickle

    lines = [line.strip() for line in input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    total_rows = len(lines)
    shard_index = 0
    print(
        f"Tensorizing {total_rows} molecules into shards of up to {args.shard_size}...",
        flush=True,
    )
    for start in tqdm(
        range(0, total_rows, args.shard_size),
        total=(total_rows + args.shard_size - 1) // args.shard_size,
        desc="JT-VAE tensorize",
        unit="shard",
    ):
        chunk = [line + "\n" for line in lines[start : start + args.shard_size]]
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as temp:
            temp_path = Path(temp.name)
        _write_chunk(chunk, temp_path)
        output_path = output_dir / f"tensor-{shard_index:04d}.p"
        create_tensor_pickle(temp_path, output_path)
        temp_path.unlink(missing_ok=True)
        print(f"Wrote {output_path} with {len(chunk)} molecules", flush=True)
        shard_index += 1

    print(f"Tensorized {total_rows} molecules into {shard_index} shard(s)")


if __name__ == "__main__":
    main()
