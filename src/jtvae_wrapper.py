"""JT-VAE wrapper interfaces, subprocess backend, and dummy MVP backend."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from src.io_utils import load_dataframe, load_numpy_array, load_yaml, save_numpy_array


_REAL_JTVAE_MESSAGE = (
    "JTVAEWrapper is only an interface. Use JTVAESubprocessWrapper with a real "
    "JTNN-VAE checkout, model checkpoint, and vocabulary, or use DummyJTVAEWrapper "
    "only for pipeline testing."
)


class JTVAEWrapper:
    """Base JT-VAE interface used by the rest of the project."""

    def encode(self, smiles: list[str]) -> np.ndarray:
        """Encode SMILES into latent vectors."""
        raise NotImplementedError(_REAL_JTVAE_MESSAGE)

    def decode(self, z: np.ndarray) -> list[str]:
        """Decode latent vectors into SMILES."""
        raise NotImplementedError(_REAL_JTVAE_MESSAGE)


def combine_latents(tree_z: np.ndarray, graph_z: np.ndarray) -> np.ndarray:
    """Concatenate tree and molecular graph latent arrays along axis 1."""
    tree = np.asarray(tree_z)
    graph = np.asarray(graph_z)
    if tree.ndim != 2 or graph.ndim != 2:
        raise ValueError(f"tree_z and graph_z must both be 2D; got {tree.shape} and {graph.shape}")
    if tree.shape[0] != graph.shape[0]:
        raise ValueError(
            "tree_z and graph_z must have the same number of rows; "
            f"got {tree.shape[0]} and {graph.shape[0]}"
        )
    return np.concatenate([tree, graph], axis=1).astype(np.float32)


def split_latents(z: np.ndarray, tree_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Split concatenated JT-VAE latents into tree and graph latent arrays."""
    latents = np.asarray(z)
    if latents.ndim != 2:
        raise ValueError(f"z must be a 2D array, got shape {latents.shape}")
    if tree_dim <= 0:
        raise ValueError("tree_dim must be a positive integer")
    if tree_dim >= latents.shape[1]:
        raise ValueError(f"tree_dim {tree_dim} must be smaller than latent width {latents.shape[1]}")
    return latents[:, :tree_dim].astype(np.float32), latents[:, tree_dim:].astype(np.float32)


def load_jtvae_config(path: str | Path = "configs/jtvae.yaml") -> dict[str, Any]:
    """Load a JT-VAE wrapper configuration YAML file."""
    return load_yaml(path)


def _resolve_path(path: str | Path | None, base_dir: Path) -> Path | None:
    """Resolve optional paths relative to a base directory."""
    if path is None:
        return None
    candidate = Path(path)
    return candidate if candidate.is_absolute() else base_dir / candidate


def _require_file(path: Path, label: str) -> None:
    """Raise ``FileNotFoundError`` if a required file is missing."""
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def _require_dir(path: Path, label: str) -> None:
    """Raise ``FileNotFoundError`` if a required directory is missing."""
    if not path.is_dir():
        raise FileNotFoundError(f"{label} not found: {path}")


class JTVAESubprocessWrapper(JTVAEWrapper):
    """File/subprocess adapter for the croningp/JTNN-VAE backend.

    The main project never imports JTNN-VAE internals. Encoding and decoding are
    delegated to scripts that run under the configured Python executable.
    """

    def __init__(
        self,
        repo_path: str | Path,
        model_path: str | Path,
        vocab_path: str | Path,
        python_executable: str = "python",
        encode_script: str | Path | None = None,
        decode_script: str | Path | None = None,
        device: str = "cpu",
        batch_size: int = 32,
        latent_layout: dict[str, Any] | None = None,
    ) -> None:
        """Create a subprocess JT-VAE adapter and validate local paths."""
        project_root = Path.cwd()
        self.repo_path = _resolve_path(repo_path, project_root)
        self.model_path = _resolve_path(model_path, project_root)
        self.vocab_path = _resolve_path(vocab_path, project_root)
        self.encode_script = _resolve_path(encode_script, project_root) if encode_script else None
        self.decode_script = _resolve_path(decode_script, project_root) if decode_script else None
        self.python_executable = python_executable
        self.device = device
        self.batch_size = int(batch_size)
        self.latent_layout = latent_layout or {}

        if self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if self.repo_path is None or self.model_path is None or self.vocab_path is None:
            raise ValueError("repo_path, model_path, and vocab_path are required")
        if self.encode_script is None or self.decode_script is None:
            raise ValueError("encode_script and decode_script are required")

        _require_dir(self.repo_path, "JTNN-VAE repo_path")
        _require_file(self.model_path, "JTNN-VAE model_path")
        _require_file(self.vocab_path, "JTNN-VAE vocab_path")
        _require_file(self.encode_script, "JT-VAE encode_script")
        _require_file(self.decode_script, "JT-VAE decode_script")
        if shutil.which(self.python_executable) is None and not Path(self.python_executable).exists():
            warnings.warn(
                f"Python executable '{self.python_executable}' was not found on PATH. "
                "The subprocess call will fail unless it is otherwise executable.",
                UserWarning,
                stacklevel=2,
            )

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "configs/jtvae.yaml",
        base_dir: str | Path | None = None,
    ) -> "JTVAESubprocessWrapper":
        """Build a subprocess wrapper from ``configs/jtvae.yaml``."""
        config_file = Path(config_path)
        root = Path(base_dir).resolve() if base_dir is not None else config_file.resolve().parent.parent
        config = load_jtvae_config(config_file)
        if config.get("backend") != "subprocess":
            raise ValueError(f"Unsupported JT-VAE backend: {config.get('backend')}")

        scripts = dict(config.get("scripts", {}))
        return cls(
            repo_path=_resolve_path(config.get("repo_path"), root),
            model_path=_resolve_path(config.get("model_path"), root),
            vocab_path=_resolve_path(config.get("vocab_path"), root),
            python_executable=str(config.get("python_executable", "python")),
            encode_script=_resolve_path(scripts.get("encode_script"), root),
            decode_script=_resolve_path(scripts.get("decode_script"), root),
            device=str(config.get("device", "cpu")),
            batch_size=int(config.get("batch_size", 32)),
            latent_layout=dict(config.get("latent_layout", {})),
        )

    def _run_subprocess(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        """Run a backend subprocess and raise a detailed error on failure."""
        completed = subprocess.run(args, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                "JT-VAE backend subprocess failed with exit code "
                f"{completed.returncode}\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )
        return completed

    def encode(self, smiles: list[str]) -> np.ndarray:
        """Encode a non-empty SMILES list by calling the encode backend script."""
        if not isinstance(smiles, list) or not smiles or not all(isinstance(s, str) for s in smiles):
            raise ValueError("smiles must be a non-empty list of strings")

        with tempfile.TemporaryDirectory(prefix="jtvae_encode_") as tmpdir:
            input_path = Path(tmpdir) / "input.csv"
            output_path = Path(tmpdir) / "latents.npy"
            pl.DataFrame({"smiles": smiles}).write_csv(input_path)
            args = [
                self.python_executable,
                str(self.encode_script),
                "--repo-path",
                str(self.repo_path),
                "--model-path",
                str(self.model_path),
                "--vocab-path",
                str(self.vocab_path),
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--device",
                self.device,
                "--batch-size",
                str(self.batch_size),
            ]
            self._run_subprocess(args)
            latents = np.load(output_path).astype(np.float32)

        if latents.ndim != 2:
            raise ValueError(f"Encoded latents must be 2D, got shape {latents.shape}")
        if latents.shape[0] != len(smiles):
            raise ValueError(
                f"Encoded latent row count {latents.shape[0]} does not match input SMILES count {len(smiles)}"
            )
        return latents

    def decode(self, z: np.ndarray) -> list[str]:
        """Decode latent vectors by calling the decode backend script."""
        latents = np.asarray(z, dtype=np.float32)
        if latents.ndim != 2:
            raise ValueError(f"z must be a 2D NumPy array, got shape {latents.shape}")

        tree_dim = self.latent_layout.get("tree_dim")
        graph_dim = self.latent_layout.get("graph_dim")
        args_layout: list[str] = []
        if tree_dim is not None:
            args_layout.extend(["--tree-dim", str(int(tree_dim))])
        if graph_dim is not None:
            args_layout.extend(["--graph-dim", str(int(graph_dim))])

        with tempfile.TemporaryDirectory(prefix="jtvae_decode_") as tmpdir:
            input_path = Path(tmpdir) / "latents.npy"
            output_path = Path(tmpdir) / "decoded.csv"
            np.save(input_path, latents)
            args = [
                self.python_executable,
                str(self.decode_script),
                "--repo-path",
                str(self.repo_path),
                "--model-path",
                str(self.model_path),
                "--vocab-path",
                str(self.vocab_path),
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--device",
                self.device,
                "--batch-size",
                str(self.batch_size),
                *args_layout,
            ]
            self._run_subprocess(args)
            decoded = pl.read_csv(output_path)

        if "smiles" not in decoded.columns:
            raise ValueError("Decoded JT-VAE CSV must contain a 'smiles' column")
        smiles = ["" if value is None else str(value) for value in decoded.get_column("smiles").to_list()]
        if len(smiles) != latents.shape[0]:
            raise ValueError(
                f"Decoded SMILES count {len(smiles)} does not match latent row count {latents.shape[0]}"
            )
        return smiles


class DummyJTVAEWrapper(JTVAEWrapper):
    """Deterministic dummy wrapper for pipeline testing only, not molecule generation."""

    _DECODE_POOL = ["CCO", "CCN", "CCC", "c1ccccc1", "CC(=O)O"]

    def __init__(self, latent_dim: int = 56, **_: Any) -> None:
        """Create a deterministic dummy encoder/decoder."""
        if latent_dim <= 0:
            raise ValueError("latent_dim must be a positive integer")
        self.latent_dim = int(latent_dim)
        warnings.warn(
            "DummyJTVAEWrapper is for pipeline testing only and is not a real JT-VAE.",
            UserWarning,
            stacklevel=2,
        )

    def encode(self, smiles: list[str]) -> np.ndarray:
        """Return deterministic pseudo-random latent vectors for SMILES strings."""
        if not isinstance(smiles, list) or not all(isinstance(s, str) for s in smiles):
            raise ValueError("smiles must be a list of strings")
        latents = np.zeros((len(smiles), self.latent_dim), dtype=np.float32)
        for index, value in enumerate(smiles):
            digest = hashlib.sha256(value.encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
            rng = np.random.default_rng(seed)
            latents[index] = rng.normal(0.0, 1.0, self.latent_dim).astype(np.float32)
        return latents

    def decode(self, z: np.ndarray) -> list[str]:
        """Map each latent row deterministically to a small valid-SMILES pool."""
        latents = np.asarray(z)
        if latents.ndim != 2:
            raise ValueError(f"Expected a 2D latent array, got shape {latents.shape}")
        decoded: list[str] = []
        for row in latents:
            pool_index = int(abs(float(np.sum(row))) * 1000) % len(self._DECODE_POOL)
            decoded.append(self._DECODE_POOL[pool_index])
        return decoded


def save_latents(latents: np.ndarray, path: str | Path) -> None:
    """Save latent vectors to a ``.npy`` file."""
    save_numpy_array(np.asarray(latents, dtype=np.float32), path)


def load_latents(path: str | Path) -> np.ndarray:
    """Load latent vectors from a ``.npy`` file."""
    return load_numpy_array(path).astype(np.float32)


def main() -> None:
    """Run dummy or subprocess JT-VAE encoding from the command line."""
    parser = argparse.ArgumentParser(description="Encode molecules through a JT-VAE wrapper.")
    parser.add_argument("--input", required=True, help="Input CSV/TSV containing SMILES.")
    parser.add_argument("--output", required=True, help="Output .npy latent vector path.")
    parser.add_argument("--smiles-col", default="canonical_smiles")
    parser.add_argument("--dummy", action="store_true", help="Use DummyJTVAEWrapper for MVP testing.")
    parser.add_argument("--latent-dim", type=int, default=56, help="Dummy latent dimension.")
    parser.add_argument("--config", default="configs/jtvae.yaml", help="JT-VAE subprocess config.")
    args = parser.parse_args()

    df = load_dataframe(args.input)
    if args.smiles_col not in df.columns:
        raise ValueError(f"Input file {args.input} must contain column '{args.smiles_col}'")
    smiles = [str(value) for value in df.get_column(args.smiles_col).to_list()]
    wrapper: JTVAEWrapper
    if args.dummy:
        wrapper = DummyJTVAEWrapper(latent_dim=args.latent_dim)
    else:
        wrapper = JTVAESubprocessWrapper.from_config(args.config)
    save_latents(wrapper.encode(smiles), args.output)


if __name__ == "__main__":
    main()
