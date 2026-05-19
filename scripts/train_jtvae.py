"""Prepare vocabulary/tensors and train a JT-VAE checkpoint."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import subprocess
import sys
import types
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io_utils import load_table, load_yaml


def _run_id() -> str:
    """Return a filesystem-safe timestamp for log grouping."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _command_log_path(log_dir: Path | None, step_name: str) -> Path | None:
    """Return a log path for a command step."""
    if log_dir is None:
        return None
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in step_name).strip("_")
    return log_dir / f"{safe_name}.log"


def run_command(
    args: list[str],
    env: dict[str, str] | None = None,
    stdin=None,
    stdout=None,
    log_path: Path | None = None,
) -> None:
    """Run a command, streaming output and optionally saving stdout/stderr to a log file."""
    command_text = "$ " + " ".join(args)
    print("\n" + command_text, flush=True)

    if log_path is None or stdout is not None:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(command_text + "\n")
                if stdout is not None:
                    log.write("stdout is redirected by the caller; command output is not tee'd here.\n")
        subprocess.run(args, check=True, env=env, stdin=stdin, stdout=stdout)
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(command_text + "\n")
        log.flush()
        process = subprocess.Popen(
            args,
            env=env,
            stdin=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, args)


def _jtvae_env(repo_path: Path) -> dict[str, str]:
    """Build an environment with the external JTNN repo on PYTHONPATH."""
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(repo_path) if not existing else f"{repo_path}{os.pathsep}{existing}"
    return env


def _required_path(config: dict[str, Any], section: str, key: str) -> Path:
    """Read a required nested path from a config mapping."""
    value = dict(config.get(section, {})).get(key)
    if value is None:
        raise ValueError(f"JT-VAE training config must define {section}.{key}")
    return Path(str(value))


def export_smiles_table(input_path: Path, output_path: Path) -> int:
    """Export canonical SMILES from a processed table to one-SMILES-per-line text."""
    df = load_table(input_path)
    smiles_col = "canonical_smiles" if "canonical_smiles" in df.columns else "smiles"
    if smiles_col not in df.columns:
        raise ValueError(f"{input_path} must contain canonical_smiles or smiles")

    smiles = [
        str(value).strip()
        for value in df.get_column(smiles_col).to_list()
        if value is not None and str(value).strip()
    ]
    if not smiles:
        raise ValueError(f"No SMILES were found in {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(smiles) + "\n", encoding="utf-8")
    print(f"Wrote {output_path} with {len(smiles)} molecules")
    return len(smiles)


def _load_fast_mol_tree(repo_path: Path):
    """Load fast_jtnn.mol_tree without executing fast_jtnn.__init__."""
    package = types.ModuleType("fast_jtnn")
    package.__path__ = [str(repo_path / "fast_jtnn")]
    sys.modules.setdefault("fast_jtnn", package)
    module_path = repo_path / "fast_jtnn" / "mol_tree.py"
    spec = importlib.util.spec_from_file_location("fast_jtnn.mol_tree", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load JTNN mol_tree module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["fast_jtnn.mol_tree"] = module
    spec.loader.exec_module(module)
    return module


def generate_vocab(repo_path: Path, train_smiles_path: Path, vocab_path: Path) -> None:
    """Generate a JTNN vocabulary from the training SMILES file."""
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    mol_tree = _load_fast_mol_tree(repo_path)
    mol_tree.main_mol_tree(str(train_smiles_path), str(vocab_path))
    vocab_size = sum(1 for line in vocab_path.open("r", encoding="utf-8") if line.strip())
    if vocab_size == 0:
        raise ValueError(f"Generated vocabulary is empty: {vocab_path}")
    print(f"Wrote {vocab_path} with {vocab_size} vocabulary entries")


def filter_jtvae_compatible_smiles(
    repo_path: Path,
    train_smiles_path: Path,
    diagnostics_path: Path,
) -> int:
    """Keep only SMILES that JTNN can decompose, with row-level diagnostics."""
    from rdkit import RDLogger

    RDLogger.logger().setLevel(RDLogger.CRITICAL)
    mol_tree = _load_fast_mol_tree(repo_path)
    rows: list[dict[str, Any]] = []
    kept: list[str] = []

    lines = train_smiles_path.read_text(encoding="utf-8").splitlines()
    print(f"Checking {len(lines)} molecules for JTNN compatibility...", flush=True)
    for row_index, line in tqdm(
        enumerate(lines),
        total=len(lines),
        desc="JTNN compatibility",
        unit="mol",
    ):
        smiles = line.strip().split()[0] if line.strip() else ""
        if not smiles:
            continue
        error = ""
        compatible = True
        try:
            mol_tree.MolTree(smiles)
        except Exception as exc:
            compatible = False
            error = str(exc)
        if compatible:
            kept.append(smiles)
        rows.append(
            {
                "row_index": row_index,
                "smiles": smiles,
                "jtvae_compatible": compatible,
                "error": error,
            }
        )

    if not kept:
        raise ValueError("No JT-VAE-compatible molecules were found for vocabulary/training")

    train_smiles_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    with diagnostics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["row_index", "smiles", "jtvae_compatible", "error"],
        )
        writer.writeheader()
        writer.writerows(rows)

    failed = len(rows) - len(kept)
    print(
        f"Kept {len(kept)} JT-VAE-compatible molecules and excluded {failed}; "
        f"diagnostics: {diagnostics_path}"
    )
    return len(kept)


def tensorize_training_data(
    python_executable: str,
    repo_path: Path,
    train_smiles_path: Path,
    tensor_dir: Path,
    shard_size: int,
    overwrite: bool,
    log_dir: Path | None,
) -> None:
    """Create MolTree tensor shards for JT-VAE training."""
    args = [
        python_executable,
        "scripts/jtvae_tensorize_shards.py",
        "--repo-path",
        str(repo_path),
        "--input",
        str(train_smiles_path),
        "--output-dir",
        str(tensor_dir),
        "--shard-size",
        str(shard_size),
    ]
    if overwrite:
        args.append("--overwrite")
    run_command(args, env=_jtvae_env(repo_path), log_path=_command_log_path(log_dir, "04_tensorize"))


def check_jtvae_python(python_executable: str, repo_path: Path, log_dir: Path | None) -> None:
    """Fail early if the configured JT-VAE Python cannot import training dependencies."""
    run_command(
        [
            python_executable,
            "-c",
            "import torch, rdkit; import fast_jtnn; print('JT-VAE Python dependency check passed')",
        ],
        env=_jtvae_env(repo_path),
        log_path=_command_log_path(log_dir, "03_check_jtvae_python"),
    )


def train_vae(
    python_executable: str,
    repo_path: Path,
    tensor_dir: Path,
    vocab_path: Path,
    model_dir: Path,
    training: dict[str, Any],
    log_dir: Path | None,
) -> None:
    """Train the fast JT-VAE model using the external trainer."""
    model_dir.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            python_executable,
            str(repo_path / "fast_molvae" / "vae_train.py"),
            "--train",
            str(tensor_dir),
            "--vocab",
            str(vocab_path),
            "--save_dir",
            str(model_dir),
            "--hidden_size",
            str(int(training.get("hidden_size", 450))),
            "--batch_size",
            str(int(training.get("batch_size", 32))),
            "--latent_size",
            str(int(training.get("latent_size", 56))),
            "--depthT",
            str(int(training.get("depthT", 20))),
            "--depthG",
            str(int(training.get("depthG", 3))),
            "--lr",
            str(float(training.get("learning_rate", 0.001))),
            "--clip_norm",
            str(float(training.get("clip_norm", 50.0))),
            "--beta",
            str(float(training.get("beta", 0.0))),
            "--step_beta",
            str(float(training.get("step_beta", 0.002))),
            "--max_beta",
            str(float(training.get("max_beta", 1.0))),
            "--warmup",
            str(int(training.get("warmup", 40000))),
            "--epoch",
            str(int(training.get("epochs", 20))),
            "--anneal_rate",
            str(float(training.get("anneal_rate", 0.9))),
            "--anneal_iter",
            str(int(training.get("anneal_iter", 40000))),
            "--kl_anneal_iter",
            str(int(training.get("kl_anneal_iter", 2000))),
            "--print_iter",
            str(int(training.get("print_iter", 50))),
            "--save_iter",
            str(int(training.get("save_iter", 5000))),
            "--num_workers",
            str(int(training.get("num_workers", 0))),
        ],
        env=_jtvae_env(repo_path),
        log_path=_command_log_path(log_dir, "05_train_vae"),
    )


def main() -> None:
    """Run preprocessing, vocabulary generation, tensorization, and VAE training."""
    parser = argparse.ArgumentParser(description="Train a JT-VAE on the configured dataset.")
    parser.add_argument("--config", default="configs/jtvae_training.yaml")
    parser.add_argument("--log-dir", default=None, help="Directory for timestamped command logs.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Reuse outputs.clean_molecules_path instead of preprocessing raw_input_path.",
    )
    parser.add_argument(
        "--skip-tensorize",
        action="store_true",
        help="Stop after clean SMILES and vocabulary generation.",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Prepare clean SMILES, vocabulary, and tensor shards without training the VAE.",
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    log_dir = Path(args.log_dir) if args.log_dir else Path("logs") / "jtvae_training" / _run_id()
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing JT-VAE training logs to {log_dir}")
    raw_input_path = Path(str(config["raw_input_path"]))
    preprocessing_config = Path(str(config["preprocessing_config"]))
    clean_path = _required_path(config, "outputs", "clean_molecules_path")
    train_smiles_path = _required_path(config, "outputs", "train_smiles_path")
    diagnostics_path = _required_path(config, "outputs", "compatibility_diagnostics_path")
    vocab_path = _required_path(config, "outputs", "vocab_path")
    tensor_dir = _required_path(config, "outputs", "tensor_dir")
    model_dir = _required_path(config, "outputs", "model_dir")

    jtvae = dict(config.get("jtvae", {}))
    repo_path = Path(str(jtvae.get("repo_path", "external/JTNN-VAE")))
    python_executable = str(jtvae.get("python_executable", sys.executable))

    if not args.skip_preprocess:
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        run_command(
            [
                sys.executable,
                "-m",
                "src.preprocess",
                "--input",
                str(raw_input_path),
                "--output",
                str(clean_path),
                "--config",
                str(preprocessing_config),
            ],
            log_path=_command_log_path(log_dir, "01_preprocess"),
        )

    export_smiles_table(clean_path, train_smiles_path)
    filter_jtvae_compatible_smiles(repo_path, train_smiles_path, diagnostics_path)
    generate_vocab(repo_path, train_smiles_path, vocab_path)
    if args.skip_tensorize:
        print("\nJT-VAE artifacts:")
        print(f"Vocabulary: {vocab_path}")
        print(f"Training SMILES: {train_smiles_path}")
        return

    check_jtvae_python(python_executable, repo_path, log_dir)
    tensorize_training_data(
        python_executable=python_executable,
        repo_path=repo_path,
        train_smiles_path=train_smiles_path,
        tensor_dir=tensor_dir,
        shard_size=int(dict(config.get("tensorize", {})).get("shard_size", 5000)),
        overwrite=args.overwrite,
        log_dir=log_dir,
    )

    if not args.skip_train:
        train_vae(
            python_executable=python_executable,
            repo_path=repo_path,
            tensor_dir=tensor_dir,
            vocab_path=vocab_path,
            model_dir=model_dir,
            training=dict(config.get("training", {})),
            log_dir=log_dir,
        )

    print("\nJT-VAE artifacts:")
    print(f"Vocabulary: {vocab_path}")
    print(f"Tensor shards: {tensor_dir}")
    print(f"Checkpoint: {model_dir / 'model.completed'}")
    print(f"Logs: {log_dir}")


if __name__ == "__main__":
    main()
