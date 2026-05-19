"""Run a small real JT-VAE smoke-test pipeline from raw SMILES through evaluation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import polars as pl


def _run_id() -> str:
    """Return a filesystem-safe timestamp for log grouping."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _command_log_path(log_dir: Path, step_name: str) -> Path:
    """Return a log path for a pipeline step."""
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in step_name).strip("_")
    return log_dir / f"{safe_name}.log"


def run_command(args: list[str], log_path: Path | None = None) -> None:
    """Run a command, streaming output and optionally teeing stdout/stderr to a log file."""
    command_text = "$ " + " ".join(args)
    print("\n" + command_text, flush=True)
    if log_path is None:
        subprocess.run(args, check=True)
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(command_text + "\n")
        log.flush()
        process = subprocess.Popen(
            args,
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


def create_encode_input(scored_csv: Path, output_csv: Path) -> None:
    """Create a backend encode CSV with the required `smiles` column."""
    df = pl.read_parquet(scored_csv) if scored_csv.suffix == ".parquet" else pl.read_csv(scored_csv)
    smiles_col = "canonical_smiles" if "canonical_smiles" in df.columns else "smiles"
    if smiles_col not in df.columns:
        raise ValueError(f"{scored_csv} must contain canonical_smiles or smiles")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.select(pl.col(smiles_col).alias("smiles")).write_csv(output_csv)
    print(f"Wrote {output_csv} with {df.height} rows")


def summarize_encode_diagnostics(path: Path) -> None:
    """Print a compact summary of JT-VAE encode diagnostics."""
    if not path.is_file():
        print(f"Encode diagnostics not found yet: {path}")
        return
    df = pl.read_csv(path)
    encoded = int(df.get_column("encoded").sum()) if "encoded" in df.columns else 0
    failed = df.height - encoded
    print(f"Encode summary: encoded={encoded} skipped_or_failed={failed} diagnostics={path}")
    if failed:
        print("First skipped/failed encode rows:")
        print(df.filter(~pl.col("encoded")).select(["row_index", "smiles", "error"]).head(10))


def ensure_jtvae_artifacts(args: argparse.Namespace, log_dir: Path) -> None:
    """Ensure the configured JT-VAE checkpoint and vocabulary exist."""
    missing = [path for path in [Path(args.model_path), Path(args.vocab_path)] if not path.is_file()]
    if not missing:
        return

    if args.train_jtvae_if_missing:
        print("[0/8] Train missing JT-VAE artifacts")
        run_command(
            [
                sys.executable,
                "scripts/train_jtvae.py",
                "--config",
                args.jtvae_training_config,
                "--overwrite",
                "--log-dir",
                str(log_dir / "00_train_jtvae"),
            ],
            log_path=_command_log_path(log_dir, "00_train_jtvae_driver"),
        )
        missing = [path for path in [Path(args.model_path), Path(args.vocab_path)] if not path.is_file()]
        if not missing:
            return

    missing_text = ", ".join(str(path) for path in missing)
    raise FileNotFoundError(
        "Missing JT-VAE artifact(s): "
        f"{missing_text}. Train them first with:\n"
        f"  {sys.executable} scripts/train_jtvae.py --config {args.jtvae_training_config} --overwrite\n"
        "Or rerun this pipeline with --train-jtvae-if-missing."
    )


def main() -> None:
    """Run the complete small real JT-VAE smoke-test pipeline."""
    parser = argparse.ArgumentParser(description="Run the small real JT-VAE smoke-test pipeline.")
    parser.add_argument("--input", default="data/raw/zinc250k/250k_rndm_zinc_drugs_clean_3.csv")
    parser.add_argument("--preprocess-config", default="configs/preprocessing_jtvae_test.yaml")
    parser.add_argument("--scoring-config", default="configs/scoring.yaml")
    parser.add_argument("--property-config", default="configs/property_model_jtvae_test.yaml")
    parser.add_argument("--optimization-config", default="configs/optimization_jtvae_test.yaml")
    parser.add_argument("--jtvae-training-config", default="configs/jtvae_training_test.yaml")
    parser.add_argument("--repo-path", default="external/JTNN-VAE")
    parser.add_argument(
        "--model-path",
        default="models/jtvae/zinc250k_test/model.completed",
    )
    parser.add_argument("--vocab-path", default="data/jtvae/zinc250k_test/vocab.txt")
    parser.add_argument("--jtvae-python-executable", default="python3")
    parser.add_argument("--train-jtvae-if-missing", action="store_true")
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    py = sys.executable
    clean_csv = Path("data/processed/clean_molecules.parquet")
    descriptors_csv = Path("data/processed/descriptors.parquet")
    scored_csv = Path("data/processed/scored_molecules.parquet")
    encode_input = Path("data/processed/jtvae_encode_input.csv")
    latents = Path("data/latent/jtvae_latents.npy")
    encode_diagnostics = Path("data/latent/jtvae_encode_diagnostics_jtvae_test.csv")
    ranked = Path("results/ranked_candidates_jtvae_test.parquet")
    summary = Path("results/evaluation_summary_jtvae_test.parquet")
    sdf = Path("results/generated_molecules_jtvae_test.sdf")
    log_dir = Path(args.log_dir) if args.log_dir else Path("logs") / "jtvae_test_pipeline" / _run_id()
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing pipeline logs to {log_dir}")

    ensure_jtvae_artifacts(args, log_dir)

    print("[1/8] Preprocess molecules")
    run_command(
        [
            py,
            "-m",
            "src.preprocess",
            "--input",
            args.input,
            "--output",
            str(clean_csv),
            "--config",
            args.preprocess_config,
        ],
        log_path=_command_log_path(log_dir, "01_preprocess"),
    )

    print("[2/8] Compute descriptors")
    run_command(
        [py, "-m", "src.descriptors", "--input", str(clean_csv), "--output", str(descriptors_csv)],
        log_path=_command_log_path(log_dir, "02_descriptors"),
    )

    print("[3/8] Compute objective scores")
    run_command(
        [
            py,
            "-m",
            "src.scoring",
            "--input",
            str(descriptors_csv),
            "--output",
            str(scored_csv),
            "--config",
            args.scoring_config,
        ],
        log_path=_command_log_path(log_dir, "03_scoring"),
    )

    print("[4/8] Create JT-VAE encode input")
    create_encode_input(scored_csv, encode_input)

    print("[5/8] Encode real JT-VAE latents")
    run_command(
        [
            args.jtvae_python_executable,
            "scripts/jtvae_encode_backend.py",
            "--repo-path",
            args.repo_path,
            "--model-path",
            args.model_path,
            "--vocab-path",
            args.vocab_path,
            "--input",
            str(encode_input),
            "--output",
            str(latents),
            "--diagnostics-output",
            str(encode_diagnostics),
            "--device",
            args.device,
            "--batch-size",
            str(args.batch_size),
        ],
        log_path=_command_log_path(log_dir, "05_encode"),
    )
    summarize_encode_diagnostics(encode_diagnostics)

    print("[6/8] Train property predictor")
    run_command(
        [py, "-m", "src.train_property_model", "--config", args.property_config],
        log_path=_command_log_path(log_dir, "06_train_property_model"),
    )

    print("[7/8] Optimize and decode")
    run_command(
        [py, "-m", "src.optimize_latent", "--config", args.optimization_config],
        log_path=_command_log_path(log_dir, "07_optimize_decode"),
    )

    print("[8/8] Evaluate generated molecules")
    run_command(
        [
            py,
            "-m",
            "src.evaluate",
            "--generated",
            "results/raw_generated_candidates_jtvae_test.parquet",
            "--training",
            str(scored_csv),
            "--output",
            str(ranked),
            "--summary",
            str(summary),
            "--sdf",
            str(sdf),
        ],
        log_path=_command_log_path(log_dir, "08_evaluate"),
    )

    print("\nDone.")
    print(f"Ranked candidates: {ranked}")
    print(f"Evaluation summary: {summary}")
    print(f"Encode diagnostics: {encode_diagnostics}")
    print(f"Logs: {log_dir}")
    print("Per-epoch metrics: results/property_model_epoch_metrics.parquet")
    print("Per-epoch checkpoints: models/property_model_epochs/")


if __name__ == "__main__":
    main()
