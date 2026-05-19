"""Convenience script for running a trained property predictor on latents."""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    """Run property predictor inference on a latent matrix."""
    parser = argparse.ArgumentParser(description="Run a trained property predictor.")
    parser.add_argument("--model", default="models/property_predictor.pt")
    parser.add_argument("--latents", default="data/latent/jtvae_latents.npy")
    parser.add_argument("--input-csv", default="data/processed/scored_molecules.parquet")
    parser.add_argument("--output", default="results/property_predictions.parquet")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.predict_property_model",
            "--model",
            args.model,
            "--latents",
            args.latents,
            "--input-csv",
            args.input_csv,
            "--output",
            args.output,
            "--device",
            args.device,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
