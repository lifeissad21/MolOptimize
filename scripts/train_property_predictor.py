"""Convenience script for training only the PyTorch property predictor."""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    """Train the property predictor from an existing latent matrix and scored CSV."""
    parser = argparse.ArgumentParser(description="Train only the property predictor.")
    parser.add_argument("--config", default="configs/property_model.yaml")
    args = parser.parse_args()
    subprocess.run([sys.executable, "-m", "src.train_property_model", "--config", args.config], check=True)


if __name__ == "__main__":
    main()
