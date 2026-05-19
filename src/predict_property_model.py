"""Run a trained PyTorch property predictor on latent vectors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from src.io_utils import load_numpy_array, load_table, save_table
from src.property_model import load_model, predict
from src.torch_utils import resolve_torch_device


def predict_property_scores(
    model_path: str | Path,
    latent_path: str | Path,
    output_path: str | Path,
    input_csv_path: str | Path | None = None,
    prediction_column: str = "predicted_score",
    device: str = "auto",
) -> pl.DataFrame:
    """Predict scores for latents and save them to a CSV."""
    torch_device = resolve_torch_device(device)
    print(f"Using PyTorch device for prediction: {torch_device}")

    latents = load_numpy_array(latent_path).astype(np.float32)
    if latents.ndim != 2:
        raise ValueError(f"Latents must be 2D, got shape {latents.shape}")

    finite_mask = np.isfinite(latents).all(axis=1)
    model, metadata = load_model(model_path, device=torch_device)
    predictions = np.full(latents.shape[0], np.nan, dtype=np.float32)
    if np.any(finite_mask):
        predictions[finite_mask] = predict(model, latents[finite_mask], device=torch_device)

    if input_csv_path is not None:
        output = load_table(input_csv_path)
        if output.height != len(predictions):
            raise ValueError(
                "Input CSV row count does not match latent row count: "
                f"{output.height} vs {len(predictions)}"
            )
    else:
        output = pl.DataFrame({"row_index": np.arange(len(predictions))})

    output = output.with_columns(
        pl.Series(prediction_column, predictions),
        pl.Series("prediction_is_finite", np.isfinite(predictions)),
        pl.lit(str(metadata.get("target_column", ""))).alias("model_target_column"),
    )
    save_table(output, output_path)
    return output


def main() -> None:
    """CLI entry point for property predictor inference."""
    parser = argparse.ArgumentParser(description="Predict molecular property scores from latents.")
    parser.add_argument("--model", default="models/property_predictor.pt")
    parser.add_argument("--latents", default="data/latent/jtvae_latents.npy")
    parser.add_argument("--input-csv", default=None, help="Optional CSV to append predictions to.")
    parser.add_argument("--output", default="results/property_predictions.parquet")
    parser.add_argument("--prediction-column", default="predicted_score")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    predict_property_scores(
        model_path=args.model,
        latent_path=args.latents,
        input_csv_path=args.input_csv,
        output_path=args.output,
        prediction_column=args.prediction_column,
        device=args.device,
    )


if __name__ == "__main__":
    main()
