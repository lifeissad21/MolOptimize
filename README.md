# JT-VAE Molecular Latent-Space Optimizer

A feasible molecular optimization pipeline using RDKit preprocessing, JT-VAE latent vectors, PyTorch property prediction, and evolutionary latent optimization.

This project is an MVP for experimenting with molecular latent-space optimization. It is designed to be modular: each stage writes inspectable artifacts, and the full workflow can run with a deterministic dummy JT-VAE backend before a real JT-VAE is connected.

## What It Does

The pipeline can:

- Load molecules from `.smi`, `.sdf`, and supported tabular molecule inputs.
- Clean, canonicalize, deduplicate, and filter molecules with RDKit.
- Compute molecular descriptors such as QED, logP, molecular weight, TPSA, HBD/HBA, ring counts, and related basic properties.
- Compute weighted objective scores from enabled descriptor components.
- Encode molecules using a JT-VAE wrapper interface.
- Train a PyTorch property predictor from latent vectors to objective scores.
- Optimize latent vectors with an evolutionary search loop.
- Decode optimized latent vectors back to candidate SMILES.
- Evaluate generated molecules for validity, uniqueness, novelty, fingerprint similarity, and diversity.
- Write logs and diagnostics for long-running JT-VAE and pipeline stages.

## What It Does Not Claim

This project intentionally does not oversell generated molecules:

- It does not prove drug activity.
- It does not guarantee synthesizability.
- It does not perform real docking unless docking is explicitly configured and connected.
- It does not include a universally portable real JT-VAE environment unless you connect and validate one explicitly.
- It does not replace medicinal chemistry review, experimental validation, or expert filtering.

## Installation

Using conda is recommended because RDKit is most reliable from `conda-forge`:

```bash
conda env create -f environment.yml
conda activate mol-latent-optimizer
```

For pip-based environments:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify the lightweight test suite:

```bash
pytest
```

or:

```bash
make test
```

## Quickstart With Dummy JT-VAE

The dummy JT-VAE backend is deterministic and exists only for pipeline testing. It does not learn chemistry and should not be used as a scientific generative model.

Create a tiny `.smi` file:

```bash
mkdir -p data/raw
cat > data/raw/molecules.smi <<'EOF'
CCO ethanol
CCN ethylamine
CCC propane
c1ccccc1 benzene
CC(=O)O acetic_acid
CCCO propanol
CCCC butane
CCCl chloroethane
CCBr bromoethane
CC(C)O isopropanol
EOF
```

Run the MVP with the dummy backend:

```bash
python -m src.run_mvp \
  --input data/raw/molecules.smi \
  --use-dummy-jtvae \
  --overwrite \
  --train-epochs 2 \
  --generations 1 \
  --population-size 8
```

Or run the packaged demo:

```bash
make mvp-demo
```

Inspect ranked candidates:

```bash
python - <<'PY'
import polars as pl
print(pl.read_parquet("results/ranked_candidates.parquet").head())
PY
```

If you use `make mvp-demo`, outputs are written under `.mvp_demo/`.

## Connecting a Real JT-VAE

The wrapper interface is in `src/jtvae_wrapper.py`.

The important classes are:

- `JTVAEWrapper`: abstract interface. It raises `NotImplementedError` and does not fake real behavior.
- `DummyJTVAEWrapper`: deterministic dummy backend for tests and pipeline smoke runs.
- `JTVAESubprocessWrapper`: subprocess adapter for an external JTNN-VAE checkout, checkpoint, vocabulary, and encode/decode scripts.

Expected behavior:

- `encode(smiles: list[str]) -> np.ndarray`
  - Input: one SMILES string per molecule.
  - Output: a 2D latent matrix with one row per input molecule.
  - Failed rows should be represented safely, typically with `NaN` latents and diagnostics.

- `decode(z: np.ndarray) -> list[str]`
  - Input: a 2D latent matrix.
  - Output: one decoded SMILES string per latent row.
  - Failed decodes should be recorded explicitly rather than replaced with fake molecules.

The current real JT-VAE integration uses subprocess scripts:

- `scripts/jtvae_encode_backend.py`
- `scripts/jtvae_decode_backend.py`
- `scripts/train_jtvae.py`
- `scripts/jtvae_tensorize_shards.py`

JT-VAE repositories are often old and API-specific. The local external checkout expects `fast_jtnn` APIs such as `MolTree`, `Vocab`, `JTNNVAE`, and `fast_jtnn.datautils.tensorize`. Checkpoints and vocabularies must match. Python, PyTorch, RDKit, and multiprocessing behavior can also differ across environments, especially on newer Python versions.

For a real training run, first train or provide a JT-VAE checkpoint and vocabulary, then point configs to those artifacts:

```bash
python scripts/train_jtvae.py --config configs/jtvae_training_test.yaml --overwrite
python scripts/run_jtvae_test_pipeline.py
```

Full dataset:

```bash
python scripts/train_jtvae.py --config configs/jtvae_training.yaml --overwrite
python scripts/run_real_jtvae_pipeline.py
```

Logs are written under `logs/` by default.

## Objective Scoring

Objective scoring is implemented in `src/scoring.py`.

Supported components:

- `qed`: RDKit QED, normalized so higher is better.
- `logp_score`: a clipped ideal-range score around configured logP bounds.
- `sa_score`: optional synthetic accessibility score input. It is not silently faked; enable it only after connecting a real SA implementation.

The final objective is a weighted sum of enabled normalized components:

```yaml
use_qed: true
use_logp: true
use_sa_score: false

weights:
  qed: 0.50
  logp_score: 0.30
  sa_score: -0.20
```

This objective is a modeling convenience, not a biological endpoint.

## Optimization

Latent optimization is implemented in `src/optimize_latent.py`.

The evolutionary loop:

1. Selects initial latent vectors from the training latent set, often using top-k objective scores.
2. Scores the population with the trained PyTorch property predictor.
3. Keeps an elite fraction of high-scoring latent vectors.
4. Samples parents from elites.
5. Applies Gaussian mutation to create the next generation.
6. Decodes final latent vectors through the configured JT-VAE wrapper.
7. Saves raw generated candidates for downstream evaluation.

This kind of optimization can exploit predictor artifacts. Generated candidates should be treated as hypotheses, not conclusions.

## Output Files

The current code writes Parquet by default for internal tabular artifacts, with CSV/SMI/SDF used where useful for interoperability. Older examples may refer to `.csv`; the equivalent current files usually use `.parquet`.

Core outputs:

- `data/processed/clean_molecules.parquet` or `clean_molecules.csv`
- `data/processed/descriptors.parquet` or `descriptors.csv`
- `data/processed/scored_molecules.parquet` or `scored_molecules.csv`
- `data/latent/dummy_latents.npy` or `data/latent/jtvae_latents.npy`
- `models/property_predictor.pt`
- `results/raw_generated_candidates.parquet` or `raw_generated_candidates.csv`
- `results/ranked_candidates.parquet` or `ranked_candidates.csv`
- `results/evaluation_summary.parquet` or `evaluation_summary.csv`

Additional useful artifacts:

- `data/latent/jtvae_encode_diagnostics.csv`
- `data/jtvae/.../jtvae_compatibility_diagnostics.csv`
- `logs/.../*.log`
- `results/generated_molecules.smi`
- `results/generated_molecules.sdf`

## Notebooks

Lightweight notebooks are provided under `notebooks/`:

- `notebooks/01_preprocess_descriptors_scoring.ipynb`
  - Load toy molecules, preprocess with RDKit, compute descriptors, and add objective scores.

- `notebooks/02_dummy_jtvae_property_model.ipynb`
  - Encode toy molecules with the dummy JT-VAE wrapper and train a tiny PyTorch property predictor.

- `notebooks/03_optimization_evaluation.ipynb`
  - Run dummy latent optimization and evaluate generated candidates.

The notebooks use small toy data and do not require a real JT-VAE or docking.

## Tests

The pytest suite covers the lightweight MVP:

- preprocessing
- descriptors
- fingerprints
- scoring
- JT-VAE wrapper interface and dummy backend
- PyTorch property model
- latent optimization with dummy decode
- generated molecule evaluation
- end-to-end dummy MVP pipeline

Run:

```bash
pytest
```

Integration tests requiring the real external JT-VAE are marked `integration` and are deselected by default in `pytest.ini`.

## Makefile

Available targets:

```bash
make test
make clean
make mvp-demo
```

`make mvp-demo` runs a tiny dummy-backend pipeline against `data/raw/tiny_mvp.smi` and writes outputs under `.mvp_demo/`.

## Limitations

- JT-VAE dependencies can be fragile across Python, PyTorch, RDKit, and repository versions.
- Checkpoints and vocabularies must match the JT-VAE implementation that produced them.
- Some valid RDKit molecules are not compatible with JTNN tree decomposition and are filtered with diagnostics.
- Latent optimization can exploit property predictor artifacts instead of discovering meaningful chemistry.
- QED and logP are simple molecular heuristics, not drug discovery.
- SA scoring is not included unless connected explicitly.
- Docking scores, when connected, are noisy and need careful protocol validation.
- Generated molecules require expert review before any scientific interpretation.

## Roadmap

- Real JT-VAE integration hardening across environments.
- SA score integration through an explicit, tested implementation.
- Bayesian optimization over latent vectors.
- MolStarGAN latent transformation experiments.
- Optional docking integration with clear configuration and diagnostics.
- Better visualization notebooks for candidate triage and failure analysis.
