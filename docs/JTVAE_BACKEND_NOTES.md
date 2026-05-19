# JT-VAE Backend Notes

## Backend

This project uses `croningp/JTNN-VAE` through the local checkout at `external/JTNN-VAE`.
That repo is a Python 3 port of the original ICML 2018 JT-VAE implementation and is preferred over the original Python 2.7-era code.

The main project communicates with JT-VAE through subprocess scripts:

- `scripts/jtvae_encode_backend.py`
- `scripts/jtvae_decode_backend.py`

This isolates old JT-VAE dependencies from the modern PyTorch/RDKit pipeline.

## Environment

The JT-VAE backend may require a separate Python environment. The upstream repo recommends:

```bash
cd external/JTNN-VAE
conda create --name jtnn_env --file conda_list.txt
conda activate jtnn_env
```

Then configure `configs/jtvae.yaml` so `python_executable` points to that environment's Python.

## Required Paths

Default config:

- repo: `external/JTNN-VAE`
- checkpoint: `external/JTNN-VAE/fast_molvae/moses-h450z56/model.iter-400000`
- vocabulary: `external/JTNN-VAE/data/moses/vocab.txt`

The bundled local repo also contains a MOSES checkpoint at:

```text
external/JTNN-VAE/fast_molvae/moses-h450z56/model.iter-400000
```

and vocabulary at:

```text
external/JTNN-VAE/data/moses/vocab.txt
```

Use explicit paths that match the checkpoint vocabulary.

## Repo APIs Used

The backend scripts use actual APIs present in `croningp/JTNN-VAE`:

- `fast_jtnn.Vocab`
- `fast_jtnn.JTNNVAE`
- `fast_jtnn.MolTree`
- `fast_jtnn.datautils.tensorize`
- `JTNNVAE.encode(jtenc_holder, mpn_holder)`
- `JTNNVAE.T_mean`
- `JTNNVAE.G_mean`
- `JTNNVAE.decode(z_tree, z_mol, prob_decode)`

No fake `model.encode(smiles)` or `model.decode(z)` API is assumed.

## Encoding

`jtvae_encode_backend.py` reads a CSV with a `smiles` column.

For each batch it:

1. Creates `MolTree` objects.
2. Calls `tensorize(tree_batch, vocab, assm=False)`.
3. Calls `model.encode(jtenc_holder, mpn_holder)`.
4. Converts encoder outputs to latent means with `model.T_mean(tree_vecs)` and `model.G_mean(mol_vecs)`.
5. Concatenates tree and graph latents as `[tree_z, graph_z]`.
6. Saves a float32 `.npy` matrix.
7. Writes a sidecar metadata file next to the output, for example `jtvae_latents.metadata.json`, with inferred `tree_dim`, `graph_dim`, `total_dim`, and latent shape.

Failed molecules are reported to stderr. If latent dimension is known from successful rows, failed rows are filled with `NaN`.

## Decoding

`jtvae_decode_backend.py` reads a 2D `.npy` latent matrix.

The fast JT-VAE decoder expects separate tree and graph latent tensors:

```python
model.decode(z_tree, z_graph, prob_decode=False)
```

The backend infers tree and graph latent dimensions from checkpoint tensors `T_mean.weight` and `G_mean.weight`. Explicit `--tree-dim` and `--graph-dim` arguments may also be passed by the wrapper.

Output is a CSV with:

- `candidate_id`
- `smiles`
- `decode_success`
- `error`

Failed decodes are recorded as empty SMILES with `decode_success=false`. They are not replaced with fake molecules.

## Latent Dimensions

Dimensions are inferred from the checkpoint at runtime:

- tree latent dim: `T_mean.weight.shape[0]`
- graph latent dim: `G_mean.weight.shape[0]`
- total latent dim: tree + graph

For the common `h450z56` checkpoints, this is typically:

- tree dim: 28
- graph dim: 28
- total dim: 56

Do not hardcode these values unless they match the selected checkpoint.

## Known Limitations

- The upstream code contains some hard-coded CUDA calls in decode paths. The backend scripts patch `torch.Tensor.cuda` as a no-op only when running with `--device cpu`, avoiding edits to external model code.
- The bundled `moses-h450z56` checkpoint was trained with the original JT-VAE 23-element atom vocabulary. The current Python 3 port has a broader element list, which changes `ATOM_FDIM` and causes checkpoint shape mismatches. The backend infers the expected feature dimensions from checkpoint tensors and patches `fast_jtnn.mpn` / `fast_jtnn.jtmpn` module constants inside the subprocess before model construction. External source files are not modified.
- Message passing depths are not stored in the state dict. The backend uses the upstream fast training defaults: `depthT=20`, `depthG=3`.
- Checkpoints and vocabularies must match.
- Integration tests require the JT-VAE-compatible environment.

## Common Errors

- `ModuleNotFoundError: fast_jtnn`: `repo_path` is wrong or not added to `PYTHONPATH` by the backend script.
- `size mismatch`: checkpoint architecture or vocabulary does not match the configured model/vocab.
- `Latent width does not match tree_dim + graph_dim`: configure correct latent dimensions or use a checkpoint whose dimensions can be inferred.
- CUDA errors on CPU: run with `--device cpu`; the backend applies a local CPU-only compatibility patch.

## Example Commands

Encode:

```bash
python scripts/jtvae_encode_backend.py \
  --repo-path external/JTNN-VAE \
  --model-path external/JTNN-VAE/fast_molvae/moses-h450z56/model.iter-400000 \
  --vocab-path external/JTNN-VAE/data/moses/vocab.txt \
  --input data/processed/jtvae_encode_input.csv \
  --output data/latent/jtvae_latents.npy \
  --device cpu \
  --batch-size 32
```

The encode input CSV must contain a column named `smiles`. The main `JTVAESubprocessWrapper.encode(...)` creates this temporary CSV automatically.

Decode:

```bash
python scripts/jtvae_decode_backend.py \
  --repo-path external/JTNN-VAE \
  --model-path external/JTNN-VAE/fast_molvae/moses-h450z56/model.iter-400000 \
  --vocab-path external/JTNN-VAE/data/moses/vocab.txt \
  --input data/latent/jtvae_latents.npy \
  --output results/jtvae_decoded.csv \
  --device cpu \
  --batch-size 32 \
  --tree-dim 28 \
  --graph-dim 28
```

Warning: The JT-VAE backend is old and may require a separate Python environment. The main project communicates with it through subprocess calls to avoid contaminating the modern PyTorch/RDKit pipeline.
