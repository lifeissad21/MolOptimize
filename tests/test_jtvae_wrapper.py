"""Tests for JT-VAE wrapper interfaces and subprocess validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.jtvae_wrapper import (
    DummyJTVAEWrapper,
    JTVAESubprocessWrapper,
    JTVAEWrapper,
    combine_latents,
    split_latents,
)


def test_real_wrapper_encode_raises_not_implemented():
    """The base wrapper must not fake encode behavior."""
    wrapper = JTVAEWrapper()

    with pytest.raises(NotImplementedError, match="JTVAEWrapper is only an interface"):
        wrapper.encode(["CCO"])


def test_real_wrapper_decode_raises_not_implemented():
    """The base wrapper must not fake decode behavior."""
    wrapper = JTVAEWrapper()

    with pytest.raises(NotImplementedError, match="JTVAEWrapper is only an interface"):
        wrapper.decode(np.zeros((1, 56), dtype=np.float32))


def test_dummy_encode_returns_expected_shape():
    """Dummy encoding should return one latent vector per SMILES."""
    latent_dim = 56
    wrapper = DummyJTVAEWrapper(latent_dim=latent_dim)

    latents = wrapper.encode(["CCO", "CCN"])

    assert latents.shape == (2, latent_dim)


def test_dummy_decode_returns_same_number_of_smiles_as_latents():
    """Dummy decoding should return one simple SMILES per latent vector."""
    latent_dim = 56
    wrapper = DummyJTVAEWrapper(latent_dim=latent_dim)

    decoded = wrapper.decode(np.zeros((5, latent_dim), dtype=np.float32))

    assert len(decoded) == 5
    assert all(isinstance(smiles, str) for smiles in decoded)


def test_dummy_encode_is_deterministic():
    """Dummy encoding should be deterministic for the same SMILES input."""
    wrapper = DummyJTVAEWrapper(latent_dim=8)

    first = wrapper.encode(["CCO"])
    second = wrapper.encode(["CCO"])

    np.testing.assert_allclose(first, second)


def test_combine_latents_concatenates_correctly():
    """Tree and graph latents should concatenate along axis 1."""
    tree = np.ones((2, 3), dtype=np.float32)
    graph = np.zeros((2, 4), dtype=np.float32)

    combined = combine_latents(tree, graph)

    assert combined.shape == (2, 7)
    np.testing.assert_allclose(combined[:, :3], tree)
    np.testing.assert_allclose(combined[:, 3:], graph)


def test_split_latents_splits_correctly():
    """Combined latents should split into tree and graph pieces."""
    z = np.arange(14, dtype=np.float32).reshape(2, 7)

    tree, graph = split_latents(z, tree_dim=3)

    assert tree.shape == (2, 3)
    assert graph.shape == (2, 4)
    np.testing.assert_allclose(tree, z[:, :3])
    np.testing.assert_allclose(graph, z[:, 3:])


def test_subprocess_wrapper_raises_file_not_found_for_missing_paths(tmp_path):
    """The subprocess wrapper should validate repo/model/vocab/script paths."""
    with pytest.raises(FileNotFoundError, match="repo_path"):
        JTVAESubprocessWrapper(
            repo_path=tmp_path / "missing_repo",
            model_path=tmp_path / "missing_model.pt",
            vocab_path=tmp_path / "missing_vocab.txt",
            encode_script=tmp_path / "missing_encode.py",
            decode_script=tmp_path / "missing_decode.py",
        )


def _integration_paths() -> tuple[Path, Path, Path, Path, Path]:
    root = Path.cwd()
    repo = root / "external" / "JTNN-VAE"
    model = repo / "fast_molvae" / "moses-h450z56" / "model.iter-400000"
    vocab = repo / "data" / "moses" / "vocab.txt"
    encode_script = root / "scripts" / "jtvae_encode_backend.py"
    decode_script = root / "scripts" / "jtvae_decode_backend.py"
    return repo, model, vocab, encode_script, decode_script


@pytest.mark.integration
def test_integration_encode_decode_round_trip_smoke():
    """Optional real JTNN-VAE subprocess smoke test."""
    pytest.importorskip("rdkit")
    repo, model, vocab, encode_script, decode_script = _integration_paths()
    missing = [path for path in [repo, model, vocab, encode_script, decode_script] if not path.exists()]
    if missing:
        pytest.skip(f"JTNN-VAE integration files are missing: {missing}")

    wrapper = JTVAESubprocessWrapper(
        repo_path=repo,
        model_path=model,
        vocab_path=vocab,
        python_executable="python",
        encode_script=encode_script,
        decode_script=decode_script,
        device="cpu",
        batch_size=2,
        latent_layout={"tree_dim": 28, "graph_dim": 28},
    )
    smiles = ["CCO", "CCN", "c1ccccc1"]

    latents = wrapper.encode(smiles)
    decoded = wrapper.decode(latents)

    assert isinstance(latents, np.ndarray)
    assert latents.ndim == 2
    assert latents.shape[0] == len(smiles)
    assert len(decoded) == len(smiles)
    assert all(isinstance(value, str) for value in decoded)
