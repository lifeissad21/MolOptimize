"""Small PyTorch runtime utilities."""

from __future__ import annotations

import torch


def resolve_torch_device(device_config: str = "auto") -> torch.device:
    """Resolve the best available PyTorch device.

    Priority for ``auto`` is CUDA, then Apple MPS, then CPU.
    """
    if device_config != "auto":
        return torch.device(device_config)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
