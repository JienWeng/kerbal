"""Optional PyTorch/XLA (TPU v6e-1) utilities with zero hard dependency on torch_xla."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

try:
    import torch_xla  # type: ignore[import-not-found]
except ImportError:
    torch_xla = None

try:
    import torch_xla.core.xla_model as _xm  # type: ignore[import-not-found]
except ImportError:
    _xm = None


def has_xla() -> bool:
    """Return True when ``torch_xla`` is importable and an XLA device is available."""
    if torch_xla is None and _xm is None:
        return False
    try:
        _ = get_xla_device()
        return True
    except Exception:
        return False


def is_xla_device(device: torch.device | str) -> bool:
    """Return True if ``device`` refers to an XLA/TPU device."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    return dev.type == "xla"


def get_xla_device() -> torch.device:
    """Return the active PyTorch/XLA device, raising a clear error if unavailable."""
    if torch_xla is not None and hasattr(torch_xla, "device"):
        return torch_xla.device()
    if _xm is not None and hasattr(_xm, "xla_device"):
        return _xm.xla_device()
    raise RuntimeError(
        "Requested XLA/TPU device (--device xla), but 'torch_xla' is not installed. "
        "Install PyTorch/XLA on a TPU runtime (e.g. Colab v6e-1) or pass --device cuda|cpu."
    )


def xla_sync() -> None:
    """Execute pending XLA lazy graph (``torch_xla.sync()`` / ``xm.mark_step()``)."""
    if torch_xla is not None and hasattr(torch_xla, "sync"):
        torch_xla.sync()
    elif _xm is not None and hasattr(_xm, "mark_step"):
        _xm.mark_step()


def resolve_device(device_spec: str) -> torch.device:
    """Resolve ``auto|cuda|xla|mps|cpu`` (or explicit device string) to a ``torch.device``."""
    spec = str(device_spec).strip()
    low = spec.lower()
    if low == "xla":
        return get_xla_device()
    if low != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if has_xla():
        return get_xla_device()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def state_dict_to_cpu(obj: Any) -> Any:
    """Recursively detach and move all tensors in a checkpoint structure to CPU."""
    if isinstance(obj, Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: state_dict_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [state_dict_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(state_dict_to_cpu(v) for v in obj)
    return obj
