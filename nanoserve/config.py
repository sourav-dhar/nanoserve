"""Device and dtype resolution.

Two rules govern what the engine runs on. The first (R1) is the default dtype. On CUDA
we use BF16 only when the GPU supports it natively, which needs compute capability 8.0
or newer; otherwise we use FP32. We never pick FP16 silently, because its narrow range
changes the numerics, so a caller that wants it passes ``dtype=torch.float16`` explicitly.
On MPS we use BF16 when a small probe matmul succeeds, and FP32 when it does not. On CPU
the default is FP32.

The second (R2) is device selection. ``resolve_device`` accepts ``None``, ``"auto"``,
``"cuda"``, ``"mps"``, and ``"cpu"``. An explicitly requested device that is not available
raises ``ValueError`` instead of falling back, so a test that asks for ``"mps"`` can never
pass on the CPU by accident. Unknown strings, including ``"cuda:0"``, raise as well,
because multi-GPU is a non-goal.

Importing this module touches no accelerator. Availability checks and the BF16 probe run
only when the functions are called.
"""

from __future__ import annotations

import functools

import torch

DEVICES: tuple[str, ...] = ("cuda", "mps", "cpu")


def _is_available(device: str) -> bool:
    # Look the check up through its module at call time so tests can monkeypatch it.
    if device == "cuda":
        return torch.cuda.is_available()
    if device == "mps":
        return torch.backends.mps.is_available()
    return True


def resolve_device(preferred: str | None) -> str:
    """Return ``"cuda"``, ``"mps"``, or ``"cpu"`` for the requested device.

    ``None`` or ``"auto"`` picks the first available device in ``DEVICES``. An explicit
    device that is not available raises ``ValueError``.
    """
    if preferred is None or preferred == "auto":
        return next(device for device in DEVICES if _is_available(device))
    if preferred not in DEVICES:
        raise ValueError(f"unknown device '{preferred}'; expected one of auto, cuda, mps, cpu")
    if not _is_available(preferred):
        raise ValueError(f"device '{preferred}' was requested but is not available")
    return preferred


def _cuda_has_native_bf16() -> bool:
    return torch.cuda.is_bf16_supported(including_emulation=False)


@functools.cache
def _mps_supports_bf16() -> bool:
    """Probe with a 2x2 BF16 matmul on MPS; older macOS or torch builds raise."""
    try:
        x = torch.ones(2, 2, device="mps", dtype=torch.bfloat16)
        (x @ x).cpu()
    except (RuntimeError, TypeError):
        return False
    return True


def default_dtype(device: str) -> torch.dtype:
    """Return the default dtype for ``device`` under rule R1."""
    if device == "cuda":
        return torch.bfloat16 if _cuda_has_native_bf16() else torch.float32
    if device == "mps":
        return torch.bfloat16 if _mps_supports_bf16() else torch.float32
    if device == "cpu":
        return torch.float32
    raise ValueError(f"unknown device '{device}'; expected one of cuda, mps, cpu")
