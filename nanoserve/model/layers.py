"""The decoder-block primitives, written as functions over weight tensors.

There are no ``nn.Module`` submodules here. The model holds the checkpoint as a flat
dict of tensors and calls these functions directly, so loading a safetensors file is a
plain assignment with no name remapping, and the forward pass reads top to bottom like
the math it implements.

Every function is checked against the Hugging Face Qwen3 module it replaces, in
``tests/test_layers.py``. Where the order of operations matters for the rounding (the
RMSNorm weight multiply), we copy Hugging Face's order, not the textbook one.
"""

from __future__ import annotations

import math
import numbers

import torch

from nanoserve.kv.block_allocator import _is_int

_ACCEPTED_INTEGER_DTYPES = "int8, int16, int32, int64, uint8, uint16, uint32 or uint64"


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Root-mean-square norm over the last dimension, in Hugging Face's order.

    ``x`` has any leading shape and ``weight`` is ``(x.shape[-1],)``. The normalisation
    runs in float32 and is cast back to the input dtype, and only then is it multiplied
    by the weight, in the input dtype. In float32 that is the same as multiplying first,
    but in bfloat16 the two roundings differ, so the order matters for parity.

    Qwen3 uses this on the hidden state and, per head, as its QK-Norm.
    """
    dtype = x.dtype
    x = x.float()
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return weight * x.to(dtype)


def rms_norm_gemma(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Gemma's root-mean-square norm over the last dimension (HF ``Gemma3RMSNorm``).

    ``x`` has any leading shape and ``weight`` is ``(x.shape[-1],)``. Everything runs in
    float32: ``x * rsqrt(mean(x^2) + eps) * (1 + weight)``, and the result is cast back to
    the input dtype only at the very end. That differs from ``rms_norm`` (Qwen3), which
    casts first and multiplies by a bare ``weight`` in the input dtype; in bfloat16 the
    two roundings differ, so the order matters for parity.

    Gemma uses this on the hidden state, per head as its QK-Norm, and for its four
    per-layer norms (input, post-attention, pre-feedforward, post-feedforward).
    """
    dtype = x.dtype
    x = x.float()
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(variance + eps)
    return (x * (1.0 + weight.float())).to(dtype)


def _is_integer_dtype(dtype: torch.dtype) -> bool:
    """True for every integer dtype (signed or unsigned); false for bool, float and complex."""
    return not (dtype is torch.bool or dtype.is_floating_point or dtype.is_complex)


def _check_rope_args(positions: torch.Tensor, head_dim: object, theta: object) -> None:
    if not _is_int(head_dim) or head_dim < 2 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be a positive even integer, got {head_dim!r}")
    if positions.ndim != 1:
        raise ValueError(f"positions must be 1-D, got shape {tuple(positions.shape)}")
    if positions.dtype is torch.bool or positions.is_floating_point() or positions.is_complex():
        raise ValueError(
            f"positions must be an integer tensor ({_ACCEPTED_INTEGER_DTYPES}), "
            f"got dtype {positions.dtype}"
        )
    if isinstance(theta, bool) or not isinstance(theta, numbers.Real):
        raise ValueError(f"theta must be a positive finite number, got {theta!r}")  # noqa: TRY004
    try:
        finite_positive = math.isfinite(theta) and theta > 0
    except OverflowError:  # an int beyond the float range
        finite_positive = False
    if not finite_positive:
        raise ValueError(f"theta must be a positive finite number, got {theta!r}")


def build_rope_cache(
    positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rotary cos and sin for a set of absolute positions.

    ``positions`` is a 1-D integer tensor, on the device the model runs on; the cache is
    built there too. It need not be contiguous or sorted, so a decode step can ask for
    the positions ``[7, 3, 100]`` of three different sequences. Returns ``cos, sin``,
    each ``(len(positions), head_dim)``, in the neox layout: the first and second halves
    of the head share the same angles.

    The angles are computed in float32 and only then cast to ``dtype``. Not float64,
    because MPS has none.
    """
    _check_rope_args(positions, head_dim, theta)
    exponent = torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (exponent / head_dim))
    angles = positions.float().unsqueeze(1) * inv_freq.unsqueeze(0)  # (T, head_dim / 2)
    angles = torch.cat((angles, angles), dim=-1)  # (T, head_dim)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries and keys by the angles in ``cos`` and ``sin``.

    ``q`` is ``(T, num_query_heads, head_dim)``, ``k`` is ``(T, num_kv_heads, head_dim)``,
    and ``cos`` and ``sin`` are ``(T, head_dim)``, shared by every head.
    """
    cos = cos.unsqueeze(1)  # (T, 1, head_dim)
    sin = sin.unsqueeze(1)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def swiglu_mlp(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """The gated MLP: ``down(silu(gate(x)) * up(x))``.

    Weights are ``(out_features, in_features)``, as Hugging Face stores them.
    """
    gate = torch.nn.functional.linear(x, gate_weight)
    up = torch.nn.functional.linear(x, up_weight)
    return torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, down_weight)


def geglu_mlp(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """Gemma's gated MLP (HF ``Gemma3MLP``): ``down(gelu_tanh(gate(x)) * up(x))``.

    The activation is the tanh approximation of GELU (``hidden_activation`` is
    ``gelu_pytorch_tanh``), not the exact erf form: the two differ by far more than
    rounding. Weights are ``(out_features, in_features)``, as Hugging Face stores them.
    """
    gate = torch.nn.functional.linear(x, gate_weight)
    up = torch.nn.functional.linear(x, up_weight)
    activated = torch.nn.functional.gelu(gate, approximate="tanh")
    return torch.nn.functional.linear(activated * up, down_weight)


def scaled_embedding(input_ids: torch.Tensor, weight: torch.Tensor, scale: float) -> torch.Tensor:
    """Embedding lookup times ``scale`` (HF ``Gemma3TextScaledWordEmbedding``).

    ``weight`` is ``(vocab_size, hidden_size)`` and ``scale`` is ``hidden_size ** 0.5``.
    HF builds the scalar as a float32 tensor and casts it to the weight dtype before the
    multiply, so in bfloat16 the scale itself is rounded first (``sqrt(48)`` is not
    representable). Multiplying by the float32 scalar would round differently.
    """
    scale_tensor = torch.tensor(scale, dtype=torch.float32, device=weight.device)
    return torch.nn.functional.embedding(input_ids, weight) * scale_tensor.to(weight.dtype)


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T``, with the weight stored ``(out_features, in_features)`` and no bias."""
    return torch.nn.functional.linear(x, weight)
