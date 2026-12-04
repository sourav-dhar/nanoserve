"""The model registry: ``build_model`` loads a checkpoint and returns its forward object.

``build_model`` resolves the device and dtype, finds the checkpoint on disk (downloading it
if needed), reads and checks its config, looks the ``model_type`` up in ``_REGISTRY``, and
only then reads the weights, so an unsupported model never loads gigabytes first. A new
model is one entry in ``_REGISTRY`` and a new ``model/<name>.py``.
"""

from __future__ import annotations

import torch

from nanoserve.config import _ALLOWED_DTYPES, default_dtype, resolve_device
from nanoserve.model.loader import (
    ModelConfig,
    hf_token_from_env,
    load_config,
    load_weights,
    resolve_model_path,
)
from nanoserve.model.qwen3 import Qwen3ForCausalLM, _check_attention_backend

_REGISTRY = {"qwen3": Qwen3ForCausalLM}


def build_model(
    model: str,
    model_dir: str = "./models",
    device: str | None = None,
    dtype: torch.dtype | None = None,
    attention_backend: str = "reference",
) -> tuple[Qwen3ForCausalLM, ModelConfig, str]:
    """Load ``model`` and return ``(forward object, its config, the local checkpoint path)``.

    ``model`` is a local checkpoint directory or a Hub id (cached under ``model_dir``).
    ``device=None`` picks the best available device and ``dtype=None`` that device's default
    dtype (``nanoserve.config``). An explicit ``device`` must be one of ``DEVICES`` and be
    available (``resolve_device`` raises ``ValueError`` otherwise), and an explicit ``dtype``
    one of float32, float16 and bfloat16. A ``model_type`` with no entry in the registry
    raises ``ValueError`` listing the supported ones, before any weight is read. An unsupported
    ``attention_backend`` raises before the checkpoint is even located.
    """
    _check_attention_backend(attention_backend)  # before any path resolution or weight loading
    device = resolve_device(device)
    if dtype is None:
        dtype = default_dtype(device)
    elif dtype not in _ALLOWED_DTYPES:
        raise ValueError(
            f"unsupported dtype {dtype!r}; expected one of "
            f"{', '.join(str(d) for d in _ALLOWED_DTYPES)}"
        )

    path = resolve_model_path(model, model_dir, hf_token_from_env())
    config = load_config(path)
    cls = _REGISTRY.get(config.model_type)
    if cls is None:
        raise ValueError(
            f"unsupported model_type {config.model_type!r}; supported: "
            f"{', '.join(sorted(_REGISTRY))}"
        )
    weights = load_weights(path, device, dtype)
    return cls(weights, config, device, dtype, attention_backend), config, path


__all__ = ["ModelConfig", "Qwen3ForCausalLM", "build_model"]
