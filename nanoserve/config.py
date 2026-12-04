"""Device and dtype resolution, engine configuration, and sampling parameters.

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

``EngineConfig`` sizes the KV cache and the batch budgets, and ``SamplingParams`` controls
how each request turns logits into tokens. Both validate their fields when they are built,
so a bad value fails at construction and names the field. ``EngineConfig.from_env`` reads
the engine settings listed in ``.env.example``; nothing in this module stores a secret.

Importing this module touches no accelerator. Availability checks and the BF16 probe run
only when the functions are called. Building an ``EngineConfig`` calls them in the calling
process: with a CUDA device and no explicit dtype, ``torch.cuda.is_bf16_supported`` calls
``torch.cuda.current_device()``, which initializes CUDA, and on MPS the BF16 probe runs a
small matmul. Even with an explicit dtype, ``resolve_device`` calls ``torch.cuda.is_available()``,
which by default also initializes CUDA and so poisons a later fork (torch's documented
``PYTORCH_NVML_BASED_CUDA_CHECK=1`` avoids that for the availability check only). A CUDA
context does not survive a fork, so build the config in the process that will own the device.
"""

from __future__ import annotations

import functools
import math
import numbers
import operator
import os
from collections.abc import Callable
from dataclasses import dataclass, field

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
        raise ValueError(
            f"unknown device {preferred!r}; expected one of auto, {', '.join(DEVICES)}"
        )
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
    raise ValueError(f"unknown device {device!r}; expected one of {', '.join(DEVICES)}")


_ALLOWED_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.float16, torch.bfloat16)
_ATTENTION_BACKENDS: tuple[str, ...] = ("reference", "triton")


_INT64_MAX = 2**63 - 1
# torch.Generator.manual_seed accepts exactly this range (checked against torch 2.15).
_SEED_MIN, _SEED_MAX = -(2**63), 2**64 - 1


def _is_int(value: object) -> bool:
    """True for ``int`` and numpy integers, never for bool.

    Anything else that merely defines ``__index__`` is refused, such as a 0-d torch tensor,
    because ``torch.tensor(True)`` would otherwise slip past the rule that bool is not an int.
    """
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _require_int(name: str, value: object, *, optional: bool = False) -> int | None:
    """Return ``value`` as a plain ``int`` (or None when optional), else raise ``ValueError``."""
    if optional and value is None:
        return None
    if not _is_int(value):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return operator.index(value)


def _require_seed(name: str, value: object, *, optional: bool = False) -> int | None:
    """Like ``_require_int``, and the value must fit ``torch.Generator.manual_seed``."""
    seed = _require_int(name, value, optional=optional)
    if seed is not None and not _SEED_MIN <= seed <= _SEED_MAX:
        raise ValueError(f"{name} must be between {_SEED_MIN} and {_SEED_MAX}, got {seed}")
    return seed


def _require_number(name: str, value: object) -> None:
    # ValueError on purpose: every bad config value fails the same way, and names the field.
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a number, got {value!r}")  # noqa: TRY004


def _require_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")  # noqa: TRY004


def _env_text(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value else None


def _env_number(name: str, parse: Callable[[str], int | float]) -> int | float | None:
    value = _env_text(name)
    if value is None:
        return None
    try:
        return parse(value)
    except ValueError:
        kind = "an integer" if parse is int else "a number"
        raise ValueError(f"{name} must be {kind}, got {value!r}") from None


@dataclass
class EngineConfig:
    """How the engine is sized and where the model comes from.

    The three budgets that matter for serving throughput are the following.

    - ``block_size`` is the number of tokens of KV cache in one physical block. Smaller
      blocks waste less memory on the last, partly filled block of each sequence, while
      larger blocks mean fewer block-table lookups. The default is 16.
    - ``max_num_seqs`` is the largest number of sequences the scheduler runs at once.
    - ``max_num_batched_tokens`` is the largest number of tokens, prefill and decode
      together, in one forward pass. It sets the balance between prefill latency and
      decode throughput.

    ``num_kv_blocks`` is normally left as ``None`` and computed at load time from the free
    memory after the weights are resident, using ``gpu_memory_utilization``. Set it
    explicitly only to pin a fixed cache for a reproducible benchmark.

    ``device`` and ``dtype`` are resolved in ``__post_init__``. ``"auto"`` becomes the first
    available device (see ``resolve_device``), and ``dtype=None`` becomes the default for
    that device (see ``default_dtype``). A dtype passed explicitly is kept as given. After
    construction ``device`` is one of ``"cuda"``, ``"mps"``, ``"cpu"`` and ``dtype`` is one
    of ``float32``, ``float16``, ``bfloat16``.

    The integer fields (``seed``, ``block_size``, ``max_num_seqs``, ``max_num_batched_tokens``,
    ``max_model_len``, ``num_kv_blocks``) must be integers, and any integer type such as a
    numpy integer is stored as a plain ``int``; a ``bool``, a float, or a string raises
    ``ValueError``. ``seed`` must also fit ``torch.Generator.manual_seed`` (``-2**63`` to
    ``2**64 - 1``). ``gpu_memory_utilization`` must be a number and ``enable_preemption`` a
    ``bool``.

    The class is mutable on purpose, because later stages fill ``num_kv_blocks`` and
    ``max_model_len`` at load time. Validation runs only at construction, so treat every
    other field as read-only by convention: assigning to it afterwards skips the checks.
    ``dtype`` is annotated ``torch.dtype | None`` because ``None`` is the "choose for me"
    default; once construction finishes it is never ``None``.

    Only ``preemption_mode="recompute"`` exists; ``"swap"`` raises ``ValueError``. The
    ``"triton"`` attention backend needs the resolved device to be ``"cuda"``; the check
    does not import Triton.
    """

    model: str = "Qwen/Qwen3-0.6B"
    model_dir: str = "./models"
    dtype: torch.dtype | None = None
    device: str = "auto"
    seed: int = 0

    # KV cache and batching budgets
    block_size: int = 16
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 8192
    max_model_len: int | None = None  # defaults to the model's context length
    gpu_memory_utilization: float = 0.90
    num_kv_blocks: int | None = None  # computed from free memory when None

    # Scheduler behavior
    enable_preemption: bool = True
    preemption_mode: str = "recompute"

    # Attention backend: "reference" (pure PyTorch) or "triton" (CUDA only)
    attention_backend: str = "reference"

    def __post_init__(self) -> None:
        self.device = resolve_device(self.device)
        if self.dtype is None:
            self.dtype = default_dtype(self.device)
        if self.dtype not in _ALLOWED_DTYPES:
            raise ValueError(f"dtype must be one of float32, float16, bfloat16, got {self.dtype!r}")
        self.seed = _require_seed("seed", self.seed)
        for name in ("block_size", "max_num_seqs", "max_num_batched_tokens"):
            setattr(self, name, _require_int(name, getattr(self, name)))
        for name in ("max_model_len", "num_kv_blocks"):
            setattr(self, name, _require_int(name, getattr(self, name), optional=True))
        _require_number("gpu_memory_utilization", self.gpu_memory_utilization)
        _require_bool("enable_preemption", self.enable_preemption)
        if self.block_size < 1:
            raise ValueError(f"block_size must be at least 1, got {self.block_size}")
        if self.max_num_seqs < 1:
            raise ValueError(f"max_num_seqs must be at least 1, got {self.max_num_seqs}")
        if self.max_num_batched_tokens < self.block_size:
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) must be at least "
                f"block_size ({self.block_size})"
            )
        if self.max_model_len is not None and self.max_model_len < 1:
            raise ValueError(f"max_model_len must be None or at least 1, got {self.max_model_len}")
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError(
                f"gpu_memory_utilization must be in (0, 1], got {self.gpu_memory_utilization}"
            )
        if self.num_kv_blocks is not None and self.num_kv_blocks < 1:
            raise ValueError(f"num_kv_blocks must be None or at least 1, got {self.num_kv_blocks}")
        if self.preemption_mode == "swap":
            raise ValueError("swap preemption is not implemented; use preemption_mode='recompute'")
        if self.preemption_mode != "recompute":
            raise ValueError(f"preemption_mode must be 'recompute', got {self.preemption_mode!r}")
        if self.attention_backend not in _ATTENTION_BACKENDS:
            raise ValueError(
                f"attention_backend must be one of reference, triton, "
                f"got {self.attention_backend!r}"
            )
        if self.attention_backend == "triton" and self.device != "cuda":
            raise ValueError(
                f"attention_backend 'triton' needs device 'cuda', but the device is '{self.device}'"
            )

    @classmethod
    def from_env(cls, **overrides: object) -> EngineConfig:
        """Build a config from environment variables, with keyword overrides on top.

        An unset or empty variable means the field default. Overrides win over the
        environment, and the merged values are validated together in one construction.
        An unknown override raises ``TypeError``, and a value that does not parse as
        an integer or number raises ``ValueError`` naming the variable.
        """
        env_values = {
            "model": _env_text("MODEL_ID"),
            "model_dir": _env_text("MODEL_DIR"),
            "device": _env_text("NANOSERVE_DEVICE"),
            "block_size": _env_number("NANOSERVE_BLOCK_SIZE", int),
            "max_num_seqs": _env_number("NANOSERVE_MAX_NUM_SEQS", int),
            "max_num_batched_tokens": _env_number("NANOSERVE_MAX_NUM_BATCHED_TOKENS", int),
            "gpu_memory_utilization": _env_number("NANOSERVE_GPU_MEMORY_UTILIZATION", float),
            "attention_backend": _env_text("NANOSERVE_ATTENTION_BACKEND"),
        }
        values = {name: value for name, value in env_values.items() if value is not None}
        return cls(**{**values, **overrides})


@dataclass
class SamplingParams:
    """Per-request decoding controls.

    ``temperature == 0`` selects greedy decoding, in which case ``top_k`` and ``top_p`` are
    ignored. Otherwise the logits are divided by the temperature and then truncated to the
    ``top_k`` highest tokens (``-1`` disables this) and to the smallest set whose
    cumulative probability reaches ``top_p``. A ``top_p`` below ``1.0`` keeps only that
    smallest set (nucleus sampling), and ``1.0`` disables the cut. ``max_tokens`` and
    ``top_k`` must be integers. ``stop`` holds strings that end generation and
    ``stop_token_ids`` holds token ids that do, each a non-negative integer that fits an int64
    and is stored as a plain ``int``; this class only validates them and does no matching.
    """

    max_tokens: int = 128
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    stop: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False
    seed: int | None = None

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0

    def __post_init__(self) -> None:
        self.max_tokens = _require_int("max_tokens", self.max_tokens)
        self.top_k = _require_int("top_k", self.top_k)
        self.seed = _require_seed("seed", self.seed, optional=True)
        _require_number("temperature", self.temperature)
        _require_number("top_p", self.top_p)
        _require_bool("ignore_eos", self.ignore_eos)
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be at least 1, got {self.max_tokens}")
        if not (math.isfinite(self.temperature) and self.temperature >= 0.0):
            raise ValueError(f"temperature must be finite and non-negative, got {self.temperature}")
        if self.top_k != -1 and self.top_k < 1:
            raise ValueError(f"top_k must be -1 or at least 1, got {self.top_k}")
        if self.top_k > _INT64_MAX:
            # The sampler packs top_k into an int64 tensor, which a larger value overflows.
            raise ValueError(f"top_k must be at most {_INT64_MAX}, got {self.top_k}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if not isinstance(self.stop, list) or not all(
            isinstance(item, str) and item for item in self.stop
        ):
            raise ValueError(f"stop must be a list of non-empty strings, got {self.stop!r}")
        ids = self.stop_token_ids
        if not isinstance(ids, list) or not all(
            _is_int(item) and 0 <= operator.index(item) <= _INT64_MAX for item in ids
        ):
            raise ValueError(
                "stop_token_ids must be a list of ints from 0 to 2**63 - 1, "
                f"got {self.stop_token_ids!r}"
            )
        self.stop_token_ids = [operator.index(item) for item in ids]
