"""Read a Qwen3 checkpoint: its ``config.json`` and its safetensors weights.

``load_config`` turns ``config.json`` (and ``generation_config.json``, when present) into a
``ModelConfig``, and refuses anything the engine's Qwen3 layers do not implement, so a
checkpoint with a different shape of model fails here, naming the field, and not later as a
wrong answer. ``load_weights`` streams the safetensors shards into one flat
``dict[str, Tensor]`` on the target device and dtype, with the checkpoint's own key names.
Nothing here builds an ``nn.Module``.

``build_model`` calls ``resolve_model_path``, ``load_config``, and ``load_weights`` in that
order, so the config check comes before any weight is read. For a Hub id the files may
already have been downloaded by then: ``resolve_model_path`` fetches the checkpoint before
``load_config`` looks at it.

The rope theta is read from the top level of ``config.json`` (where Qwen3-0.6B publishes it),
from ``rope_parameters`` (where transformers 5 writes it) or from ``rope_scaling`` (its legacy
alias); every location that holds one must agree, and a missing theta is an error and not a
silent default, because a wrong theta gives a plausible but wrong model.

Importing this module touches no accelerator and no network. ``HF_TOKEN`` is read from the
process environment by ``hf_token_from_env`` and passed on to ``huggingface_hub``; it is never
logged or stored.
"""

from __future__ import annotations

import glob
import json
import math
import numbers
import operator
import os
from dataclasses import dataclass, field
from typing import Any

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from nanoserve.config import _is_int

_DOWNLOAD_PATTERNS = ["*.safetensors", "*.json", "*.model", "*.txt", "tokenizer*"]
"""``*.txt`` brings Qwen3's ``merges.txt``."""


@dataclass
class ModelConfig:
    """The hyperparameters of a Qwen3 checkpoint, as ``load_config`` read them.

    ``max_position_embeddings`` is the checkpoint's own field, not a promise about the
    context length the engine serves: Qwen3-0.6B publishes 40960 in it, while ``FACTS.md``
    section 1 quotes 32,768. ``rope_theta`` is always a float.

    ``eos_token_ids`` holds the ids that end generation: those of ``generation_config.json``
    first, then those of ``config.json``, without repeats. It is empty when neither file
    names one. ``extra`` keeps the whole ``config.json`` for fields this class does not
    model.
    """

    model_type: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    eos_token_ids: list[int] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def num_query_groups(self) -> int:
        """The number of query heads that share each KV head."""
        return self.num_attention_heads // self.num_key_value_heads


def _require_key(raw: dict[str, Any], name: str) -> Any:
    if name not in raw:
        raise ValueError(f"config.json has no {name!r}")
    return raw[name]


def _positive_int(raw: dict[str, Any], name: str) -> int:
    value = _require_key(raw, name)
    if not _is_int(value) or operator.index(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return operator.index(value)


def _theta(value: object, where: str) -> float:
    message = f"rope_theta in {where} must be a positive finite number, got {value!r}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(message)  # noqa: TRY004
    try:
        theta = float(value)  # an int beyond the float range raises OverflowError
    except OverflowError:
        raise ValueError(message) from None
    if not math.isfinite(theta) or theta <= 0:
        raise ValueError(message)
    return theta


def _rope_object(raw: dict[str, Any], name: str) -> dict[str, Any] | None:
    value = raw.get(name)
    if value is not None and not isinstance(value, dict):
        raise ValueError(f"{name} must be an object or null, got {value!r}")
    return value


def _read_rope_theta(raw: dict[str, Any]) -> float:
    """The rope theta; every location that holds one must agree.

    The locations are the top level, ``rope_parameters`` and ``rope_scaling``. transformers
    5.22 treats ``rope_scaling`` as the legacy alias of ``rope_parameters``: a non-empty
    ``rope_scaling`` replaces ``rope_parameters`` wholesale, and its ``rope_theta`` wins over
    the top-level one. A config with both non-empty is refused, since transformers would
    silently discard one of them.
    """
    parameters = _rope_object(raw, "rope_parameters")
    scaling = _rope_object(raw, "rope_scaling")
    if parameters and scaling:
        raise ValueError(
            "rope_scaling and rope_parameters are both set; transformers would silently "
            "discard one of them, so set only one"
        )
    found: dict[str, float] = {}
    for where, holder in (
        ("config.json", raw),
        ("rope_parameters", parameters),
        ("rope_scaling", scaling),
    ):
        value = None if holder is None else holder.get("rope_theta")
        if value is not None:
            found[where] = _theta(value, where)
    if not found:
        raise ValueError(
            "config.json has no rope_theta: expected it at the top level, in rope_parameters "
            "or in rope_scaling"
        )
    if len(set(found.values())) > 1:
        places = ", ".join(f"{theta} in {where}" for where, theta in found.items())
        raise ValueError(f"rope_theta disagrees between locations: {places}")
    return next(iter(found.values()))


def _check_default_rope(raw: dict[str, Any]) -> None:
    """Refuse any rope scaling: only plain (``default``) rotary embeddings are implemented."""
    for field_name in ("rope_scaling", "rope_parameters"):
        value = _rope_object(raw, field_name)
        if value is None:
            continue
        for key, entry in value.items():
            if isinstance(entry, dict):
                raise ValueError(  # noqa: TRY004
                    f"{field_name}[{key!r}] is an object: nested per-layer rope parameters "
                    "are not supported yet (Gemma 3 uses them; see S05)"
                )
        for key in ("rope_type", "type"):
            if value.get(key, "default") != "default":
                raise ValueError(
                    f"{field_name}[{key!r}] is {value[key]!r}; only the default rope "
                    "(no scaling) is supported"
                )


def _eos_ids(source: str, value: object) -> list[int]:
    items = value if isinstance(value, list) else [value]
    ids: list[int] = []
    for item in items:
        if not _is_int(item) or operator.index(item) < 0:
            raise ValueError(
                f"eos_token_id in {source} must be a non-negative integer or a list of them, "
                f"got {value!r}"
            )
        ids.append(operator.index(item))
    return ids


def _read_eos_ids(path: str | os.PathLike[str], raw: dict[str, Any]) -> list[int]:
    """The generation config's eos ids first, then the config's, without repeats."""
    sources: list[tuple[str, object]] = []
    generation_path = os.path.join(path, "generation_config.json")
    if os.path.isfile(generation_path):
        with open(generation_path) as f:
            generation = json.load(f)
        if not isinstance(generation, dict):
            raise ValueError("generation_config.json must hold a JSON object")
        sources.append(("generation_config.json", generation.get("eos_token_id")))
    sources.append(("config.json", raw.get("eos_token_id")))
    merged: list[int] = []
    for source, value in sources:
        if value is None:
            continue
        for eos_id in _eos_ids(source, value):
            if eos_id not in merged:
                merged.append(eos_id)
    return merged


def load_config(path: str | os.PathLike[str]) -> ModelConfig:
    """Read ``<path>/config.json`` (and ``generation_config.json`` if present).

    A missing required key raises ``ValueError`` naming it. The required keys are
    ``model_type``, ``vocab_size``, ``hidden_size``, ``num_hidden_layers``,
    ``num_attention_heads``, ``num_key_value_heads``, ``head_dim``, ``intermediate_size``,
    ``max_position_embeddings``, and a ``rope_theta`` (top level, in ``rope_parameters`` or in
    ``rope_scaling``; ``rope_scaling`` and ``rope_parameters`` must not both be non-empty).
    The sizes must be positive integers, and the number of query heads must be a multiple of
    the number of KV heads. ``rms_norm_eps`` defaults to 1e-6 and ``tie_word_embeddings`` to
    False.

    The checkpoint must be what the engine's Qwen3 layers compute, so these raise
    ``ValueError`` naming the field: any rope scaling (including nested per-layer rope
    parameters), ``attention_bias`` true, a ``hidden_act`` other than ``silu``,
    ``use_sliding_window`` true, and any ``layer_types`` entry other than ``full_attention``.
    ``max_position_embeddings`` is stored as published and is not checked against any context
    length.
    """
    with open(os.path.join(path, "config.json")) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("config.json must hold a JSON object")  # noqa: TRY004

    model_type = _require_key(raw, "model_type")
    if not isinstance(model_type, str):
        raise ValueError(f"model_type must be a string, got {model_type!r}")  # noqa: TRY004
    sizes = {
        name: _positive_int(raw, name)
        for name in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
            "max_position_embeddings",
        )
    }
    if sizes["num_attention_heads"] % sizes["num_key_value_heads"] != 0:
        raise ValueError(
            f"num_attention_heads ({sizes['num_attention_heads']}) must be a multiple of "
            f"num_key_value_heads ({sizes['num_key_value_heads']})"
        )

    eps = raw.get("rms_norm_eps", 1e-6)
    if isinstance(eps, bool) or not isinstance(eps, numbers.Real) or not 0 < eps < math.inf:
        raise ValueError(f"rms_norm_eps must be a positive finite number, got {eps!r}")
    tie = raw.get("tie_word_embeddings", False)
    if not isinstance(tie, bool):
        raise ValueError(f"tie_word_embeddings must be a bool, got {tie!r}")  # noqa: TRY004

    _check_default_rope(raw)  # first: scaling without a theta should report the scaling
    rope_theta = _read_rope_theta(raw)
    if raw.get("attention_bias"):
        raise ValueError(f"attention_bias is {raw['attention_bias']!r}; only no bias is supported")
    if raw.get("hidden_act", "silu") != "silu":
        raise ValueError(f"hidden_act is {raw['hidden_act']!r}; only 'silu' is supported")
    if raw.get("use_sliding_window"):
        raise ValueError("use_sliding_window is true; sliding-window attention is not supported")
    layer_types = raw.get("layer_types")
    if layer_types is not None:
        if not isinstance(layer_types, list) or any(t != "full_attention" for t in layer_types):
            raise ValueError(
                f"layer_types must be a list of 'full_attention' entries, got {layer_types!r}"
            )
        if len(layer_types) != sizes["num_hidden_layers"]:
            raise ValueError(
                f"layer_types has {len(layer_types)} entries but num_hidden_layers is "
                f"{sizes['num_hidden_layers']}"
            )

    return ModelConfig(
        model_type=model_type,
        rms_norm_eps=float(eps),
        rope_theta=rope_theta,
        tie_word_embeddings=tie,
        eos_token_ids=_read_eos_ids(path, raw),
        extra=raw,
        **sizes,
    )


def load_weights(
    path: str | os.PathLike[str], device: str, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    """Load every ``*.safetensors`` shard in ``path`` into one dict on ``device`` as ``dtype``.

    Shards are read in sorted order, one tensor at a time with ``safe_open`` (not
    ``load_file``, which holds a whole shard in memory), and each tensor is moved and cast
    as it is read, so the staging overhead beyond the returned dict is about one tensor at a
    time (the dict itself holds every weight). No shard raises ``FileNotFoundError``,
    and a key that appears in two shards raises ``ValueError``.
    """
    shards = sorted(glob.glob(os.path.join(glob.escape(path), "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"no .safetensors weights found in {os.fspath(path)}")

    weights: dict[str, torch.Tensor] = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():  # noqa: SIM118 (safe_open's handle is not a mapping)
                if name in weights:
                    raise ValueError(f"weight {name!r} appears in more than one shard ({shard})")
                weights[name] = handle.get_tensor(name).to(device=device, dtype=dtype)
    return weights


def _local_dir(model: str, model_dir: str) -> str:
    return os.path.join(model_dir, model.replace("/", "__"))


def download_model(model: str, model_dir: str, token: str | None = None) -> str:
    """Download ``model`` from the Hub into ``<model_dir>/<model with "/" as "__">``.

    Only weights, JSON files, tokenizer files, and ``*.txt`` (Qwen3's ``merges.txt``) are
    fetched. Returns the local path.
    """
    return snapshot_download(
        repo_id=model,
        local_dir=_local_dir(model, model_dir),
        token=token,
        allow_patterns=_DOWNLOAD_PATTERNS,
    )


def resolve_model_path(model: str, model_dir: str, token: str | None = None) -> str:
    """Return a local directory holding the checkpoint, downloading it if needed.

    ``model`` itself is returned when it is a directory. Otherwise the cached
    ``<model_dir>/<model with "/" as "__">`` is returned when it holds a ``*.safetensors``
    file, and anything else downloads through ``download_model``.
    """
    if os.path.isdir(model):
        return model
    cached = _local_dir(model, model_dir)
    if glob.glob(os.path.join(glob.escape(cached), "*.safetensors")):
        return cached
    return download_model(model, model_dir, token)


def hf_token_from_env() -> str | None:
    """The ``HF_TOKEN`` environment variable, or ``None`` when it is unset or empty."""
    return os.environ.get("HF_TOKEN") or None
