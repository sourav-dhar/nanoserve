"""Read a Qwen3 or text-only Gemma 3 checkpoint: its ``config.json`` and its safetensors weights.

``load_config`` turns ``config.json`` (and ``generation_config.json``, when present) into a
``ModelConfig``, and refuses anything the engine's layers do not implement (Qwen3, and Gemma 3
with ``model_type`` ``gemma3_text``), so a checkpoint with a different shape of model fails
here, naming the field, and not later as a wrong answer. ``load_weights`` streams the
safetensors shards into one flat ``dict[str, Tensor]`` on the target device and dtype, with
the checkpoint's own key names. Nothing here builds an ``nn.Module``.

``build_model`` calls ``resolve_model_path``, ``load_config``, and ``load_weights`` in that
order, so the config check comes before any weight is read. For a Hub id the files may
already have been downloaded by then: ``resolve_model_path`` fetches the checkpoint before
``load_config`` looks at it.

The rope theta is read from the top level of ``config.json`` (where Qwen3-0.6B publishes it),
from ``rope_parameters`` (where transformers 5 writes it) or from ``rope_scaling`` (its legacy
alias); every location that holds one must agree, and a missing theta is an error and not a
silent default, because a wrong theta gives a plausible but wrong model. Gemma 3 has two
thetas, the global one (full attention layers) and a local one (sliding attention layers), each
with its own set of locations (``_read_gemma_rope``).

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
    """The hyperparameters of a Qwen3 or Gemma 3 checkpoint, as ``load_config`` read them.

    ``max_position_embeddings`` is the checkpoint's own field, not a promise about the
    context length the engine serves: Qwen3-0.6B publishes 40960 in it, while ``FACTS.md``
    section 1 quotes 32,768. ``rope_theta`` is always a float.

    ``eos_token_ids`` holds the ids that end generation: those of ``generation_config.json``
    first, then those of ``config.json``, without repeats. It is empty when neither file
    names one. ``extra`` keeps the whole ``config.json`` for fields this class does not
    model.

    ``layer_types`` holds ``num_hidden_layers`` entries, each ``full_attention`` or
    ``sliding_attention`` (``load_config`` always fills it: every Qwen3 layer is
    ``full_attention``). ``sliding_window``, ``rope_local_theta`` and ``query_pre_attn_scalar``
    are Gemma 3's and are ``None`` for Qwen3. For Gemma, ``rope_theta`` is the global theta
    (full attention layers) and ``rope_local_theta`` the one of the sliding attention layers.
    All four fields have defaults so a hand-built config of the Qwen3 fields still works.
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
    layer_types: list[str] = field(default_factory=list)
    sliding_window: int | None = None
    rope_local_theta: float | None = None
    query_pre_attn_scalar: float | None = None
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


def _positive_finite(value: object, label: str) -> float:
    """``value`` as a float, which must be a positive finite number (bool and str are refused)."""
    message = f"{label} must be a positive finite number, got {value!r}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(message)  # noqa: TRY004
    try:
        number = float(value)  # an int beyond the float range raises OverflowError
    except OverflowError:
        raise ValueError(message) from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(message)
    return number


def _collect_thetas(places: list[tuple[str, str, Any]]) -> dict[str, float]:
    """The thetas present among ``(key, where, value)`` places, by ``where``; ``None`` is absent."""
    return {
        where: _positive_finite(value, f"{key} in {where}")
        for key, where, value in places
        if value is not None
    }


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
    found = _collect_thetas(
        [
            ("rope_theta", where, None if holder is None else holder.get("rope_theta"))
            for where, holder in (
                ("config.json", raw),
                ("rope_parameters", parameters),
                ("rope_scaling", scaling),
            )
        ]
    )
    return _agreed_theta(
        found,
        "rope_theta",
        "config.json has no rope_theta: expected it at the top level, in rope_parameters "
        "or in rope_scaling",
    )


def _agreed_theta(found: dict[str, float], name: str, missing: str) -> float:
    """The one theta that every location in ``found`` holds; none or a clash raises."""
    if not found:
        raise ValueError(missing)
    if len(set(found.values())) > 1:
        places = ", ".join(f"{theta} in {where}" for where, theta in found.items())
        raise ValueError(f"{name} disagrees between locations: {places}")
    return next(iter(found.values()))


def _check_default_rope_type(holder: dict[str, Any], where: str) -> None:
    for key in ("rope_type", "type"):
        if holder.get(key, "default") != "default":
            raise ValueError(
                f"{where}[{key!r}] is {holder[key]!r}; only the default rope (no scaling) is "
                "supported"
            )


def _reject_nested_rope_objects(value: dict[str, Any], field_name: str) -> None:
    """Refuse a dict-valued entry: per-layer rope objects nested in ``field_name``."""
    for key, entry in value.items():
        if isinstance(entry, dict):
            raise ValueError(  # noqa: TRY004
                f"{field_name}[{key!r}] is an object: nested per-layer rope parameters "
                "are not supported here (gemma3_text reads them only from rope_parameters)"
            )


def _check_default_rope(raw: dict[str, Any]) -> None:
    """Refuse any rope scaling: only plain (``default``) rotary embeddings are implemented."""
    for field_name in ("rope_scaling", "rope_parameters"):
        value = _rope_object(raw, field_name)
        if value is None:
            continue
        _reject_nested_rope_objects(value, field_name)
        _check_default_rope_type(value, field_name)


# Defined here once: the Gemma model imports LAYER_TYPES, and the registry in
# ``nanoserve.model`` is tested to hold exactly SUPPORTED_MODEL_TYPES (the loader cannot import
# the registry: the models import this module).
LAYER_TYPES = ("full_attention", "sliding_attention")
SUPPORTED_MODEL_TYPES = ("gemma3_text", "qwen3")
_SUPPORTED_TYPES = ", ".join(SUPPORTED_MODEL_TYPES)


def _read_gemma_rope(raw: dict[str, Any]) -> tuple[float, float]:
    """Gemma 3's ``(global theta, local theta)``; every location that holds one must agree.

    The global theta (full attention layers) may sit at the top level (``rope_theta``, as
    google/gemma-3-1b-it publishes it), in ``rope_parameters["full_attention"]`` (what
    transformers 5 writes) or in ``rope_scaling`` (the legacy alias, which transformers merges
    into the ``full_attention`` object). The local theta (sliding attention layers) is the
    top-level ``rope_local_base_freq`` or ``rope_parameters["sliding_attention"]``. A missing
    theta raises, since transformers would silently use 1e6 and 1e4. ``rope_scaling`` and a
    non-empty ``rope_parameters`` together raise (as in ``_read_rope_theta``); a non-empty
    ``rope_parameters`` must hold both layer-type objects; any non-default rope type raises.
    """
    parameters = _rope_object(raw, "rope_parameters")
    scaling = _rope_object(raw, "rope_scaling")
    if parameters and scaling:
        raise ValueError(
            "rope_scaling and rope_parameters are both set; transformers would silently "
            "discard or merge one of them, so set only one"
        )
    full: dict[str, Any] | None = None
    sliding: dict[str, Any] | None = None
    if parameters:
        for key in LAYER_TYPES:
            if not isinstance(parameters.get(key), dict):
                raise ValueError(  # noqa: TRY004
                    "rope_parameters must hold one object per layer type, 'full_attention' and "
                    f"'sliding_attention'; {key!r} is {parameters.get(key)!r}"
                )
            _check_default_rope_type(parameters[key], f"rope_parameters[{key!r}]")
        full, sliding = parameters["full_attention"], parameters["sliding_attention"]
    if scaling:
        # transformers merges rope_scaling into the full_attention object only, so per-layer
        # objects nested in it would be silently misread
        _reject_nested_rope_objects(scaling, "rope_scaling")
        _check_default_rope_type(scaling, "rope_scaling")

    global_theta = _agreed_theta(
        _collect_thetas(
            [
                ("rope_theta", "config.json", raw.get("rope_theta")),
                ("rope_theta", "rope_parameters['full_attention']", (full or {}).get("rope_theta")),
                ("rope_theta", "rope_scaling", (scaling or {}).get("rope_theta")),
            ]
        ),
        "rope_theta",
        "config.json has no global rope_theta: expected it at the top level, in "
        "rope_parameters['full_attention'] or in rope_scaling",
    )
    local_theta = _agreed_theta(
        _collect_thetas(
            [
                ("rope_local_base_freq", "config.json", raw.get("rope_local_base_freq")),
                (
                    "rope_theta",
                    "rope_parameters['sliding_attention']",
                    (sliding or {}).get("rope_theta"),
                ),
            ]
        ),
        "rope_local_base_freq",
        "config.json has no local rope theta: expected rope_local_base_freq at the top level "
        "or a rope_theta in rope_parameters['sliding_attention']",
    )
    return global_theta, local_theta


def _read_gemma_layer_types(raw: dict[str, Any], num_layers: int) -> list[str]:
    """``layer_types`` when present, else derived from ``sliding_window_pattern`` as HF does.

    A list that is present wins over the pattern (as in HF). Derived: layer ``i`` is
    ``sliding_attention`` unless ``(i + 1) % pattern == 0``. Neither raises, since HF would
    silently assume pattern 6. The private ``_sliding_window_pattern`` that HF writes next to
    ``layer_types`` is not read.
    """
    layer_types = raw.get("layer_types")
    if layer_types is None:
        if raw.get("sliding_window_pattern") is None:
            raise ValueError(
                "config.json has neither layer_types nor sliding_window_pattern, so the "
                "layers that slide are unknown"
            )
        pattern = _positive_int(raw, "sliding_window_pattern")
        return [
            "full_attention" if (i + 1) % pattern == 0 else "sliding_attention"
            for i in range(num_layers)
        ]
    if not isinstance(layer_types, list):
        raise ValueError(f"layer_types must be a list, got {layer_types!r}")  # noqa: TRY004
    if len(layer_types) != num_layers:
        raise ValueError(
            f"layer_types has {len(layer_types)} entries but num_hidden_layers is {num_layers}"
        )
    for i, entry in enumerate(layer_types):
        if entry not in LAYER_TYPES:
            raise ValueError(
                f"layer_types[{i}] is {entry!r}; expected 'full_attention' or 'sliding_attention'"
            )
    return list(layer_types)


def _check_attention_bias(raw: dict[str, Any]) -> None:
    """Refuse ``attention_bias`` true, for both models: the engine's projections have no bias."""
    if raw.get("attention_bias"):
        raise ValueError(f"attention_bias is {raw['attention_bias']!r}; only no bias is supported")


def _check_gemma_variant(raw: dict[str, Any]) -> None:
    """Refuse Gemma 3 variants the engine does not implement (``attention_bias`` aside)."""
    for name in ("attn_logit_softcapping", "final_logit_softcapping"):
        if raw.get(name) is not None:
            raise ValueError(
                f"{name} is {raw[name]!r}; the engine does not implement logit soft-capping"
            )
    if raw.get("use_bidirectional_attention"):
        raise ValueError("use_bidirectional_attention is true; only causal attention is supported")
    activation = _require_key(raw, "hidden_activation")
    if activation != "gelu_pytorch_tanh":
        raise ValueError(
            f"hidden_activation is {activation!r}; only 'gelu_pytorch_tanh' is supported"
        )


def _read_query_pre_attn_scalar(raw: dict[str, Any]) -> float:
    return _positive_finite(_require_key(raw, "query_pre_attn_scalar"), "query_pre_attn_scalar")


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

    ``model_type`` picks the rules: ``gemma3_text`` takes the Gemma 3 rules below, and every
    other value the Qwen3 rules (a type the registry does not know is refused there, not here).
    The multimodal ``gemma3`` and any config with a ``text_config`` key raise, naming the
    supported types.

    A missing required key raises ``ValueError`` naming it. The required keys of both are
    ``model_type``, ``vocab_size``, ``hidden_size``, ``num_hidden_layers``,
    ``num_attention_heads``, ``num_key_value_heads``, ``head_dim``, ``intermediate_size`` and
    ``max_position_embeddings``. The sizes must be positive integers, and the number of query
    heads must be a multiple of the number of KV heads. ``rms_norm_eps`` defaults to 1e-6.

    Qwen3 also requires a ``rope_theta`` (top level, in ``rope_parameters`` or in
    ``rope_scaling``; ``rope_scaling`` and ``rope_parameters`` must not both be non-empty).
    ``tie_word_embeddings`` defaults to False. The checkpoint must be what the engine's Qwen3
    layers compute, so these raise ``ValueError`` naming the field: any rope scaling
    (including nested per-layer rope parameters), ``attention_bias`` true, a ``hidden_act``
    other than ``silu``, ``use_sliding_window`` true, and any ``layer_types`` entry other than
    ``full_attention``. ``layer_types`` is filled with ``full_attention`` for every layer.

    Gemma 3 (``gemma3_text``) requires a global and a local rope theta (``_read_gemma_rope``),
    a positive integer ``sliding_window``, a positive finite ``query_pre_attn_scalar``,
    ``hidden_activation`` ``gelu_pytorch_tanh``, and the layers that slide: ``layer_types``
    when present, else ``sliding_window_pattern`` (``_read_gemma_layer_types``). It raises on
    ``attention_bias`` true, a non-null ``attn_logit_softcapping`` or
    ``final_logit_softcapping`` (the engine does not implement soft-capping),
    ``use_bidirectional_attention`` true, and any non-default rope type.
    ``tie_word_embeddings`` defaults to True (google/gemma-3-1b-it omits the key and ships no
    ``lm_head.weight``).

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
    if model_type == "gemma3" or "text_config" in raw:
        what = "has a text_config" if "text_config" in raw else "is gemma3"
        raise ValueError(
            f"config.json {what} (model_type {model_type!r}): that is the multimodal Gemma 3 "
            f"config, which is not supported (supported: {_SUPPORTED_TYPES}); use a text-only "
            "checkpoint such as google/gemma-3-1b-it"
        )
    is_gemma = model_type == "gemma3_text"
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
    tie = raw.get("tie_word_embeddings", is_gemma)
    if not isinstance(tie, bool):
        raise ValueError(f"tie_word_embeddings must be a bool, got {tie!r}")  # noqa: TRY004

    _check_attention_bias(raw)
    if is_gemma:
        variant: dict[str, Any] = _read_gemma_variant(raw, sizes["num_hidden_layers"])
    else:
        variant = _read_qwen3_variant(raw, sizes["num_hidden_layers"])

    return ModelConfig(
        model_type=model_type,
        rms_norm_eps=float(eps),
        tie_word_embeddings=tie,
        eos_token_ids=_read_eos_ids(path, raw),
        extra=raw,
        **variant,
        **sizes,
    )


def _read_qwen3_variant(raw: dict[str, Any], num_layers: int) -> dict[str, Any]:
    """The Qwen3 rules: the rope theta, and the fields that must be absent or plain."""
    _check_default_rope(raw)  # first: scaling without a theta should report the scaling
    rope_theta = _read_rope_theta(raw)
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
        if len(layer_types) != num_layers:
            raise ValueError(
                f"layer_types has {len(layer_types)} entries but num_hidden_layers is {num_layers}"
            )
    return {"rope_theta": rope_theta, "layer_types": ["full_attention"] * num_layers}


def _read_gemma_variant(raw: dict[str, Any], num_layers: int) -> dict[str, Any]:
    """The Gemma 3 rules: thetas, window, scalar and layer types, and what must be absent."""
    _check_gemma_variant(raw)
    scalar = _read_query_pre_attn_scalar(raw)
    rope_theta, rope_local_theta = _read_gemma_rope(raw)
    window = _positive_int(raw, "sliding_window")
    return {
        "rope_theta": rope_theta,
        "rope_local_theta": rope_local_theta,
        "sliding_window": window,
        "query_pre_attn_scalar": scalar,
        "layer_types": _read_gemma_layer_types(raw, num_layers),
    }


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
