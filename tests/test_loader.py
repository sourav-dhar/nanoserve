"""Tests for the Qwen3 and Gemma 3 config and weight loader, and the download script.

Everything is offline: the Hub function is monkeypatched, and the weights are tiny tensors.
"""

import json
import math
import pathlib
from collections.abc import Callable
from typing import Any

import httpx
import pytest
import torch
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    IncompleteSnapshotError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)
from safetensors.torch import save_file
from transformers import Gemma3TextConfig

from nanoserve.config import EngineConfig
from nanoserve.model import loader
from nanoserve.model.loader import (
    ModelConfig,
    download_model,
    hf_token_from_env,
    load_config,
    load_weights,
    resolve_model_path,
)
from scripts import download_model as download_script
from tests.tiny_model import (
    GEMMA_CONFIG_EOS_TOKEN_IDS,
    GEMMA_GENERATION_EOS_TOKEN_IDS,
    TINY_DIMS,
    TINY_GEMMA_DIMS,
    write_tiny_checkpoint,
    write_tiny_gemma_checkpoint,
)

# The published files of Qwen3-0.6B, verbatim.
# Source: https://huggingface.co/Qwen/Qwen3-0.6B (config.json and generation_config.json).
QWEN3_CONFIG_JSON = """{"architectures": ["Qwen3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu", "hidden_size": 1024, "initializer_range": 0.02, "intermediate_size": 3072, "max_position_embeddings": 40960, "max_window_layers": 28, "model_type": "qwen3", "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8, "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000, "sliding_window": null, "tie_word_embeddings": true, "torch_dtype": "bfloat16", "transformers_version": "4.51.0", "use_cache": true, "use_sliding_window": false, "vocab_size": 151936}"""
QWEN3_GENERATION_CONFIG_JSON = """{"bos_token_id": 151643, "do_sample": true, "eos_token_id": [151645, 151643], "pad_token_id": 151643, "temperature": 0.6, "top_k": 20, "top_p": 0.95, "transformers_version": "4.51.0"}"""

# The published files of google/gemma-3-1b-it (gated), as downloaded from the Hub, re-serialised
# on one line with the key order kept. Note: no layer_types, no tie_word_embeddings, flat thetas.
# Source: https://huggingface.co/google/gemma-3-1b-it (config.json and generation_config.json).
GEMMA3_CONFIG_JSON = """{"architectures": ["Gemma3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0, "attn_logit_softcapping": null, "bos_token_id": 2, "cache_implementation": "hybrid", "eos_token_id": [1, 106], "final_logit_softcapping": null, "head_dim": 256, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 1152, "initializer_range": 0.02, "intermediate_size": 6912, "max_position_embeddings": 32768, "model_type": "gemma3_text", "num_attention_heads": 4, "num_hidden_layers": 26, "num_key_value_heads": 1, "pad_token_id": 0, "query_pre_attn_scalar": 256, "rms_norm_eps": 1e-06, "rope_local_base_freq": 10000, "rope_scaling": null, "rope_theta": 1000000, "sliding_window": 512, "sliding_window_pattern": 6, "torch_dtype": "bfloat16", "transformers_version": "4.50.0.dev0", "use_cache": true, "vocab_size": 262144}"""
GEMMA3_GENERATION_CONFIG_JSON = """{"bos_token_id": 2, "cache_implementation": "hybrid", "do_sample": true, "eos_token_id": [1, 106], "pad_token_id": 0, "top_k": 64, "top_p": 0.95, "transformers_version": "4.50.0.dev0"}"""

SENTINEL_TOKEN = "hf_sentinel_not_a_real_token"
_DROP = object()  # marks a key to delete from the base config


@pytest.fixture(scope="module")
def tiny_raw_config(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The tiny checkpoint's ``config.json`` in the published (top-level theta) format."""
    path = write_tiny_checkpoint(tmp_path_factory.mktemp("tiny"), rope_style="theta")
    return json.loads((path / "config.json").read_text())


@pytest.fixture
def write_config(
    tmp_path: pathlib.Path, tiny_raw_config: dict[str, Any]
) -> Callable[..., pathlib.Path]:
    """Write the tiny config with some keys changed (``_DROP`` removes one) into ``tmp_path``."""

    def write(*, generation: dict[str, Any] | None = None, **changes: Any) -> pathlib.Path:
        raw = dict(tiny_raw_config)
        for key, value in changes.items():
            if value is _DROP:
                raw.pop(key, None)
            else:
                raw[key] = value
        (tmp_path / "config.json").write_text(json.dumps(raw))
        if generation is not None:
            (tmp_path / "generation_config.json").write_text(json.dumps(generation))
        return tmp_path

    return write


def test_qwen3_0_6b_config_json_pinned(tmp_path: pathlib.Path) -> None:
    (tmp_path / "config.json").write_text(QWEN3_CONFIG_JSON)
    (tmp_path / "generation_config.json").write_text(QWEN3_GENERATION_CONFIG_JSON)
    cfg = load_config(tmp_path)
    assert cfg.model_type == "qwen3"
    assert cfg.hidden_size == 1024
    assert cfg.num_hidden_layers == 28
    assert cfg.num_attention_heads == 16
    assert cfg.num_key_value_heads == 8
    assert cfg.num_query_groups == 2
    assert cfg.head_dim == 128
    assert cfg.intermediate_size == 3072
    assert cfg.vocab_size == 151936
    assert cfg.rope_theta == 1_000_000.0
    assert isinstance(cfg.rope_theta, float)
    assert cfg.rms_norm_eps == 1e-6
    assert cfg.max_position_embeddings == 40960
    assert cfg.tie_word_embeddings is True
    assert cfg.eos_token_ids == [151645, 151643]


def test_load_config_accepts_str_path_and_keeps_raw_config_in_extra(
    write_config: Callable[..., pathlib.Path],
) -> None:
    cfg = load_config(str(write_config()))
    assert isinstance(cfg, ModelConfig)
    assert cfg.extra["architectures"] == ["Qwen3ForCausalLM"]
    assert cfg.eos_token_ids == [11]  # no generation_config.json: config.json's id alone


@pytest.mark.parametrize("style", ["theta", "parameters"])
def test_rope_theta_from_both_formats(tmp_path: pathlib.Path, style: str) -> None:
    path = write_tiny_checkpoint(tmp_path, rope_style=style)  # type: ignore[arg-type]
    assert load_config(path).rope_theta == TINY_DIMS["rope_theta"] == 54321.0
    # Edit the theta where this style keeps it, so a loader that reads the other location,
    # or falls back to a default, returns the wrong number.
    raw = json.loads((path / "config.json").read_text())
    if style == "theta":
        raw["rope_theta"] = 12345.5
    else:
        raw["rope_parameters"]["rope_theta"] = 12345.5
    (path / "config.json").write_text(json.dumps(raw))
    assert load_config(path).rope_theta == 12345.5


def test_tiny_rms_norm_eps_is_carried_into_the_config(tmp_path: pathlib.Path) -> None:
    # The tiny eps differs from the 1e-6 default (the loader's, HF's and the real model's), so
    # a loader that stores a constant instead of the file's value fails here.
    assert TINY_DIMS["rms_norm_eps"] == 1e-5
    cfg = load_config(write_tiny_checkpoint(tmp_path))
    assert cfg.rms_norm_eps == TINY_DIMS["rms_norm_eps"]
    assert cfg.rms_norm_eps != 1e-6


def test_integer_rope_theta_loads_as_float(write_config: Callable[..., pathlib.Path]) -> None:
    theta = load_config(write_config(rope_theta=1000000)).rope_theta
    assert theta == 1_000_000.0
    assert isinstance(theta, float)


def test_rope_theta_missing_or_conflicting_raises(
    write_config: Callable[..., pathlib.Path],
) -> None:
    both_places = r"rope_theta.*rope_parameters"
    with pytest.raises(ValueError, match=both_places):
        load_config(write_config(rope_theta=_DROP))
    with pytest.raises(ValueError, match=both_places):
        load_config(write_config(rope_theta=_DROP, rope_parameters={"rope_type": "default"}))
    with pytest.raises(ValueError, match="rope_theta"):
        load_config(write_config(rope_theta=12345.5, rope_parameters={"rope_theta": 777.0}))
    cfg = load_config(write_config(rope_theta=12345.5, rope_parameters={"rope_theta": 12345.5}))
    assert cfg.rope_theta == 12345.5
    # Equal values of different types (int 100 vs float 100.0) agree.
    cfg = load_config(write_config(rope_theta=100, rope_parameters={"rope_theta": 100.0}))
    assert cfg.rope_theta == 100.0
    for bad in (True, False, 0, -1.0, math.nan, math.inf, "10000.0", None):
        with pytest.raises(ValueError, match="rope_theta"):
            load_config(write_config(rope_theta=bad))
    with pytest.raises(ValueError, match="rope_theta"):
        load_config(write_config(rope_theta=_DROP, rope_parameters={"rope_theta": True}))
    # An integer too big for a float is a ValueError, not an OverflowError.
    with pytest.raises(ValueError, match="rope_theta"):
        load_config(write_config(rope_theta=10**400))
    with pytest.raises(ValueError, match="rope_theta"):
        load_config(write_config(rope_theta=_DROP, rope_parameters={"rope_theta": -(10**400)}))


def test_rope_theta_in_rope_scaling_is_a_third_location(
    write_config: Callable[..., pathlib.Path],
) -> None:
    # HF 5.22.2 treats rope_scaling as the legacy alias of rope_parameters: a non-empty
    # rope_scaling replaces rope_parameters wholesale and its rope_theta wins.
    # (a) two different thetas: the top level and rope_scaling.
    changes = {"rope_scaling": {"rope_type": "default", "rope_theta": 500000.0}}
    with pytest.raises(ValueError, match=r"rope_theta.*rope_scaling"):
        load_config(write_config(rope_theta=1_000_000.0, **changes))
    # (b) rope_scaling and rope_parameters both non-empty: HF would silently drop one.
    with pytest.raises(ValueError, match=r"rope_scaling.*rope_parameters"):
        load_config(
            write_config(
                rope_theta=_DROP,
                rope_parameters={"rope_theta": 777.0},
                rope_scaling={"rope_type": "default"},
            )
        )
    # (c) the theta only in rope_scaling: HF accepts it, so we load it.
    cfg = load_config(write_config(rope_theta=_DROP, **changes))
    assert cfg.rope_theta == 500000.0
    # Agreeing values load; an empty rope_scaling does not clash with rope_parameters.
    cfg = load_config(write_config(rope_theta=500000, **changes))
    assert cfg.rope_theta == 500000.0
    cfg = load_config(
        write_config(rope_theta=_DROP, rope_parameters={"rope_theta": 777.0}, rope_scaling={})
    )
    assert cfg.rope_theta == 777.0


@pytest.mark.parametrize("field", ["rope_parameters", "rope_scaling"])
def test_nested_per_layer_rope_parameters_are_rejected(
    write_config: Callable[..., pathlib.Path], field: str
) -> None:
    nested = {"full_attention": {"rope_type": "yarn", "factor": 4.0, "rope_theta": 777.0}}
    with pytest.raises(ValueError, match=r"nested per-layer rope parameters.*not supported"):
        load_config(write_config(**{field: nested}))


@pytest.mark.parametrize(
    ("config_eos", "generation_eos", "expected"),
    [
        (151645, [151645, 151643], [151645, 151643]),
        (5, [7, 5], [7, 5]),  # generation_config.json first, then config.json, de-duplicated
        (5, _DROP, [5]),
        ([2, 3], _DROP, [2, 3]),  # a list, as Gemma has
        (None, _DROP, []),  # null counts as absent
        (_DROP, _DROP, []),
        (None, [8, 9], [8, 9]),
        (_DROP, [8, 9, 8], [8, 9]),
        (4, 6, [6, 4]),  # a bare int in generation_config.json
        (4, None, [4]),
    ],
)
def test_eos_ids_union_generation_config_first(
    write_config: Callable[..., pathlib.Path], config_eos: Any, generation_eos: Any, expected: Any
) -> None:
    generation = None if generation_eos is _DROP else {"eos_token_id": generation_eos}
    path = write_config(eos_token_id=config_eos, generation=generation)
    assert load_config(path).eos_token_ids == expected


def test_eos_ids_without_the_key_in_generation_config(
    write_config: Callable[..., pathlib.Path],
) -> None:
    path = write_config(eos_token_id=5, generation={"do_sample": False})
    assert load_config(path).eos_token_ids == [5]


@pytest.mark.parametrize("bad", [True, -1, "3", 3.0, [1, True], [2, -2], [[1]], {"a": 1}])
@pytest.mark.parametrize("where", ["config", "generation"])
def test_eos_ids_reject_bad_entries(
    write_config: Callable[..., pathlib.Path], where: str, bad: Any
) -> None:
    if where == "config":
        path = write_config(eos_token_id=bad)
    else:
        path = write_config(generation={"eos_token_id": bad})
    with pytest.raises(ValueError, match="eos_token_id"):
        load_config(path)


@pytest.mark.parametrize(
    "changes",
    [
        {"rope_parameters": {"rope_type": "yarn", "rope_theta": 54321.0, "factor": 4.0}},
        {"rope_scaling": {"type": "linear", "factor": 2.0}},
        {"rope_scaling": {"rope_type": "llama3", "factor": 8.0}},
        {"rope_parameters": {"rope_theta": 54321.0, "type": "dynamic"}},
    ],
    ids=["yarn-in-rope-parameters", "linear-in-rope-scaling", "llama3", "dynamic-type-key"],
)
def test_rejects_unsupported_rope_scaling(
    write_config: Callable[..., pathlib.Path], changes: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match=r"rope_type|'type'"):
        load_config(write_config(**changes))


def test_unsupported_rope_scaling_is_reported_before_a_missing_theta(
    write_config: Callable[..., pathlib.Path],
) -> None:
    changes = {"rope_theta": _DROP, "rope_parameters": {"rope_type": "yarn", "factor": 4.0}}
    with pytest.raises(ValueError, match=r"rope_type.*yarn"):
        load_config(write_config(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"rope_scaling": None},
        {"rope_scaling": _DROP},
        {"rope_scaling": {"rope_type": "default"}},
        {"rope_scaling": {"type": "default"}},
        {"rope_scaling": {}},
        {"rope_parameters": {"rope_type": "default", "rope_theta": 54321.0}},
        {"rope_parameters": {"rope_theta": 54321.0}},  # no type: the default
    ],
)
def test_accepts_default_rope(
    write_config: Callable[..., pathlib.Path], changes: dict[str, Any]
) -> None:
    assert load_config(write_config(**changes)).rope_theta == 54321.0


def test_rejects_attention_bias(write_config: Callable[..., pathlib.Path]) -> None:
    with pytest.raises(ValueError, match="attention_bias"):
        load_config(write_config(attention_bias=True))


@pytest.mark.parametrize("act", ["gelu", "gelu_pytorch_tanh", "relu"])
def test_rejects_non_silu_activation(write_config: Callable[..., pathlib.Path], act: str) -> None:
    with pytest.raises(ValueError, match="hidden_act"):
        load_config(write_config(hidden_act=act))


def test_rejects_sliding_window(write_config: Callable[..., pathlib.Path]) -> None:
    with pytest.raises(ValueError, match="use_sliding_window"):
        load_config(write_config(use_sliding_window=True))
    layers = ["full_attention"] * 4 + ["sliding_attention"]
    with pytest.raises(ValueError, match="layer_types"):
        load_config(write_config(layer_types=layers))
    with pytest.raises(ValueError, match="layer_types"):
        load_config(write_config(layer_types="full_attention"))
    ok = load_config(write_config(layer_types=["full_attention"] * 5))
    assert ok.num_hidden_layers == 5


@pytest.mark.parametrize("count", [0, 4, 6])
def test_rejects_layer_types_of_the_wrong_length(
    write_config: Callable[..., pathlib.Path], count: int
) -> None:
    with pytest.raises(ValueError, match=r"layer_types.*num_hidden_layers"):
        load_config(write_config(layer_types=["full_attention"] * count))


def test_rejects_missing_and_invalid_sizes(write_config: Callable[..., pathlib.Path]) -> None:
    with pytest.raises(ValueError, match="hidden_size"):
        load_config(write_config(hidden_size=_DROP))
    with pytest.raises(ValueError, match="num_hidden_layers"):
        load_config(write_config(num_hidden_layers=0))
    with pytest.raises(ValueError, match="num_attention_heads.*num_key_value_heads"):
        load_config(write_config(num_attention_heads=6, num_key_value_heads=4))
    with pytest.raises(ValueError, match="hidden_size"):
        load_config(write_config(hidden_size=True))
    with pytest.raises(ValueError, match="vocab_size"):
        load_config(write_config(vocab_size=97.0))
    with pytest.raises(ValueError, match="intermediate_size"):
        load_config(write_config(intermediate_size=-5))


@pytest.mark.parametrize(
    "key",
    [
        "head_dim",
        "num_key_value_heads",
        "max_position_embeddings",
        "rope_theta",
        "vocab_size",
        "model_type",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
    ],
)
def test_required_keys(write_config: Callable[..., pathlib.Path], key: str) -> None:
    with pytest.raises(ValueError, match=key):
        load_config(write_config(**{key: _DROP}))


def test_defaults_for_eps_and_tying(write_config: Callable[..., pathlib.Path]) -> None:
    cfg = load_config(write_config(rms_norm_eps=_DROP, tie_word_embeddings=_DROP))
    assert cfg.rms_norm_eps == 1e-6
    assert cfg.tie_word_embeddings is False
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        load_config(write_config(tie_word_embeddings="yes"))
    with pytest.raises(ValueError, match="rms_norm_eps"):
        load_config(write_config(rms_norm_eps=0))


def test_load_config_without_a_config_file_raises(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path)


@pytest.fixture(scope="module")
def gemma_raw_configs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    """The tiny Gemma checkpoint's ``config.json`` in both formats (see the writer's docstring)."""
    out = {}
    for style in ("parameters", "published"):
        path = write_tiny_gemma_checkpoint(tmp_path_factory.mktemp(style), config_style=style)  # type: ignore[arg-type]
        out[style] = json.loads((path / "config.json").read_text())
    return out


@pytest.fixture
def write_gemma_config(
    tmp_path: pathlib.Path, gemma_raw_configs: dict[str, dict[str, Any]]
) -> Callable[..., pathlib.Path]:
    """Write a tiny Gemma config with some keys changed (``_DROP`` removes one)."""

    def write(
        *, style: str = "parameters", generation: dict[str, Any] | None = None, **changes: Any
    ) -> pathlib.Path:
        raw = dict(gemma_raw_configs[style])
        for key, value in changes.items():
            if value is _DROP:
                raw.pop(key, None)
            else:
                raw[key] = value
        (tmp_path / "config.json").write_text(json.dumps(raw))
        if generation is not None:
            (tmp_path / "generation_config.json").write_text(json.dumps(generation))
        return tmp_path

    return write


def test_gemma3_1b_config_json_pinned(tmp_path: pathlib.Path) -> None:
    (tmp_path / "config.json").write_text(GEMMA3_CONFIG_JSON)
    (tmp_path / "generation_config.json").write_text(GEMMA3_GENERATION_CONFIG_JSON)
    cfg = load_config(tmp_path)
    assert cfg.model_type == "gemma3_text"
    assert cfg.hidden_size == 1152
    assert cfg.num_hidden_layers == 26
    assert cfg.intermediate_size == 6912
    assert cfg.num_attention_heads == 4
    assert cfg.num_key_value_heads == 1
    assert cfg.num_query_groups == 4
    assert cfg.head_dim == 256
    assert cfg.vocab_size == 262144
    assert cfg.max_position_embeddings == 32768
    assert cfg.rms_norm_eps == 1e-6
    assert cfg.rope_theta == 1_000_000.0
    assert isinstance(cfg.rope_theta, float)
    assert cfg.rope_local_theta == 10_000.0
    assert isinstance(cfg.rope_local_theta, float)
    assert cfg.sliding_window == 512
    assert cfg.query_pre_attn_scalar == 256
    assert cfg.tie_word_embeddings is True  # the published config has no such key
    assert "tie_word_embeddings" not in cfg.extra
    assert cfg.eos_token_ids == [1, 106]  # 106 is <end_of_turn>
    assert len(cfg.layer_types) == 26
    full = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    assert full == [5, 11, 17, 23]
    assert all(t == "sliding_attention" for i, t in enumerate(cfg.layer_types) if i not in full)


def test_layer_types_read_when_present(write_gemma_config: Callable[..., pathlib.Path]) -> None:
    path = write_gemma_config()
    raw = json.loads((path / "config.json").read_text())
    assert raw["_sliding_window_pattern"] == 6  # HF writes this private key next to layer_types
    assert "sliding_window_pattern" not in raw
    cfg = load_config(path)
    assert cfg.layer_types == TINY_GEMMA_DIMS["layer_types"]
    # Pattern 6 would derive five sliding layers, so the list was read and not derived.
    assert cfg.layer_types != ["sliding_attention"] * 5
    # The published key does not override the list, as in HF.
    cfg = load_config(write_gemma_config(sliding_window_pattern=3))
    assert cfg.layer_types == TINY_GEMMA_DIMS["layer_types"]
    # The private key is not a source: without layer_types and the published key, it is missing.
    with pytest.raises(ValueError, match=r"layer_types.*sliding_window_pattern"):
        load_config(write_gemma_config(layer_types=_DROP))


@pytest.mark.parametrize(
    ("pattern", "layers"),
    [(1, 5), (2, 5), (3, 5), (6, 5), (6, 13), (4, 9)],
)
def test_layer_types_derived_from_pattern(
    write_gemma_config: Callable[..., pathlib.Path], pattern: int, layers: int
) -> None:
    # HF's own derivation for the same pattern: full attention at every pattern-th layer.
    hf_types = Gemma3TextConfig(
        num_hidden_layers=layers, sliding_window_pattern=pattern
    ).layer_types
    expected = [
        "full_attention" if (i + 1) % pattern == 0 else "sliding_attention" for i in range(layers)
    ]
    assert hf_types == expected
    for style, changes in (
        ("published", {}),  # no layer_types key at all
        ("parameters", {"layer_types": None}),  # an explicit null
    ):
        path = write_gemma_config(
            style=style, num_hidden_layers=layers, sliding_window_pattern=pattern, **changes
        )
        assert load_config(path).layer_types == expected


def test_layer_types_missing_pattern_raises(
    write_gemma_config: Callable[..., pathlib.Path],
) -> None:
    # HF would silently assume pattern 6 here.
    with pytest.raises(ValueError, match=r"layer_types.*sliding_window_pattern"):
        load_config(write_gemma_config(style="published", sliding_window_pattern=_DROP))
    with pytest.raises(ValueError, match=r"layer_types.*sliding_window_pattern"):
        load_config(write_gemma_config(layer_types=None))


@pytest.mark.parametrize(
    "layer_types",
    [
        ["sliding_attention"] * 4,
        ["sliding_attention"] * 6,
        [],
        ["sliding_attention", "sliding_attention", "full_attention", "local", "full_attention"],
        ["full_attention", "sliding_attention", "full_attention", "full_attention", 1],
        "sliding_attention",
        {"0": "full_attention"},
    ],
    ids=["short", "long", "empty", "unknown-entry", "non-string-entry", "string", "object"],
)
def test_layer_types_bad_entries_raise(
    write_gemma_config: Callable[..., pathlib.Path], layer_types: Any
) -> None:
    with pytest.raises(ValueError, match="layer_types"):
        load_config(write_gemma_config(layer_types=layer_types))


@pytest.mark.parametrize("pattern", [6.0, "6", 0, -2, True, False, None, [6]])
def test_sliding_window_pattern_must_be_a_positive_int(
    write_gemma_config: Callable[..., pathlib.Path], pattern: Any
) -> None:
    with pytest.raises(ValueError, match="sliding_window_pattern"):
        load_config(write_gemma_config(style="published", sliding_window_pattern=pattern))


def test_gemma3_rope_locations(write_gemma_config: Callable[..., pathlib.Path]) -> None:
    def thetas(**changes: Any) -> tuple[float, float | None]:
        cfg = load_config(write_gemma_config(**changes))
        return cfg.rope_theta, cfg.rope_local_theta

    glob_, loc = TINY_GEMMA_DIMS["rope_theta"], TINY_GEMMA_DIMS["rope_local_theta"]
    assert (glob_, loc) == (54321.0, 1234.0)
    # transformers 5: both in rope_parameters.
    assert thetas() == (glob_, loc)
    # Published: flat top-level keys.
    assert thetas(style="published") == (glob_, loc)
    # The global one in rope_scaling (legacy alias), the local one at the top level.
    scaling = {"rope_type": "default", "rope_theta": glob_}
    assert thetas(style="published", rope_theta=_DROP, rope_scaling=scaling) == (glob_, loc)
    # The global one at the top level, the local one in rope_parameters.
    mixed = {
        "full_attention": {"rope_type": "default"},
        "sliding_attention": {"rope_type": "default", "rope_theta": loc},
    }
    changes = {"rope_parameters": mixed, "rope_local_base_freq": _DROP}
    assert thetas(style="published", **changes) == (glob_, loc)
    # The global one in rope_parameters, the local one at the top level.
    mixed = {
        "full_attention": {"rope_theta": glob_},  # no rope_type: the default
        "sliding_attention": {"rope_type": "default"},
    }
    changes = {"rope_parameters": mixed, "rope_theta": _DROP}
    assert thetas(style="published", **changes) == (glob_, loc)
    # Agreeing values in several places load, and an int agrees with an equal float.
    both = {
        "full_attention": {"rope_type": "default", "rope_theta": 54321},
        "sliding_attention": {"rope_type": "default", "rope_theta": 1234},
    }
    assert thetas(style="published", rope_parameters=both) == (glob_, loc)


@pytest.mark.parametrize(
    ("style", "changes", "match"),
    [
        # Disagreement between locations names both of them.
        (
            "published",
            {"rope_parameters": {"full_attention": {"rope_theta": 777.0}, "sliding_attention": {}}},
            r"rope_theta disagrees.*config\.json.*rope_parameters\['full_attention'\]",
        ),
        (
            "published",
            {"rope_parameters": {"full_attention": {}, "sliding_attention": {"rope_theta": 5.0}}},
            r"rope_local_base_freq disagrees.*config\.json.*rope_parameters\['sliding_attention'\]",
        ),
        (
            "published",
            {"rope_scaling": {"rope_type": "default", "rope_theta": 777.0}},
            r"rope_theta disagrees.*config\.json.*rope_scaling",
        ),
        # A missing theta is an error, as HF would silently default to 1e6 and 1e4.
        ("published", {"rope_theta": _DROP}, r"no global rope_theta"),
        (
            "published",
            {"rope_local_base_freq": _DROP},
            r"no local rope theta.*rope_local_base_freq",
        ),
        (
            "parameters",
            {
                "rope_parameters": {
                    "full_attention": {"rope_type": "default"},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 1234.0},
                }
            },
            r"no global rope_theta",
        ),
        (
            "parameters",
            {
                "rope_parameters": {
                    "full_attention": {"rope_type": "default", "rope_theta": 54321.0},
                    "sliding_attention": {"rope_type": "default"},
                }
            },
            r"no local rope theta",
        ),
        # rope_scaling and a non-empty rope_parameters: HF would drop or merge one silently.
        (
            "parameters",
            {"rope_scaling": {"rope_type": "default", "rope_theta": 54321.0}},
            r"rope_scaling and rope_parameters are both set",
        ),
        # A non-default rope type in either layer-type object, or in rope_scaling.
        (
            "parameters",
            {
                "rope_parameters": {
                    "full_attention": {"rope_type": "yarn", "rope_theta": 54321.0, "factor": 8.0},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 1234.0},
                }
            },
            r"full_attention.*rope_type.*yarn",
        ),
        (
            "parameters",
            {
                "rope_parameters": {
                    "full_attention": {"rope_type": "default", "rope_theta": 54321.0},
                    "sliding_attention": {"rope_type": "linear", "rope_theta": 1234.0},
                }
            },
            r"sliding_attention.*rope_type.*linear",
        ),
        (
            "parameters",
            {
                "rope_parameters": {
                    "full_attention": {"type": "dynamic", "rope_theta": 54321.0},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 1234.0},
                }
            },
            r"full_attention.*'type'.*dynamic",
        ),
        (
            "published",
            {"rope_scaling": {"rope_type": "linear", "factor": 8.0}},
            r"rope_scaling.*rope_type.*linear",
        ),
        # Per-layer rope objects nested in rope_scaling (the legacy alias, which transformers
        # merges into full_attention only) are refused whatever their rope types say.
        (
            "published",
            {
                "rope_scaling": {
                    "full_attention": {"rope_type": "linear", "factor": 8.0},
                    "sliding_attention": {"rope_type": "linear", "factor": 8.0},
                }
            },
            r"rope_scaling\['full_attention'\] is an object.*nested per-layer",
        ),
        (
            "published",
            {
                "rope_scaling": {
                    "full_attention": {"rope_type": "default", "rope_theta": 54321.0},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 1234.0},
                }
            },
            r"rope_scaling\['full_attention'\] is an object.*nested per-layer",
        ),
        # rope_parameters must hold both layer-type objects.
        (
            "parameters",
            {"rope_parameters": {"full_attention": {"rope_type": "default", "rope_theta": 5.0}}},
            r"rope_parameters.*sliding_attention",
        ),
        (
            "parameters",
            {"rope_parameters": {"rope_type": "default", "rope_theta": 54321.0}},
            r"rope_parameters.*full_attention",
        ),
        # A bad theta value.
        ("published", {"rope_theta": True}, r"rope_theta"),
        ("published", {"rope_local_base_freq": -1.0}, r"rope_local_base_freq"),
        ("published", {"rope_local_base_freq": "10000"}, r"rope_local_base_freq"),
        # The label names the key that is really there: rope_theta inside rope_parameters, and
        # rope_local_base_freq only at the top level.
        (
            "parameters",
            {
                "rope_parameters": {
                    "full_attention": {"rope_type": "default", "rope_theta": 54321.0},
                    "sliding_attention": {"rope_type": "default", "rope_theta": -1.0},
                }
            },
            r"^rope_theta in rope_parameters\['sliding_attention'\] must be a positive finite.*-1\.0$",
        ),
        (
            "parameters",
            {
                "rope_parameters": {
                    "full_attention": {"rope_type": "default", "rope_theta": "54321"},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 1234.0},
                }
            },
            r"^rope_theta in rope_parameters\['full_attention'\] must be a positive finite.*'54321'$",
        ),
        (
            "published",
            {"rope_local_base_freq": -1.0},
            r"^rope_local_base_freq in config\.json must be a positive finite number, got -1\.0$",
        ),
    ],
)
def test_gemma3_rope_locations_reject(
    write_gemma_config: Callable[..., pathlib.Path],
    style: str,
    changes: dict[str, Any],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        load_config(write_gemma_config(style=style, **changes))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"attention_bias": True}, "attention_bias"),
        ({"attn_logit_softcapping": 50.0}, r"attn_logit_softcapping.*does not implement"),
        ({"final_logit_softcapping": 30.0}, r"final_logit_softcapping.*does not implement"),
        ({"use_bidirectional_attention": True}, "use_bidirectional_attention"),
        ({"hidden_activation": "gelu"}, "hidden_activation"),
        ({"hidden_activation": "silu"}, "hidden_activation"),
        ({"hidden_activation": _DROP}, "hidden_activation"),
        ({"sliding_window": _DROP}, "sliding_window"),
        ({"sliding_window": 0}, "sliding_window"),
        ({"sliding_window": None}, "sliding_window"),
        ({"sliding_window": 7.0}, "sliding_window"),
        ({"sliding_window": True}, "sliding_window"),
        ({"query_pre_attn_scalar": _DROP}, "query_pre_attn_scalar"),
        ({"query_pre_attn_scalar": 0}, "query_pre_attn_scalar"),
        ({"query_pre_attn_scalar": True}, "query_pre_attn_scalar"),
        ({"query_pre_attn_scalar": float("inf")}, "query_pre_attn_scalar"),
        ({"query_pre_attn_scalar": float("nan")}, "query_pre_attn_scalar"),  # NaN round-trips
        ({"query_pre_attn_scalar": "24"}, "query_pre_attn_scalar"),
        ({"model_type": "gemma3"}, r"multimodal.*supported: gemma3_text, qwen3"),
        ({"text_config": {"hidden_size": 48}}, r"text_config.*multimodal"),
    ],
)
def test_gemma3_rejects_unsupported_variants(
    write_gemma_config: Callable[..., pathlib.Path], changes: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        load_config(write_gemma_config(**changes))
    # The same holds for the published format.
    with pytest.raises(ValueError, match=match):
        load_config(write_gemma_config(style="published", **changes))


def test_gemma3_accepts_null_softcaps_and_false_flags(
    write_gemma_config: Callable[..., pathlib.Path],
) -> None:
    cfg = load_config(
        write_gemma_config(
            attention_bias=False,
            attn_logit_softcapping=None,
            final_logit_softcapping=None,
            use_bidirectional_attention=False,
            query_pre_attn_scalar=24.5,
        )
    )
    assert cfg.query_pre_attn_scalar == 24.5
    assert cfg.sliding_window == 7
    # The keys may be absent, as in a config that predates them.
    cfg = load_config(
        write_gemma_config(
            style="published",
            attention_bias=_DROP,
            attn_logit_softcapping=_DROP,
            final_logit_softcapping=_DROP,
            use_bidirectional_attention=_DROP,
        )
    )
    assert cfg.sliding_window == 7


def test_gemma3_tiny_config_values(write_gemma_config: Callable[..., pathlib.Path]) -> None:
    for style in ("parameters", "published"):
        cfg = load_config(write_gemma_config(style=style))
        assert cfg.model_type == "gemma3_text"
        assert cfg.sliding_window == 7
        assert cfg.query_pre_attn_scalar == 24.0
        assert cfg.rope_theta == 54321.0
        assert cfg.rope_local_theta == 1234.0
        assert cfg.rms_norm_eps == 1e-5
        assert cfg.head_dim == 16
        assert cfg.num_query_groups == 3
        assert cfg.extra["model_type"] == "gemma3_text"
    # generation_config.json first, then config.json, as for Qwen3.
    path = write_gemma_config(generation={"eos_token_id": GEMMA_GENERATION_EOS_TOKEN_IDS})
    assert load_config(path).eos_token_ids == [1, 9, 12]
    assert GEMMA_CONFIG_EOS_TOKEN_IDS == [1, 9]  # both lists were read, merged without repeats


def test_gemma3_tie_default_is_true_and_qwen3_stays_false(
    write_gemma_config: Callable[..., pathlib.Path], write_config: Callable[..., pathlib.Path]
) -> None:
    assert load_config(write_gemma_config(tie_word_embeddings=_DROP)).tie_word_embeddings is True
    assert load_config(write_gemma_config(style="published")).tie_word_embeddings is True
    assert load_config(write_gemma_config(tie_word_embeddings=False)).tie_word_embeddings is False
    assert load_config(write_gemma_config(tie_word_embeddings=True)).tie_word_embeddings is True
    for bad in ("yes", 1, None):
        with pytest.raises(ValueError, match="tie_word_embeddings"):
            load_config(write_gemma_config(tie_word_embeddings=bad))
    # Qwen3 keeps the S04 default.
    assert load_config(write_config(tie_word_embeddings=_DROP)).tie_word_embeddings is False
    assert load_config(write_config(tie_word_embeddings=True)).tie_word_embeddings is True
    assert load_config(write_config(tie_word_embeddings=False)).tie_word_embeddings is False


def test_qwen3_config_has_full_attention_layers_and_no_gemma_fields(
    write_config: Callable[..., pathlib.Path],
) -> None:
    cfg = load_config(write_config())
    assert cfg.layer_types == ["full_attention"] * 5
    assert cfg.sliding_window is None
    assert cfg.rope_local_theta is None
    assert cfg.query_pre_attn_scalar is None
    # A sliding_window value is ignored for Qwen3 while use_sliding_window is false (as in HF).
    assert load_config(write_config(sliding_window=7)).sliding_window is None
    # The ModelConfig defaults keep hand-built S04 configs working.
    hand_built = ModelConfig(
        model_type="qwen3",
        vocab_size=1,
        hidden_size=1,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=1,
        intermediate_size=1,
        rms_norm_eps=1e-6,
        rope_theta=1.0,
        max_position_embeddings=1,
        tie_word_embeddings=False,
    )
    assert hand_built.layer_types == []
    assert hand_built.sliding_window is None
    assert hand_built.rope_local_theta is None
    assert hand_built.query_pre_attn_scalar is None


def test_qwen3_still_rejects_gemma_features(write_config: Callable[..., pathlib.Path]) -> None:
    # The Gemma relaxation must not leak into the Qwen3 rules.
    sliding = ["full_attention", "sliding_attention", "full_attention", "full_attention"]
    sliding.append("full_attention")  # five entries, one of them sliding
    with pytest.raises(ValueError, match="layer_types"):
        load_config(write_config(layer_types=sliding))
    gemma_rope = {
        "full_attention": {"rope_type": "default", "rope_theta": 54321.0},
        "sliding_attention": {"rope_type": "default", "rope_theta": 1234.0},
    }
    with pytest.raises(ValueError, match=r"nested per-layer rope parameters.*not supported"):
        load_config(write_config(rope_parameters=gemma_rope))
    with pytest.raises(ValueError, match=r"nested per-layer rope parameters.*not supported"):
        load_config(write_config(rope_scaling=gemma_rope))
    with pytest.raises(ValueError, match="use_sliding_window"):
        load_config(write_config(use_sliding_window=True))
    with pytest.raises(ValueError, match="hidden_act"):
        load_config(write_config(hidden_act="gelu_pytorch_tanh"))
    # The Gemma-only top-level theta of the local layers is not read for Qwen3.
    assert load_config(write_config(rope_local_base_freq=1234.0)).rope_local_theta is None


def test_multimodal_gemma3_error_lists_the_supported_types(
    write_config: Callable[..., pathlib.Path],
) -> None:
    with pytest.raises(ValueError, match=r"supported: gemma3_text, qwen3"):
        load_config(write_config(model_type="gemma3"))
    # Any other model_type is not special-cased here: it takes the Qwen3 rules and reaches the
    # registry's own "unsupported model_type" error.
    assert load_config(write_config(model_type="mystery")).model_type == "mystery"


def test_load_weights_casts_and_merges_shards(tmp_path: pathlib.Path) -> None:
    generator = torch.Generator().manual_seed(0)
    originals = {
        "model.embed_tokens.weight": torch.randn(5, 3, generator=generator).bfloat16(),
        "model.layers.0.mlp.up_proj.weight": torch.randn(4, 3, generator=generator).bfloat16(),
        "model.norm.weight": torch.randn(3, generator=generator).bfloat16(),
    }
    names = list(originals)
    save_file(
        {n: originals[n] for n in names[:2]}, str(tmp_path / "model-00001-of-00002.safetensors")
    )
    save_file(
        {n: originals[n] for n in names[2:]}, str(tmp_path / "model-00002-of-00002.safetensors")
    )
    weights = load_weights(tmp_path, "cpu", torch.float32)
    assert weights.keys() == originals.keys()
    for name, tensor in weights.items():
        assert tensor.dtype is torch.float32
        assert torch.equal(tensor, originals[name].float()), name
    # dtype is honoured both ways: keep bf16 when asked.
    kept = load_weights(str(tmp_path), "cpu", torch.bfloat16)
    assert all(torch.equal(kept[n], originals[n]) for n in names)


def test_load_weights_in_a_directory_named_with_glob_characters(tmp_path: pathlib.Path) -> None:
    directory = tmp_path / "m[1]*"
    directory.mkdir()
    save_file({"a": torch.ones(2)}, str(directory / "m.safetensors"))
    assert load_weights(directory, "cpu", torch.float32).keys() == {"a"}


def test_load_weights_duplicate_key_across_shards_raises(tmp_path: pathlib.Path) -> None:
    save_file({"a": torch.zeros(2)}, str(tmp_path / "a.safetensors"))
    save_file({"a": torch.ones(2), "b": torch.ones(2)}, str(tmp_path / "b.safetensors"))
    with pytest.raises(ValueError, match="'a'"):
        load_weights(tmp_path, "cpu", torch.float32)


def test_load_weights_without_shards_raises(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError, match="safetensors"):
        load_weights(tmp_path, "cpu", torch.float32)


def test_load_weights_reads_one_tensor_at_a_time(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Weights are streamed with ``safe_open``, not ``load_file`` (which holds a whole shard)."""
    save_file({"a": torch.zeros(2), "b": torch.ones(2)}, str(tmp_path / "m.safetensors"))
    opened: list[str] = []
    real_safe_open = loader.safe_open

    def spy(path: str, framework: str, device: str = "cpu"):  # type: ignore[no-untyped-def]
        opened.append(f"{framework}:{device}")
        return real_safe_open(path, framework=framework, device=device)

    monkeypatch.setattr(loader, "safe_open", spy)
    assert load_weights(tmp_path, "cpu", torch.float32).keys() == {"a", "b"}
    assert opened == ["pt:cpu"]


@pytest.mark.mps
def test_load_weights_moves_to_mps(tmp_path: pathlib.Path) -> None:
    save_file(
        {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)}, str(tmp_path / "m.safetensors")
    )
    weights = load_weights(tmp_path, "mps", torch.float32)
    assert weights["w"].device.type == "mps"
    assert torch.equal(weights["w"].cpu(), torch.arange(6, dtype=torch.float32).reshape(2, 3))


class _Download:
    """A stand-in for ``snapshot_download`` that records its calls."""

    def __init__(self, result: str = "/downloaded") -> None:
        self.calls: list[dict[str, Any]] = []
        self.result = result

    def __call__(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return self.result


def _forbid_download(**kwargs: Any) -> str:
    raise AssertionError(f"unexpected download: {kwargs}")


def test_download_model_calls_the_hub_with_the_pinned_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    fake = _Download(result=str(tmp_path / "Qwen__Qwen3-0.6B"))
    monkeypatch.setattr(loader, "snapshot_download", fake)
    path = download_model("Qwen/Qwen3-0.6B", str(tmp_path), token="tok")
    assert path == str(tmp_path / "Qwen__Qwen3-0.6B")
    assert fake.calls == [
        {
            "repo_id": "Qwen/Qwen3-0.6B",
            "local_dir": str(tmp_path / "Qwen__Qwen3-0.6B"),
            "token": "tok",
            "allow_patterns": ["*.safetensors", "*.json", "*.model", "*.txt", "tokenizer*"],
        }
    ]


def test_resolve_model_path(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    models = tmp_path / "models"
    # A directory passed as the model is returned as it is, even if the cache is empty.
    local = tmp_path / "my-checkpoint"
    local.mkdir()
    monkeypatch.setattr(loader, "snapshot_download", _forbid_download)
    assert resolve_model_path(str(local), str(models)) == str(local)

    # A cached directory holding a safetensors file is returned without a download.
    cached = models / "Qwen__Qwen3-0.6B"
    cached.mkdir(parents=True)
    (cached / "model.safetensors").write_bytes(b"")
    assert resolve_model_path("Qwen/Qwen3-0.6B", str(models)) == str(cached)

    # A cache directory without weights is a miss.
    empty = models / "Other__Model"
    empty.mkdir()
    (empty / "config.json").write_text("{}")
    fake = _Download(result="/from-hub")
    monkeypatch.setattr(loader, "snapshot_download", fake)
    assert resolve_model_path("Other/Model", str(models), token="tok") == "/from-hub"
    assert fake.calls == [
        {
            "repo_id": "Other/Model",
            "local_dir": str(empty),
            "token": "tok",
            "allow_patterns": ["*.safetensors", "*.json", "*.model", "*.txt", "tokenizer*"],
        }
    ]

    # No directory at all is a miss as well, called exactly once.
    fake.calls.clear()
    resolve_model_path("New/Model", str(models))
    assert [c["repo_id"] for c in fake.calls] == ["New/Model"]
    assert fake.calls[0]["token"] is None


def test_resolve_model_path_in_a_cache_directory_named_with_glob_characters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    models = tmp_path / "m[1]"
    cached = models / "Qwen__Qwen3-0.6B"
    cached.mkdir(parents=True)
    (cached / "model.safetensors").write_bytes(b"")
    monkeypatch.setattr(loader, "snapshot_download", _forbid_download)
    assert resolve_model_path("Qwen/Qwen3-0.6B", str(models)) == str(cached)


def test_hf_token_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    monkeypatch.setenv("HF_TOKEN", SENTINEL_TOKEN)
    assert hf_token_from_env() == SENTINEL_TOKEN
    monkeypatch.setenv("HF_TOKEN", "")
    assert hf_token_from_env() is None
    monkeypatch.delenv("HF_TOKEN")
    assert hf_token_from_env() is None

    monkeypatch.setenv("HF_TOKEN", SENTINEL_TOKEN)
    fake = _Download()
    monkeypatch.setattr(loader, "snapshot_download", fake)
    resolve_model_path("x/y", str(tmp_path), token=hf_token_from_env())
    assert fake.calls[0]["token"] == SENTINEL_TOKEN


def _dir_with_weights(path: pathlib.Path) -> pathlib.Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "model.safetensors").write_bytes(b"")
    return path


def test_download_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    fake = _Download(result=str(_dir_with_weights(tmp_path / "x__y")))
    monkeypatch.setattr(loader, "snapshot_download", fake)
    monkeypatch.setenv("HF_TOKEN", SENTINEL_TOKEN)
    assert download_script.main(["--model", "x/y", "--model-dir", str(tmp_path)]) == 0
    out, err = capfd.readouterr()
    assert out == f"Downloaded x/y to {tmp_path / 'x__y'}\n"
    assert SENTINEL_TOKEN not in out + err
    assert fake.calls[0]["token"] == SENTINEL_TOKEN  # it was used, just never printed
    assert fake.calls[0]["repo_id"] == "x/y"
    assert fake.calls[0]["local_dir"] == str(tmp_path / "x__y")


def test_download_script_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    fake = _Download(result=str(_dir_with_weights(tmp_path / "downloaded")))
    monkeypatch.setattr(loader, "snapshot_download", fake)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    monkeypatch.setenv("MODEL_ID", "env/model")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    assert download_script.main([]) == 0
    assert fake.calls[-1]["repo_id"] == "env/model"
    assert fake.calls[-1]["local_dir"] == str(tmp_path / "env__model")
    assert fake.calls[-1]["token"] is None

    # Empty variables mean "unset": the EngineConfig defaults apply.
    monkeypatch.setenv("MODEL_ID", "")
    monkeypatch.setenv("MODEL_DIR", "")
    assert download_script.main([]) == 0
    defaults = EngineConfig.__dataclass_fields__
    model, model_dir = defaults["model"].default, defaults["model_dir"].default
    assert fake.calls[-1]["repo_id"] == model == "Qwen/Qwen3-0.6B"
    assert fake.calls[-1]["local_dir"] == f"{model_dir}/{model.replace('/', '__')}"

    # The command line wins over the environment.
    monkeypatch.setenv("MODEL_ID", "env/model")
    assert download_script.main(["--model", "cli/model", "--model-dir", str(tmp_path)]) == 0
    assert fake.calls[-1]["repo_id"] == "cli/model"


# Probe (S05 Task 7), run with HF_HUB_DISABLE_IMPLICIT_TOKEN=1 and HF_TOKEN unset against an
# empty directory: ``download_model("google/gemma-3-1b-it", <fresh tmp dir>, None)`` raised
# ``huggingface_hub.errors.GatedRepoError`` (HTTP 401) and wrote no weights. The same hub
# version can also swallow a refusal and return a non-empty ``local_dir``
# (``_snapshot_download.py``), which is the second case below.
_GATED_URL = "https://huggingface.co/google/gemma-3-1b-it/resolve/main/model.safetensors"


def _http_error(cls: type[HfHubHTTPError], status: int) -> HfHubHTTPError:
    response = httpx.Response(status, request=httpx.Request("GET", _GATED_URL))
    return cls("refused", response=response)


def _refuse(error: BaseException) -> Callable[..., str]:
    def refuse(**kwargs: Any) -> str:
        raise error

    return refuse


def test_download_script_gated_model_without_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(loader, "snapshot_download", _refuse(_http_error(GatedRepoError, 401)))
    argv = ["--model", "google/gemma-3-1b-it", "--model-dir", str(tmp_path)]
    assert download_script.main(argv) == 1
    out, err = capfd.readouterr()
    assert out == ""
    assert "google/gemma-3-1b-it" in err
    assert "HF_TOKEN" in err
    assert "license" in err
    assert "not set" in err
    assert "--env-file .env" in err
    assert "refused or could not serve the request" in err
    assert "offline" in err


@pytest.mark.parametrize(
    "error",
    [
        _http_error(RepositoryNotFoundError, 404),
        _http_error(HfHubHTTPError, 401),
        _http_error(HfHubHTTPError, 403),
        IncompleteSnapshotError("incomplete", "/snapshot"),
        # A first download while offline: an empty local_dir and no connection raise the parent
        # class (_snapshot_download.py), not IncompleteSnapshotError.
        LocalEntryNotFoundError("Cannot find the requested files and outgoing traffic is off"),
    ],
    ids=["not-found", "http-401", "http-403", "incomplete-snapshot", "offline-first-download"],
)
def test_download_script_every_refusal_exits_1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    capfd: pytest.CaptureFixture[str],
    error: BaseException,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(loader, "snapshot_download", _refuse(error))
    assert download_script.main(["--model", "a/b", "--model-dir", str(tmp_path)]) == 1
    out, err = capfd.readouterr()
    assert out == ""
    assert "a/b" in err and "HF_TOKEN" in err


def test_download_script_refused_download_that_returns_a_directory_without_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # What ``snapshot_download`` does when the Hub refuses and ``local_dir`` is not empty.
    config_only = tmp_path / "google__gemma-3-1b-it"
    config_only.mkdir()
    (config_only / "config.json").write_text("{}")
    (config_only / "tokenizer_config.json").write_text("{}")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(loader, "snapshot_download", _Download(result=str(config_only)))
    argv = ["--model", "google/gemma-3-1b-it", "--model-dir", str(tmp_path)]
    assert download_script.main(argv) == 1
    out, err = capfd.readouterr()
    assert "Downloaded" not in out
    assert "google/gemma-3-1b-it" in err
    assert "HF_TOKEN" in err
    # The Hub being down gives the same result, so the message must not claim a refusal only.
    assert "refused or could not serve the request" in err
    assert "offline" in err


def test_download_script_gated_model_with_token_never_prints_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HF_TOKEN", SENTINEL_TOKEN)
    monkeypatch.setattr(loader, "snapshot_download", _refuse(_http_error(GatedRepoError, 403)))
    argv = ["--model", "google/gemma-3-1b-it", "--model-dir", str(tmp_path)]
    assert download_script.main(argv) == 1
    out, err = capfd.readouterr()
    assert SENTINEL_TOKEN not in out + err
    assert not any(word in err.lower() for word in ("length", "chars", "characters"))
    assert "HF_TOKEN" in err
    assert "is set" in err and "not set" not in err
    assert "license" in err


def test_download_script_other_errors_propagate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    for error in (
        OSError("disk full"),
        FileNotFoundError("gone"),
        _http_error(HfHubHTTPError, 500),
    ):
        monkeypatch.setattr(loader, "snapshot_download", _refuse(error))
        with pytest.raises(OSError) as raised:
            download_script.main(["--model", "a/b", "--model-dir", str(tmp_path)])
        assert raised.value is error
