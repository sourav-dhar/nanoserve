"""Tests for the Qwen3 config and weight loader, and the download script.

Everything is offline: the Hub function is monkeypatched, and the weights are tiny tensors.
"""

import json
import math
import pathlib
from collections.abc import Callable
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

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
from tests.tiny_model import TINY_DIMS, write_tiny_checkpoint

# The published files of Qwen3-0.6B, verbatim.
# Source: https://huggingface.co/Qwen/Qwen3-0.6B (config.json and generation_config.json).
QWEN3_CONFIG_JSON = """{"architectures": ["Qwen3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 151643, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu", "hidden_size": 1024, "initializer_range": 0.02, "intermediate_size": 3072, "max_position_embeddings": 40960, "max_window_layers": 28, "model_type": "qwen3", "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8, "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000, "sliding_window": null, "tie_word_embeddings": true, "torch_dtype": "bfloat16", "transformers_version": "4.51.0", "use_cache": true, "use_sliding_window": false, "vocab_size": 151936}"""
QWEN3_GENERATION_CONFIG_JSON = """{"bos_token_id": 151643, "do_sample": true, "eos_token_id": [151645, 151643], "pad_token_id": 151643, "temperature": 0.6, "top_k": 20, "top_p": 0.95, "transformers_version": "4.51.0"}"""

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


def test_download_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, capfd: pytest.CaptureFixture[str]
) -> None:
    fake = _Download(result=str(tmp_path / "x__y"))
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
    fake = _Download(result="/p")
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
