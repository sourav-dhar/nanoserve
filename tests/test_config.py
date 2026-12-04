import math

import pytest
import torch

from nanoserve import config
from nanoserve.config import EngineConfig, SamplingParams, default_dtype, resolve_device


def _devices(monkeypatch, *, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_device_autoselect(monkeypatch, cuda, mps, expected):
    _devices(monkeypatch, cuda=cuda, mps=mps)
    assert resolve_device(None) == expected
    assert resolve_device("auto") == expected


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_explicit_unavailable_device_raises(monkeypatch, device):
    _devices(monkeypatch, cuda=False, mps=False)
    with pytest.raises(ValueError, match=f"'{device}' was requested but is not available"):
        resolve_device(device)


def test_explicit_cpu_is_kept_when_accelerators_exist(monkeypatch):
    _devices(monkeypatch, cuda=True, mps=True)
    assert resolve_device("cpu") == "cpu"


@pytest.mark.parametrize("bad", ["gpu", "CUDA", "cuda:0", ""])
def test_unknown_device_raises(bad):
    with pytest.raises(ValueError, match="expected one of auto, cuda, mps, cpu"):
        resolve_device(bad)


def test_default_dtype_cuda_without_native_bf16_is_fp32(monkeypatch):
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: False)  # T4, sm75
    assert default_dtype("cuda") is torch.float32
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: True)  # A100, sm80
    assert default_dtype("cuda") is torch.bfloat16


def test_default_dtype_mps_follows_bf16_support(monkeypatch):
    monkeypatch.setattr(config, "_mps_supports_bf16", lambda: True)
    assert default_dtype("mps") is torch.bfloat16
    monkeypatch.setattr(config, "_mps_supports_bf16", lambda: False)
    assert default_dtype("mps") is torch.float32


def test_default_dtype_cpu_and_unknown():
    assert default_dtype("cpu") is torch.float32
    with pytest.raises(ValueError, match="auto"):
        default_dtype("auto")


@pytest.mark.mps
def test_mps_smoke_with_explicit_device():
    device = resolve_device("mps")
    dtype = default_dtype(device)
    assert device == "mps"
    assert dtype is torch.bfloat16  # BF16 matmul on MPS was verified on the M6 while planning
    x = torch.randn(8, 8, device=device, dtype=dtype)
    assert torch.isfinite(x @ x).all().item()


ENV_VARS = (
    "MODEL_ID",
    "MODEL_DIR",
    "NANOSERVE_DEVICE",
    "NANOSERVE_BLOCK_SIZE",
    "NANOSERVE_MAX_NUM_SEQS",
    "NANOSERVE_MAX_NUM_BATCHED_TOKENS",
    "NANOSERVE_GPU_MEMORY_UTILIZATION",
    "NANOSERVE_ATTENTION_BACKEND",
)


@pytest.fixture
def cpu_only(monkeypatch):
    _devices(monkeypatch, cuda=False, mps=False)
    for name in ENV_VARS:  # a developer's shell must not leak into these tests
        monkeypatch.delenv(name, raising=False)


def test_engine_config_resolves_auto_on_a_mac(monkeypatch):
    _devices(monkeypatch, cuda=False, mps=True)
    monkeypatch.setattr(config, "_mps_supports_bf16", lambda: True)
    cfg = EngineConfig()
    assert (cfg.device, cfg.dtype) == ("mps", torch.bfloat16)


def test_engine_config_t4_defaults_to_fp32(monkeypatch):
    _devices(monkeypatch, cuda=True, mps=False)
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: False)
    cfg = EngineConfig()
    assert (cfg.device, cfg.dtype) == ("cuda", torch.float32)


def test_engine_config_keeps_explicit_dtype(cpu_only):
    assert EngineConfig(dtype=torch.bfloat16).dtype is torch.bfloat16
    assert EngineConfig(dtype=torch.float16).device == "cpu"


def test_engine_config_unavailable_device_raises(cpu_only):
    with pytest.raises(ValueError, match="'cuda'"):
        EngineConfig(device="cuda")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"block_size": 0}, "block_size"),
        ({"max_num_seqs": 0}, "max_num_seqs"),
        ({"block_size": 32, "max_num_batched_tokens": 16}, "max_num_batched_tokens"),
        ({"max_model_len": 0}, "max_model_len"),
        ({"gpu_memory_utilization": 0.0}, "gpu_memory_utilization"),
        ({"gpu_memory_utilization": 1.5}, "gpu_memory_utilization"),
        ({"num_kv_blocks": 0}, "num_kv_blocks"),
        ({"preemption_mode": "swap"}, "swap"),
        ({"attention_backend": "flash"}, "attention_backend"),
        ({"attention_backend": "triton"}, "triton"),  # resolved device is cpu
        ({"dtype": torch.float64}, "dtype"),
    ],
)
def test_engine_config_rejects_invalid(cpu_only, kwargs, match):
    with pytest.raises(ValueError, match=match):
        EngineConfig(**kwargs)


def test_from_env_reads_variables(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_BLOCK_SIZE", "32")
    monkeypatch.setenv("NANOSERVE_DEVICE", "cpu")
    monkeypatch.setenv("NANOSERVE_GPU_MEMORY_UTILIZATION", "0.5")
    cfg = EngineConfig.from_env(max_num_seqs=4)
    assert (cfg.block_size, cfg.device, cfg.gpu_memory_utilization, cfg.max_num_seqs) == (
        32,
        "cpu",
        0.5,
        4,
    )


def test_from_env_overrides_are_validated(cpu_only):
    with pytest.raises(ValueError, match="block_size"):
        EngineConfig.from_env(block_size=0)
    with pytest.raises(ValueError, match="'cuda'"):
        EngineConfig.from_env(device="cuda")
    with pytest.raises(TypeError):
        EngineConfig.from_env(no_such_field=1)


def test_from_env_bad_number_names_the_variable(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_MAX_NUM_SEQS", "many")
    with pytest.raises(ValueError, match="NANOSERVE_MAX_NUM_SEQS"):
        EngineConfig.from_env()


def test_sampling_params_greedy():
    assert SamplingParams().is_greedy is False
    assert SamplingParams(temperature=0.0).is_greedy is True


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_tokens": 0}, "max_tokens"),
        ({"temperature": -0.1}, "temperature"),
        ({"temperature": math.nan}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_p": 1.01}, "top_p"),
        ({"top_k": 0}, "top_k"),
        ({"top_k": -2}, "top_k"),
        ({"stop": "\n"}, "stop"),  # a bare string would become per-character stops
        ({"stop": [""]}, "stop"),
        ({"stop_token_ids": [-1]}, "stop_token_ids"),
    ],
)
def test_sampling_params_reject_invalid(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SamplingParams(**kwargs)


def test_engine_config_triton_is_accepted_on_cuda(monkeypatch):
    _devices(monkeypatch, cuda=True, mps=False)
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: True)
    assert EngineConfig(attention_backend="triton").attention_backend == "triton"


def test_from_env_empty_means_default_and_overrides_win(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_BLOCK_SIZE", "")
    monkeypatch.setenv("NANOSERVE_MAX_NUM_SEQS", "8")
    cfg = EngineConfig.from_env(max_num_seqs=4)
    assert (cfg.block_size, cfg.max_num_seqs) == (16, 4)


def test_from_env_bad_env_value_is_validated(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_ATTENTION_BACKEND", "flash")
    with pytest.raises(ValueError, match="attention_backend"):
        EngineConfig.from_env()
