import pytest
import torch

from nanoserve import config
from nanoserve.config import default_dtype, resolve_device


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
