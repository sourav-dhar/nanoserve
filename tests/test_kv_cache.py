"""KV pool and block-count arithmetic: shapes, scatter/gather round trip, validation.

The pool is plain tensors, so everything here except the MPS case runs on CPU. The
MPS case checks that a write and a read stay on the device they were given.
"""

import math

import pytest
import torch

from nanoserve.config import default_dtype
from nanoserve.kv import KVCache, compute_num_kv_blocks


def make_cache(dtype: torch.dtype = torch.float32, device: str = "cpu") -> KVCache:
    return KVCache(
        num_layers=3,
        num_blocks=8,
        block_size=4,
        num_kv_heads=2,
        head_dim=8,
        dtype=dtype,
        device=device,
    )


def test_pool_shapes_and_dtype():
    cache = make_cache()
    assert len(cache.k_cache) == 3
    assert len(cache.v_cache) == 3
    assert cache.num_slots == 32
    for pool in cache.k_cache + cache.v_cache:
        assert pool.shape == (32, 2, 8)
        assert pool.dtype is torch.float32
        assert not pool.any()


def test_write_then_gather_roundtrip():
    cache = make_cache()
    slots = torch.tensor([9, 2, 5], dtype=torch.int64)
    key = torch.arange(3 * 2 * 8, dtype=torch.float32).reshape(3, 2, 8)
    value = key + 1000.0
    cache.write(0, slots, key, value)

    order = torch.tensor([5, 9, 2], dtype=torch.int64)
    keys, values = cache.gather(0, order)
    assert torch.equal(keys, key[[2, 0, 1]])
    assert torch.equal(values, value[[2, 0, 1]])


def test_write_is_per_layer_and_leaves_other_slots_alone():
    cache = make_cache()
    slots = torch.tensor([9, 2, 5], dtype=torch.int64)
    key = torch.ones(3, 2, 8)
    value = torch.full((3, 2, 8), 2.0)
    cache.write(1, slots, key, value)

    assert not cache.k_cache[0].any()
    assert not cache.v_cache[0].any()
    untouched = torch.ones(32, dtype=torch.bool)
    untouched[slots] = False
    assert not cache.k_cache[1][untouched].any()
    assert not cache.v_cache[1][untouched].any()
    assert torch.equal(cache.k_cache[1][slots], key)
    assert torch.equal(cache.v_cache[1][slots], value)


@pytest.mark.parametrize("layer", [-1, 3])
def test_layer_out_of_range_raises(layer):
    cache = make_cache()
    slots = torch.tensor([0], dtype=torch.int64)
    kv = torch.zeros(1, 2, 8)
    with pytest.raises(ValueError, match="layer"):
        cache.write(layer, slots, kv, kv)
    with pytest.raises(ValueError, match="layer"):
        cache.gather(layer, slots)


def test_gather_rejects_non_1d_slots():
    cache = make_cache()
    with pytest.raises(ValueError, match="1-D"):
        cache.gather(0, torch.zeros(2, 2, dtype=torch.int64))


def test_write_rejects_bad_shapes():
    cache = make_cache()
    slots = torch.tensor([1, 2], dtype=torch.int64)
    good = torch.ones(2, 2, 8)
    before = cache.k_cache[0].clone()

    bad_calls = {
        "2-D slot mapping": (slots.reshape(1, 2), good, good),
        "int32 slot mapping": (slots.to(torch.int32), good, good),
        "key rows differ from slot count": (slots, torch.ones(3, 2, 8), torch.ones(3, 2, 8)),
        "wrong head count": (slots, torch.ones(2, 3, 8), torch.ones(2, 3, 8)),
        "wrong head dim": (slots, torch.ones(2, 2, 4), torch.ones(2, 2, 4)),
        "value shape differs from key": (slots, good, torch.ones(2, 2, 4)),
        "key dtype differs from pool": (slots, good.to(torch.float16), good.to(torch.float16)),
        "value dtype differs from key": (slots, good, good.to(torch.float16)),
    }
    for name, (s, k, v) in bad_calls.items():
        with pytest.raises(ValueError):
            cache.write(0, s, k, v)
        # A rejected call must not half-write the pool.
        assert torch.equal(cache.k_cache[0], before), name
        assert not cache.v_cache[0].any(), name


def test_bytes_per_token():
    f32 = KVCache(2, 1, 1, 3, 4, torch.float32, "cpu")
    bf16 = KVCache(2, 1, 1, 3, 4, torch.bfloat16, "cpu")
    assert f32.bytes_per_token() == 192
    assert bf16.bytes_per_token() == 96


_INT_ARGS = ["num_layers", "num_blocks", "block_size", "num_kv_heads", "head_dim"]


@pytest.mark.parametrize("name", _INT_ARGS)
@pytest.mark.parametrize("bad", [0, -1, True])
def test_invalid_constructor_args_raise(name, bad):
    kwargs = {
        "num_layers": 1,
        "num_blocks": 2,
        "block_size": 2,
        "num_kv_heads": 1,
        "head_dim": 2,
        "dtype": torch.float32,
        "device": "cpu",
    }
    kwargs[name] = bad
    with pytest.raises(ValueError, match=name):
        KVCache(**kwargs)


def test_non_floating_dtype_raises():
    with pytest.raises(ValueError, match="dtype"):
        KVCache(1, 2, 2, 1, 2, torch.int64, "cpu")


def test_compute_num_kv_blocks_arithmetic():
    # 500_000 // 1_600 is 312.5, rounded down.
    assert compute_num_kv_blocks(1_000_000, 0.5, 100, 16) == 312
    assert compute_num_kv_blocks(1_600, 1.0, 100, 16) == 1


def test_compute_raises_when_not_even_one_block_fits():
    with pytest.raises(ValueError, match="one KV block") as excinfo:
        compute_num_kv_blocks(1_000, 0.5, 100, 16)
    assert "1600" in str(excinfo.value)


@pytest.mark.parametrize(
    "args",
    [
        (-1, 0.5, 100, 16),
        (1_000_000, 0, 100, 16),
        (1_000_000, 1.5, 100, 16),
        (1_000_000, math.nan, 100, 16),
        (1_000_000, 0.5, 0, 16),
        (1_000_000, 0.5, 100, 0),
        (True, 0.5, 100, 16),
        (1_000_000, 0.5, True, 16),
        (1_000_000, 0.5, 100, True),
    ],
)
def test_compute_validates_inputs(args):
    with pytest.raises(ValueError):
        compute_num_kv_blocks(*args)


@pytest.mark.mps
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_mps_write_gather_roundtrip(dtype):
    if dtype is torch.bfloat16 and default_dtype("mps") is not torch.bfloat16:
        pytest.skip("bfloat16 is not the default dtype on this MPS device")
    cache = make_cache(dtype=dtype, device="mps")
    assert cache.k_cache[0].device.type == "mps"

    slots = torch.tensor([9, 2, 5], dtype=torch.int64, device="mps")
    key = torch.randn(3, 2, 8, device="mps").to(dtype)
    value = torch.randn(3, 2, 8, device="mps").to(dtype)
    cache.write(0, slots, key, value)

    order = torch.tensor([5, 9, 2], dtype=torch.int64, device="mps")
    keys, values = cache.gather(0, order)
    assert keys.device.type == "mps"
    assert torch.equal(keys.cpu(), key[[2, 0, 1]].cpu())
    assert torch.equal(values.cpu(), value[[2, 0, 1]].cpu())
