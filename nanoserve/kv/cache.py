"""The physical KV tensor pool.

The allocator and block table are bookkeeping only. This is where the key and value
tensors live. The pool is one tensor per layer for keys and one for values, indexed by
a flat physical slot. Writing new tokens scatters them into the pool at the slots the
block table hands out, and reading for attention gathers from those slots. Every block
is the same size, so the pool is allocated once at start-up and never grows.

Layout, per layer::

    k_cache[layer]  shape (num_blocks * block_size, num_kv_heads, head_dim)
    v_cache[layer]  shape (num_blocks * block_size, num_kv_heads, head_dim)

``(num_blocks, block_size)`` is flattened into a single slot axis, so a write is a plain
``index_copy_`` and a read is a plain ``index_select``. The reference path needs no
gather kernel.
"""

from __future__ import annotations

import math
import numbers
import operator

import torch

from nanoserve.kv.block_allocator import _check_count, _is_int


def _check_positive(value: object, name: str) -> int:
    """Return ``value`` as an ``int``, or raise ``ValueError`` if it is not a positive integer."""
    if not _is_int(value) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return operator.index(value)


class KVCache:
    """A pre-allocated pool of key and value blocks shared by every running sequence."""

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        self.num_layers = _check_positive(num_layers, "num_layers")
        self.num_blocks = _check_positive(num_blocks, "num_blocks")
        self.block_size = _check_positive(block_size, "block_size")
        self.num_kv_heads = _check_positive(num_kv_heads, "num_kv_heads")
        self.head_dim = _check_positive(head_dim, "head_dim")
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError(f"dtype must be a floating-point torch dtype, got {dtype!r}")
        self.dtype = dtype
        self.device = device

        # One K pool and one V pool per layer, allocated once and reused. An
        # unavailable device raises from torch here; there is no fallback.
        shape = (self.num_slots, self.num_kv_heads, self.head_dim)
        self.k_cache: list[torch.Tensor] = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(self.num_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(self.num_layers)
        ]

    @property
    def num_slots(self) -> int:
        """Total token slots in each per-layer pool."""
        return self.num_blocks * self.block_size

    def bytes_per_token(self) -> int:
        """KV bytes one token occupies across all layers, keys and values together.

        The element size is read from the pool tensor, so it is whatever the pool
        actually stores.
        """
        element_size = self.k_cache[0].element_size()
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * element_size

    def _check_layer(self, layer: int) -> None:
        if not _is_int(layer) or not 0 <= layer < self.num_layers:
            raise ValueError(f"layer must be in [0, {self.num_layers}), got {layer!r}")

    def write(
        self,
        layer: int,
        slot_mapping: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """Scatter this step's new keys and values into the pool at the given slots.

        ``slot_mapping`` is a 1-D int64 tensor of physical slots. ``key`` and ``value``
        have shape ``(len(slot_mapping), num_kv_heads, head_dim)``, the pool's dtype,
        and the pool's device.

        The layer, shapes, dtypes and devices are all checked from tensor metadata
        before the first copy, so a call rejected for any of those reasons leaves the
        pool untouched. The slot values themselves are not bounds-checked, because that
        would force a device sync on every layer. The caller must pass slots the block
        table issued. A slot that is out of range can fail during the copy, and the
        pool may then be partly written.
        """
        self._check_layer(layer)
        if slot_mapping.ndim != 1 or slot_mapping.dtype is not torch.int64:
            raise ValueError(
                "slot_mapping must be a 1-D int64 tensor, "
                f"got shape {tuple(slot_mapping.shape)} and dtype {slot_mapping.dtype}"
            )
        if key.shape != value.shape:
            raise ValueError(
                f"key and value must have the same shape, got {tuple(key.shape)} "
                f"and {tuple(value.shape)}"
            )
        expected = (slot_mapping.shape[0], self.num_kv_heads, self.head_dim)
        if tuple(key.shape) != expected:
            raise ValueError(f"key must have shape {expected}, got {tuple(key.shape)}")

        k_pool = self.k_cache[layer]
        if not (key.dtype == value.dtype == k_pool.dtype):
            raise ValueError(
                f"key dtype {key.dtype}, value dtype {value.dtype} and pool dtype "
                f"{k_pool.dtype} must all match"
            )
        for name, tensor in (("key", key), ("value", value), ("slot_mapping", slot_mapping)):
            if tensor.device != k_pool.device:
                raise ValueError(
                    f"{name} is on {tensor.device}, but the pool is on {k_pool.device}"
                )

        k_pool.index_copy_(0, slot_mapping, key)
        self.v_cache[layer].index_copy_(0, slot_mapping, value)

    def gather(self, layer: int, slot_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Read keys and values for a set of physical slots, such as one sequence's tokens.

        Returns ``(keys, values)``, each of shape
        ``(len(slot_indices), num_kv_heads, head_dim)``. As in ``write``, the slot
        values are not bounds-checked.
        """
        self._check_layer(layer)
        if slot_indices.ndim != 1:
            raise ValueError(f"slot_indices must be 1-D, got shape {tuple(slot_indices.shape)}")
        keys = self.k_cache[layer].index_select(0, slot_indices)
        values = self.v_cache[layer].index_select(0, slot_indices)
        return keys, values


def compute_num_kv_blocks(
    free_bytes: int,
    gpu_memory_utilization: float,
    bytes_per_token: int,
    block_size: int,
) -> int:
    """How many KV blocks fit in the memory left after the weights are resident.

    This is arithmetic on measured free memory, not a benchmark. Take the fraction of
    free memory the engine may use and divide by the bytes one block costs, rounding
    down. The engine is expected to call this at load time and print the result, so the
    reader sees what their card affords.

    Raises ``ValueError`` for invalid inputs, and also when the budget cannot hold even
    one block. A pool with no room for a block cannot serve any request, so the error
    is better than a pool the caller never asked for.
    """
    free_bytes = _check_count(free_bytes, "free_bytes")
    bytes_per_token = _check_positive(bytes_per_token, "bytes_per_token")
    block_size = _check_positive(block_size, "block_size")
    if (
        not isinstance(gpu_memory_utilization, numbers.Real)
        or isinstance(gpu_memory_utilization, bool)
        or math.isnan(gpu_memory_utilization)
        or not 0 < gpu_memory_utilization <= 1
    ):
        raise ValueError(
            f"gpu_memory_utilization must be in (0, 1], got {gpu_memory_utilization!r}"
        )

    usable = int(free_bytes * float(gpu_memory_utilization))
    bytes_per_block = bytes_per_token * block_size
    num_blocks = usable // bytes_per_block
    if num_blocks < 1:
        raise ValueError(
            f"{usable} usable bytes ({free_bytes} free at utilization "
            f"{gpu_memory_utilization}) cannot hold one KV block, which needs "
            f"{bytes_per_block} bytes ({block_size} tokens at {bytes_per_token} bytes each)"
        )
    return num_blocks
