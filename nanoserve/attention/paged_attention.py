"""Reference paged attention, in plain PyTorch.

This is the readable version of the operation that makes the engine work. It does two
things per layer:

1. Write this step's new keys and values into the shared KV pool, at the physical slots
   the block tables handed out.
2. Read each sequence's full context back from its (possibly scattered) blocks and run
   attention over it.

The read is where paging shows up. A sequence's keys are not contiguous in memory, so we
gather them by physical slot before the softmax. That gather is the cost of paging, and
it lets many sequences share the pool with little wasted space. This version exists so
that the math is easy to read and so that a faster kernel has something exact to be
checked against.

A layer can also be a sliding-window layer: each query then attends to only the last
``sliding_window`` keys up to and including its own, instead of the whole causal prefix.
This version still gathers the whole context and masks the keys outside the window, so
the window changes the result and not the cost.

The function handles a mixed batch. Some sequences contribute a whole prompt in this
step (prefill, ``query_len`` equal to the prompt length) and others contribute one token
(decode, ``query_len`` equal to 1). Continuous batching relies on that mix.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from nanoserve.kv.block_allocator import _is_int
from nanoserve.kv.cache import KVCache


@dataclass
class AttentionMetadata:
    """What attention needs to know about the current step's flat batch.

    - ``slot_mapping``: a ``(num_tokens,)`` int64 tensor with the physical slot to write
      each new token's K/V to.
    - ``query_lens``: the number of tokens each sequence contributes this step (its
      prompt length, or 1).
    - ``context_slots``: for each sequence, a 1-D int64 tensor with the physical slots
      of its whole live context, including the tokens written this step. It is built
      once per step from the block tables and reused by every layer.

    The two tensors must agree. Each sequence's new tokens are the last
    ``query_lens[i]`` entries of ``context_slots[i]``, and ``slot_mapping`` is the
    concatenation of those entries in sequence order. This is not checked, because
    comparing slot values would force a device sync on every layer. ``from_context_slots``
    builds ``slot_mapping`` from ``context_slots`` so that they agree by construction.
    """

    slot_mapping: torch.Tensor
    query_lens: list[int]
    context_slots: list[torch.Tensor]

    @property
    def num_seqs(self) -> int:
        return len(self.query_lens)

    @classmethod
    def from_context_slots(
        cls, context_slots: list[torch.Tensor], query_lens: list[int]
    ) -> AttentionMetadata:
        """Build the metadata for a step from each sequence's context slots.

        ``slot_mapping`` is made here, as the concatenation of the last ``query_lens[i]``
        entries of ``context_slots[i]``, so that the agreement described above holds by
        construction. It is int64 and on the same device as the context slots.

        Raises ``ValueError`` for an empty batch, a length mismatch, a ``query_lens``
        entry that is not an integer of at least 1 or that exceeds its context, or a
        context that is not a 1-D int64 tensor, with all of them on one device type.
        Only shapes, dtypes, devices and Python values are inspected, so this does not
        wait for the device, and the slot values are not checked.
        """
        if not query_lens:
            raise ValueError("the batch is empty: query_lens has no sequences")
        if len(query_lens) != len(context_slots):
            raise ValueError(
                f"query_lens has {len(query_lens)} entries but context_slots has "
                f"{len(context_slots)}"
            )
        device_type = context_slots[0].device.type
        for i, (q_len, slots) in enumerate(zip(query_lens, context_slots)):
            if not _is_int(q_len):
                raise ValueError(f"query_lens[{i}] must be an integer, got {q_len!r}")
            if slots.dtype is not torch.int64:
                raise ValueError(f"context_slots[{i}] must be int64, got {slots.dtype}")
            if slots.ndim != 1:
                raise ValueError(f"context_slots[{i}] must be 1-D, got shape {tuple(slots.shape)}")
            if slots.device.type != device_type:
                raise ValueError(
                    f"context_slots[{i}] is on {slots.device.type}, but context_slots[0] "
                    f"is on {device_type}: all must be on one device"
                )
            if q_len < 1:
                raise ValueError(f"query_lens[{i}] must be at least 1, got {q_len}")
            if q_len > slots.shape[0]:
                raise ValueError(
                    f"query_lens[{i}] ({q_len}) exceeds the {slots.shape[0]} slots in "
                    f"context_slots[{i}]"
                )
        slot_mapping = torch.cat(
            [slots[-q_len:] for slots, q_len in zip(context_slots, query_lens)]
        )
        return cls(
            slot_mapping=slot_mapping,
            query_lens=list(query_lens),
            context_slots=list(context_slots),
        )


def _validate(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: KVCache,
    layer: int,
    meta: AttentionMetadata,
    sliding_window: int | None = None,
) -> None:
    """Raise ``ValueError`` for a malformed call, before anything is written.

    Only tensor metadata (shapes, dtypes, devices) and Python values are inspected, so
    no check needs a device sync. The values inside ``slot_mapping`` and
    ``context_slots`` are not checked.
    """
    if sliding_window is not None and (not _is_int(sliding_window) or sliding_window < 1):
        raise ValueError(
            f"sliding_window must be None or an integer of at least 1, got {sliding_window!r}"
        )
    for name, tensor in (("query", query), ("key", key), ("value", value)):
        if tensor.ndim != 3:
            raise ValueError(
                f"{name} must be 3-D (num_tokens, heads, head_dim), got shape {tuple(tensor.shape)}"
            )
    if key.shape != value.shape:
        raise ValueError(
            f"key and value must have the same shape, got {tuple(key.shape)} "
            f"and {tuple(value.shape)}"
        )
    num_tokens, num_query_heads, head_dim = query.shape
    num_kv_heads = key.shape[1]
    if key.shape[0] != num_tokens:
        raise ValueError(f"query has {num_tokens} tokens but key has {key.shape[0]} tokens")
    if key.shape[2] != head_dim:
        raise ValueError(f"query head_dim {head_dim} does not match key head_dim {key.shape[2]}")
    if num_query_heads < 1 or num_kv_heads < 1:
        raise ValueError(
            f"query and key must each have at least 1 head, got {num_query_heads} "
            f"query heads and {num_kv_heads} KV heads"
        )
    if kv_cache.num_kv_heads != num_kv_heads or kv_cache.head_dim != head_dim:
        raise ValueError(
            f"the cache holds num_kv_heads={kv_cache.num_kv_heads}, "
            f"head_dim={kv_cache.head_dim}, but key has num_kv_heads={num_kv_heads}, "
            f"head_dim={head_dim}"
        )
    if num_query_heads % num_kv_heads != 0:
        raise ValueError(
            f"query heads ({num_query_heads}) must be a multiple of KV heads ({num_kv_heads})"
        )
    if not query.dtype.is_floating_point:
        raise ValueError(f"query must be floating-point, got {query.dtype}")
    pool_device = kv_cache.k_cache[0].device
    if query.device.type != pool_device.type:
        raise ValueError(f"query is on {query.device.type}, but the pool is on {pool_device.type}")
    if key.dtype != kv_cache.dtype or value.dtype != kv_cache.dtype:
        raise ValueError(
            f"key dtype {key.dtype} and value dtype {value.dtype} must both match "
            f"the cache dtype {kv_cache.dtype}"
        )
    if not _is_int(layer) or not 0 <= layer < kv_cache.num_layers:
        raise ValueError(f"layer must be in [0, {kv_cache.num_layers}), got {layer!r}")

    if not meta.query_lens:
        raise ValueError("the batch is empty: query_lens has no sequences")
    for i, q_len in enumerate(meta.query_lens):
        if not _is_int(q_len):
            raise ValueError(f"query_lens[{i}] must be an integer, got {q_len!r}")
    if len(meta.query_lens) != len(meta.context_slots):
        raise ValueError(
            f"query_lens has {len(meta.query_lens)} entries but context_slots has "
            f"{len(meta.context_slots)}"
        )
    if sum(meta.query_lens) != num_tokens:
        raise ValueError(
            f"sum of query_lens is {sum(meta.query_lens)} but query has {num_tokens} tokens"
        )
    if tuple(meta.slot_mapping.shape) != (num_tokens,):
        raise ValueError(
            f"slot_mapping must have shape ({num_tokens},), got {tuple(meta.slot_mapping.shape)}"
        )
    for i, (q_len, slots) in enumerate(zip(meta.query_lens, meta.context_slots)):
        if slots.dtype is not torch.int64:
            raise ValueError(f"context_slots[{i}] must be int64, got {slots.dtype}")
        if slots.device.type != pool_device.type:
            raise ValueError(
                f"context_slots[{i}] is on {slots.device.type}, but the pool is on "
                f"{pool_device.type}"
            )
        if slots.ndim != 1:
            raise ValueError(f"context_slots[{i}] must be 1-D, got shape {tuple(slots.shape)}")
        if q_len < 1:
            raise ValueError(f"query_lens[{i}] must be at least 1, got {q_len}")
        if q_len > slots.shape[0]:
            raise ValueError(
                f"query_lens[{i}] ({q_len}) exceeds the {slots.shape[0]} slots in "
                f"context_slots[{i}]"
            )


def paged_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: KVCache,
    layer: int,
    meta: AttentionMetadata,
    scale: float,
    *,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Paged causal attention for one decoder layer.

    Args:
        query: ``(num_tokens, num_query_heads, head_dim)``, this step's queries.
        key, value: ``(num_tokens, num_kv_heads, head_dim)``, this step's new K/V, in the
            cache's dtype.
        kv_cache: the shared pool to write into and read from.
        layer: which layer's pool to use.
        meta: the per-step attention metadata.
        scale: the softmax scale, usually ``1 / sqrt(head_dim)``.
        sliding_window: ``None`` for full causal attention. An integer ``w >= 1`` limits
            each query, at absolute position ``p``, to the keys ``c`` with
            ``p - w < c <= p``: its own key and the ``w - 1`` before it. ``w == 1`` is
            the query alone, and a ``w`` at least as long as the context is the same as
            ``None``. Keyword-only.

    Returns:
        ``(num_tokens, num_query_heads, head_dim)`` attention output, in the dtype of
        ``query``.

    Raises:
        ValueError: if the shapes, dtypes, devices, layer, metadata or ``sliding_window``
            are inconsistent or invalid.
            These checks read tensor metadata only and run before the pool is written,
            so a call rejected for them leaves the pool unchanged. The slot values are
            not checked, because that would force a device sync on every layer. A slot
            that is out of range can fail during the write or the gather, and the pool
            may then be partly written.
    """
    _validate(query, key, value, kv_cache, layer, meta, sliding_window)

    # 1. Write the new K/V into the pool at their physical slots.
    kv_cache.write(layer, meta.slot_mapping, key, value)

    num_query_heads = query.shape[1]
    num_kv_heads = key.shape[1]  # axis 1 is the head axis; axis 2 is head_dim
    group = num_query_heads // num_kv_heads  # how many query heads share one KV head

    outputs: list[torch.Tensor] = []
    q_start = 0
    for q_len, slots in zip(meta.query_lens, meta.context_slots):
        q_i = query[q_start : q_start + q_len]  # (q_len, Hq, D)
        s_i = slots.shape[0]

        # 2. Gather this sequence's full context from its scattered blocks.
        k_i, v_i = kv_cache.gather(layer, slots)  # (s_i, Hkv, D)

        # Expand the KV heads to match the query heads (grouped-query attention).
        if group > 1:
            k_i = k_i.repeat_interleave(group, dim=1)  # (s_i, Hq, D)
            v_i = v_i.repeat_interleave(group, dim=1)

        outputs.append(
            _sdpa_causal(q_i, k_i, v_i, q_len, s_i, scale, sliding_window)
        )  # (q_len, Hq, D)
        q_start += q_len

    return torch.cat(outputs, dim=0)


def _sdpa_causal(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_len: int,
    s_len: int,
    scale: float,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Scaled dot-product attention for one sequence, with the right causal mask.

    The query rows are the last ``q_len`` positions of an ``s_len``-long context, so
    query row ``j`` sits at absolute position ``s_len - q_len + j`` and may attend to
    keys ``0`` through that position. For a decode step (``q_len == 1``) this is the
    whole context. For a fresh prefill (``q_len == s_len``) it is the ordinary
    lower-triangular mask.

    With ``sliding_window`` set, row ``j`` may attend only to the keys at positions
    ``c`` with ``position - sliding_window < c <= position``, so the keys further back
    are masked as well. The window is applied to absolute positions, not to the key
    axis, because for ``q_len > 1`` each row ends at a different key.

    The softmax runs in float32 for stability, and the result is cast back to the input
    dtype.
    """
    dtype = q.dtype
    # (H, q_len, D) and (H, s_len, D)
    qh = q.transpose(0, 1).float()
    kh = k.transpose(0, 1).float()
    vh = v.transpose(0, 1).float()

    scores = torch.matmul(qh, kh.transpose(-1, -2)) * scale  # (H, q_len, s_len)

    # Causal mask: row j (absolute position s_len - q_len + j) attends to columns up to it.
    row_pos = torch.arange(q_len, device=q.device).unsqueeze(1) + (s_len - q_len)
    col_pos = torch.arange(s_len, device=q.device).unsqueeze(0)
    mask = col_pos > row_pos  # True where attention is forbidden
    if sliding_window is not None:
        mask = mask | (col_pos <= row_pos - sliding_window)  # too far back for the window
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vh)  # (H, q_len, D)
    return out.transpose(0, 1).to(dtype)  # (q_len, H, D)
