"""Reference paged attention must match a dense causal attention over the same tensors.

The paged path writes this step's keys and values into scattered pool slots and gathers
each sequence's context back before the softmax. If it is correct, only the memory layout
differs from an ordinary dense attention, so every test here compares the two. The oracle
is in ``paged_helpers.py``.
"""

import dataclasses

import pytest
import torch
from paged_helpers import HEAD_CASE_IDS, HEAD_CASES, build_batch, dense_oracle

from nanoserve.attention import AttentionMetadata, paged_attention_reference
from nanoserve.config import default_dtype

MIXED_SPECS = [(0, 6), (9, 1), (7, 3), (1, 1)]
ATOL, RTOL = 1e-5, 1e-4

head_cases = pytest.mark.parametrize("hq, hkv, d", HEAD_CASES, ids=HEAD_CASE_IDS)


def run(batch, layer=0):
    return paged_attention_reference(
        batch.query, batch.key, batch.value, batch.kv, layer, batch.meta, batch.scale
    )


def check_against_oracle(specs, hq, hkv, d):
    batch = build_batch(specs, hq=hq, hkv=hkv, d=d, dtype=torch.float32, device="cpu")
    out = run(batch)
    assert out.dtype is torch.float32
    torch.testing.assert_close(out, dense_oracle(batch), atol=ATOL, rtol=RTOL)
    return batch


@head_cases
def test_prefill_matches_dense(hq, hkv, d):
    check_against_oracle([(0, 6)], hq, hkv, d)


@head_cases
def test_decode_matches_dense(hq, hkv, d):
    check_against_oracle([(5, 1)], hq, hkv, d)


@head_cases
def test_chunked_prefill_matches_dense(hq, hkv, d):
    # The query is shorter than the context and has several rows, so this exercises the
    # offset of the causal mask.
    check_against_oracle([(7, 3)], hq, hkv, d)


@head_cases
def test_mixed_prefill_and_decode_batch_matches_dense(hq, hkv, d):
    batch = check_against_oracle(MIXED_SPECS, hq, hkv, d)
    assert batch.meta.query_lens == [6, 1, 3, 1]


def test_gqa_uses_kv_head_count_not_head_dim():
    """Eight query heads share two KV heads of size four, so the group size is 4.

    The first version of the reference read the KV head count from ``key.shape[2]``,
    which is ``head_dim`` (4). It computed a group of 2, expanded the KV heads to 4, and
    failed with a matmul shape error against the 8 query heads.
    """
    check_against_oracle(MIXED_SPECS, hq=8, hkv=2, d=4)


def test_build_batch_scrambles_physical_blocks():
    """The helper must hand out blocks out of order, or paging would go untested.

    A sequence of three blocks must not sit in ascending, consecutive blocks, which is
    what an unshuffled free list produces. This is checked for seeds 0 (the default), 1
    and 2.
    """
    block_size = 4
    for seed in (0, 1, 2):
        batch = build_batch(
            [(0, 12)],
            hq=4,
            hkv=2,
            d=8,
            dtype=torch.float32,
            device="cpu",
            block_size=block_size,
            seed=seed,
        )
        blocks = (batch.meta.context_slots[0][::block_size] // block_size).tolist()
        assert len(blocks) == 3
        assert blocks != sorted(blocks), f"seed {seed}: blocks {blocks} are ascending"


def test_output_does_not_depend_on_block_layout():
    outputs = []
    for interleave in (True, False):
        batch = build_batch(
            MIXED_SPECS,
            hq=4,
            hkv=2,
            d=8,
            dtype=torch.float32,
            device="cpu",
            interleave=interleave,
        )
        outputs.append(run(batch))
    assert torch.equal(outputs[0], outputs[1])


def test_write_stores_new_kv_at_slot_mapping():
    batch = build_batch(MIXED_SPECS, hq=4, hkv=2, d=8, dtype=torch.float32, device="cpu")
    run(batch)

    keys, values = batch.kv.gather(0, batch.meta.slot_mapping)
    assert torch.equal(keys, batch.key)
    assert torch.equal(values, batch.value)

    owned = torch.zeros(batch.kv.num_slots, dtype=torch.bool)
    for slots in batch.meta.context_slots:
        owned[slots] = True
    assert not batch.kv.k_cache[0][~owned].any()
    assert not batch.kv.v_cache[0][~owned].any()


def test_output_dtype_follows_query_dtype():
    batch = build_batch(MIXED_SPECS, hq=4, hkv=2, d=8, dtype=torch.bfloat16, device="cpu")
    out = run(batch)
    assert out.dtype is torch.bfloat16
    torch.testing.assert_close(out.float(), dense_oracle(batch), atol=3e-2, rtol=3e-2)


def test_attention_metadata_num_seqs():
    slots = torch.tensor([0, 1, 2], dtype=torch.int64)
    meta = AttentionMetadata(
        slot_mapping=slots[:2], query_lens=[1, 1], context_slots=[slots, slots]
    )
    assert meta.num_seqs == 2


def _replace_meta(batch, **changes):
    return {"meta": dataclasses.replace(batch.meta, **changes)}


# Each case maps a valid batch (specs [(5, 1), (0, 4)], so the pool holds context rows) to
# the keyword arguments of one bad call, plus a fragment of the expected message.
MALFORMED = {
    "query-not-3d": (lambda b: {"query": b.query[0]}, "3-D"),
    "key-not-3d": (lambda b: {"key": b.key[0], "value": b.value[0]}, "3-D"),
    "value-not-3d": (lambda b: {"value": b.value[0]}, "3-D"),
    "key-value-shape-differ": (lambda b: {"value": b.value[:, :1]}, "same shape"),
    "query-key-token-count-differ": (
        lambda b: {"key": b.key[:-1], "value": b.value[:-1]},
        "tokens",
    ),
    "query-key-head-dim-differ": (lambda b: {"query": b.query[..., :4]}, "head_dim"),
    "query-heads-not-multiple-of-kv-heads": (lambda b: {"query": b.query[:, :3]}, "multiple"),
    "cache-kv-head-count-differs": (
        lambda b: {"key": b.key[:, :1], "value": b.value[:, :1]},
        "num_kv_heads",
    ),
    "cache-head-dim-differs": (
        lambda b: {
            "query": b.query[..., :4],
            "key": b.key[..., :4],
            "value": b.value[..., :4],
        },
        "head_dim",
    ),
    "key-dtype-differs-from-cache": (lambda b: {"key": b.key.double()}, "dtype"),
    "value-dtype-differs-from-cache": (lambda b: {"value": b.value.double()}, "dtype"),
    "layer-out-of-range": (lambda b: {"layer": 1}, "layer"),
    "layer-negative": (lambda b: {"layer": -1}, "layer"),
    "empty-batch": (lambda b: _replace_meta(b, query_lens=[], context_slots=[]), "empty"),
    "query-lens-and-context-slots-differ": (
        lambda b: _replace_meta(b, context_slots=b.meta.context_slots[:1]),
        "context_slots",
    ),
    "query-lens-sum-differs-from-tokens": (
        lambda b: _replace_meta(b, query_lens=[1, 3]),
        "sum",
    ),
    "slot-mapping-wrong-length": (
        lambda b: _replace_meta(b, slot_mapping=b.meta.slot_mapping[:-1]),
        "slot_mapping",
    ),
    "zero-query-len": (lambda b: _replace_meta(b, query_lens=[0, 5]), "at least 1"),
    "query-len-exceeds-context": (
        lambda b: _replace_meta(
            b, context_slots=[b.meta.context_slots[0], b.meta.context_slots[1][-2:]]
        ),
        "exceeds",
    ),
    "context-slots-not-1d": (
        lambda b: _replace_meta(
            b, context_slots=[b.meta.context_slots[0], b.meta.context_slots[1][:, None]]
        ),
        "1-D",
    ),
}


@pytest.mark.parametrize("case", MALFORMED, ids=list(MALFORMED))
def test_rejects_malformed_batches(case):
    build_kwargs, message = MALFORMED[case]
    batch = build_batch([(5, 1), (0, 4)], hq=4, hkv=2, d=8, dtype=torch.float32, device="cpu")
    k_before = batch.kv.k_cache[0].clone()
    v_before = batch.kv.v_cache[0].clone()

    call = {
        "query": batch.query,
        "key": batch.key,
        "value": batch.value,
        "kv_cache": batch.kv,
        "layer": 0,
        "meta": batch.meta,
        "scale": batch.scale,
    }
    call.update(build_kwargs(batch))
    with pytest.raises(ValueError, match=message):
        paged_attention_reference(**call)

    # A rejected call must leave the pool exactly as it was, context rows included.
    assert torch.equal(batch.kv.k_cache[0], k_before)
    assert torch.equal(batch.kv.v_cache[0], v_before)


@pytest.mark.mps
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["float32", "bfloat16"])
@head_cases
def test_mps_mixed_batch_matches_dense(hq, hkv, d, dtype):
    if dtype is torch.bfloat16 and default_dtype("mps") is not torch.bfloat16:
        pytest.skip("this MPS build does not support bfloat16")
    batch = build_batch(MIXED_SPECS, hq=hq, hkv=hkv, d=d, dtype=dtype, device="mps")
    out = run(batch)
    assert out.device.type == "mps"
    assert out.dtype is dtype
    tolerance = (1e-4, 1e-4) if dtype is torch.float32 else (3e-2, 3e-2)
    torch.testing.assert_close(
        out.float().cpu(), dense_oracle(batch), atol=tolerance[0], rtol=tolerance[1]
    )
