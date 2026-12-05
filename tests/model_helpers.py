"""Test helpers that drive ``Qwen3ForCausalLM`` over a real paged KV pool.

``PagedRunner`` does at model level what ``paged_helpers.build_batch`` does at attention
level: it owns a pool, an allocator whose free list is scrambled by a seed, and one block
table per sequence, so physical blocks are scattered and interleaved across sequences. It
is test code. The engine's own model runner is a later session's work.

``blocks_for`` and ``assert_close`` are shared by the layer, model and parity tests
(``conftest.py`` stays self-contained, so they live here). The ``device`` fixture stays in each
test file: importing a fixture into a module trips ruff's F401 and F811.
"""

from __future__ import annotations

import math
from collections.abc import Hashable

import torch

from nanoserve.attention import AttentionMetadata
from nanoserve.kv import BlockAllocator, BlockTable, KVCache


def blocks_for(block_size: int, *totals: int) -> int:
    """Pool blocks for sequences of ``totals`` tokens: their blocks plus 4 that stay unused."""
    return sum(math.ceil(total / block_size) for total in totals) + 4


def assert_close(actual: torch.Tensor, expected: torch.Tensor, tol: float) -> None:
    """``torch.equal`` when the measured difference is 0, else a bound on the max abs difference."""
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.float32
    actual = actual.cpu()
    if tol == 0:
        assert torch.equal(actual, expected), (actual - expected).abs().max().item()
    else:
        diff = (actual - expected).abs().max().item()
        assert diff <= tol, f"max abs diff {diff} exceeds tolerance {tol}"


class PagedRunner:
    """Feed new tokens per sequence id through a model and read back logits.

    The pool is sized by the caller (``num_blocks``): the tests pick
    ``sum(ceil(total / block_size)) + 4`` so some blocks always stay unused. The allocator
    is drained and refilled in an order drawn from ``seed``, so a sequence gets scattered
    blocks, and sequences that grow in turn interleave in the pool.
    """

    def __init__(self, model, *, num_blocks: int, block_size: int = 4, seed: int = 0) -> None:
        self.model = model
        self.block_size = block_size
        self.kv = KVCache(
            model.num_layers,
            num_blocks,
            block_size,
            model.num_kv_heads,
            model.head_dim,
            model.dtype,
            model.device,
        )
        self.allocator = BlockAllocator(num_blocks)
        order = torch.randperm(num_blocks, generator=torch.Generator().manual_seed(seed))
        blocks = [self.allocator.allocate() for _ in range(num_blocks)]
        for index in order.tolist():
            self.allocator.free(blocks[index])
        self.tables: dict[Hashable, BlockTable] = {}

    def _on_device(self, values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int64, device=self.model.device)

    def run(self, work: dict[Hashable, list[int]]) -> torch.Tensor:
        """Run one step over the flat batch and return the hidden states, ``(T, hidden)``.

        ``work`` maps a sequence id to its new token ids; the batch follows the dict's order.
        Each sequence's positions continue from the tokens it already holds, and
        ``slot_mapping`` is the last ``query_lens[i]`` entries of each ``context_slots[i]``.
        """
        input_ids: list[int] = []
        positions: list[int] = []
        query_lens: list[int] = []
        context_slots: list[torch.Tensor] = []
        for seq_id, new_ids in work.items():
            table = self.tables.setdefault(seq_id, BlockTable(self.allocator, self.block_size))
            start = table.num_tokens
            table.allocate_for(len(new_ids))
            input_ids += new_ids
            positions += range(start, start + len(new_ids))
            query_lens.append(len(new_ids))
            context_slots.append(self._on_device(table.slots_for_range(0, table.num_tokens)))
        meta = AttentionMetadata(
            slot_mapping=torch.cat([s[-n:] for s, n in zip(context_slots, query_lens)]),
            query_lens=query_lens,
            context_slots=context_slots,
        )
        with torch.no_grad():
            return self.model.forward(
                self._on_device(input_ids), self._on_device(positions), self.kv, meta
            )

    def step(self, work: dict[Hashable, list[int]]) -> dict[Hashable, torch.Tensor]:
        """Run one step and return float32 CPU logits of each sequence's last new token."""
        hidden = self.run(work)
        last_rows = torch.tensor(
            [sum(len(ids) for ids in list(work.values())[: i + 1]) - 1 for i in range(len(work))],
            dtype=torch.int64,
            device=self.model.device,
        )
        with torch.no_grad():
            logits = self.model.compute_logits(hidden, last_rows)
        return {seq_id: row.float().cpu() for seq_id, row in zip(work, logits)}


def hf_last_logits(hf, ids: list[int]) -> torch.Tensor:
    """HF's float32 CPU logits for the last position of one sequence.

    ``hf`` is already on the device the caller chose.
    """
    device = next(hf.parameters()).device
    with torch.inference_mode():
        # logits_to_keep=1: only the last position's row, not (len(ids), vocab) FP32 logits (671 MB
        # for 640 tokens over Gemma's 262144-entry vocabulary)
        logits = hf(input_ids=torch.tensor([ids], device=device), logits_to_keep=1).logits
    return logits[0, -1].float().cpu()
