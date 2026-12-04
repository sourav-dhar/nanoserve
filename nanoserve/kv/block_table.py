"""The per-sequence block table: a logical-to-physical map over KV blocks.

A sequence sees its KV cache as one contiguous run of token positions ``0, 1, 2, ...``.
Physically those positions live in scattered blocks. The block table is the
indirection: logical position ``t`` lives in physical block ``blocks[t // block_size]``
at offset ``t % block_size``. This is exactly a page table, and it is what lets the
allocator hand out any free block without the sequence caring where it landed.
"""

from __future__ import annotations

import operator

from nanoserve.kv.block_allocator import BlockAllocator, OutOfBlocksError, _is_int


def _check_count(value: object, name: str) -> int:
    """Return ``value`` as an ``int``, or raise ``ValueError`` if it is not a non-negative integer."""
    if not _is_int(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return operator.index(value)


class BlockTable:
    """The physical blocks backing one sequence, in logical order.

    ``allocate_for`` grows the sequence, taking a new block only when the current last
    block is full. ``fork`` shares the parent's blocks by reference, and ``free``
    releases every block back to the allocator.
    """

    def __init__(self, allocator: BlockAllocator, block_size: int) -> None:
        if not _is_int(block_size) or block_size <= 0:
            raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
        self.allocator = allocator
        self.block_size = operator.index(block_size)
        self.blocks: list[int] = []  # physical block ids, in logical order
        self.num_tokens: int = 0

    @property
    def num_blocks(self) -> int:
        """The number of physical blocks this sequence holds."""
        return len(self.blocks)

    def _num_blocks_for(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def blocks_needed_to_add(self, num_new_tokens: int) -> int:
        """How many *new* physical blocks are needed to append this many tokens.

        The scheduler asks this before admitting work, so it can preempt instead of
        hitting :class:`OutOfBlocksError` mid-forward.
        """
        num_new_tokens = _check_count(num_new_tokens, "num_new_tokens")
        target = self._num_blocks_for(self.num_tokens + num_new_tokens)
        return max(0, target - self.num_blocks)

    def allocate_for(self, num_new_tokens: int) -> None:
        """Grow the sequence by ``num_new_tokens`` tokens, taking new blocks as needed.

        The call is atomic: if the pool cannot supply every block that is needed,
        :class:`OutOfBlocksError` is raised and the table and the allocator are left
        unchanged. A :class:`RuntimeError` is raised when the new tokens would be
        written into a partly filled last block that another table also holds, because
        copy-on-write is not implemented.
        """
        num_new_tokens = _check_count(num_new_tokens, "num_new_tokens")
        if num_new_tokens > 0 and self.num_tokens % self.block_size != 0:
            last = self.blocks[-1]
            if self.allocator.ref_count(last) > 1:
                raise RuntimeError(
                    f"cannot append into shared block {last}: copy-on-write is not implemented (S18)"
                )
        need = self.blocks_needed_to_add(num_new_tokens)
        if need > self.allocator.num_free_blocks:
            raise OutOfBlocksError(
                f"need {need} more blocks but only {self.allocator.num_free_blocks} are free"
            )
        for _ in range(need):
            self.blocks.append(self.allocator.allocate())
        self.num_tokens += num_new_tokens

    def slot_for_position(self, position: int) -> int:
        """The flat physical slot (``block_id * block_size + offset``) of a token.

        This is the index the KV pool writes to and the attention gather reads from.
        """
        if not _is_int(position) or not 0 <= position < self.num_tokens:
            raise ValueError(f"position {position!r} is outside [0, {self.num_tokens})")
        position = operator.index(position)
        block_id = self.blocks[position // self.block_size]
        return block_id * self.block_size + position % self.block_size

    def slots_for_range(self, start: int, end: int) -> list[int]:
        """Flat physical slots for logical positions ``[start, end)``."""
        if not (_is_int(start) and _is_int(end) and 0 <= start <= end <= self.num_tokens):
            raise ValueError(
                f"range [{start!r}, {end!r}) must satisfy 0 <= start <= end <= {self.num_tokens}"
            )
        return [self.slot_for_position(p) for p in range(start, end)]

    def fork(self, allocator: BlockAllocator | None = None) -> BlockTable:
        """Share every block with a child sequence via reference counting.

        The child starts identical to the parent, and each block gains one reference,
        so the shared prefix is stored once. The child must use this table's
        allocator; ``allocator`` is accepted only so that callers can say so
        explicitly, and any other allocator raises ``ValueError``.

        Copy-on-write is not implemented. Appending a token into a shared block that
        is only partly filled raises ``RuntimeError`` for both tables. Appending after
        the last shared block is full is fine, because the new token starts a private
        block.
        """
        if allocator is not None and allocator is not self.allocator:
            raise ValueError("fork must use this table's allocator")
        child = BlockTable(self.allocator, self.block_size)
        child.blocks = list(self.blocks)
        child.num_tokens = self.num_tokens
        for block_id in child.blocks:
            self.allocator.incref(block_id)
        return child

    def free(self) -> None:
        """Release every physical block back to the allocator.

        Calling it again on an already freed table does nothing.
        """
        for block_id in self.blocks:
            self.allocator.free(block_id)
        self.blocks.clear()
        self.num_tokens = 0
