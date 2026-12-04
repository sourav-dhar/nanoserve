"""The physical block allocator: a free list over fixed-size KV blocks.

This is the smallest piece of the paging idea, and an easy one to get subtly wrong.
The cache is one pool of ``num_blocks`` fixed-size blocks. A block is either free or
held by one or more sequences. The allocator hands out free block ids and takes them
back, and it refuses to double-free, to over-allocate, or to act on an id that does
not name a block.

There is no attention math here and no tensors, only integer bookkeeping. That is the
point of paging: memory management is decoupled from the model.
"""

from __future__ import annotations

import numbers
import operator
from collections import deque


def _is_int(value: object) -> bool:
    """True for ``int`` and other integral numbers, never for bool."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _check_count(value: object, name: str) -> int:
    """Return ``value`` as an ``int``, or raise ``ValueError`` if it is not a non-negative integer."""
    if not _is_int(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return operator.index(value)


class OutOfBlocksError(RuntimeError):
    """Raised when a sequence needs a block and the pool is exhausted.

    This is a normal, expected condition under load, not a bug. The scheduler (S06) is
    expected to avoid it by checking ``blocks_needed_to_add`` first, or to catch it
    and preempt.
    """


class BlockAllocator:
    """A free list of physical block ids in ``[0, num_blocks)``.

    Free blocks are kept in a FIFO queue, so a fresh allocator hands out ids 0, 1, 2,
    and so on, and a freed block goes to the back of the line.

    Reference counts let sequences share blocks. Copy-on-write, which lets a shared
    block be written safely, arrives in S18. A block is returned to the free list only
    when its reference count reaches zero.
    """

    def __init__(self, num_blocks: int) -> None:
        if not _is_int(num_blocks) or num_blocks <= 0:
            raise ValueError(f"num_blocks must be a positive integer, got {num_blocks!r}")
        self._num_blocks = operator.index(num_blocks)
        self._free: deque[int] = deque(range(self._num_blocks))
        self._ref_count: list[int] = [0] * self._num_blocks

    @property
    def num_blocks(self) -> int:
        """The total number of blocks in the pool."""
        return self._num_blocks

    @property
    def num_free_blocks(self) -> int:
        """The number of blocks with no references."""
        return len(self._free)

    @property
    def num_used_blocks(self) -> int:
        """The number of blocks with at least one reference."""
        return self._num_blocks - self.num_free_blocks

    def _check_id(self, block_id: object) -> int:
        """Return ``block_id`` as an ``int``, or raise ``ValueError`` if it names no block."""
        if _is_int(block_id):
            index = operator.index(block_id)
            if 0 <= index < self._num_blocks:
                return index
        raise ValueError(f"block id {block_id!r} is outside [0, {self._num_blocks})")

    def allocate(self) -> int:
        """Take one free block, mark it referenced once, and return its id."""
        if not self._free:
            raise OutOfBlocksError(f"KV pool exhausted: all {self._num_blocks} blocks are in use")
        block_id = self._free.popleft()
        self._ref_count[block_id] = 1
        return block_id

    def incref(self, block_id: int) -> None:
        """Add a reference to an already-allocated block (used when forking)."""
        block_id = self._check_id(block_id)
        if self._ref_count[block_id] == 0:
            raise RuntimeError(f"cannot incref free block {block_id}")
        self._ref_count[block_id] += 1

    def free(self, block_id: int) -> None:
        """Drop one reference; return the block to the pool at zero references."""
        block_id = self._check_id(block_id)
        if self._ref_count[block_id] == 0:
            raise RuntimeError(f"double free of block {block_id}")
        self._ref_count[block_id] -= 1
        if self._ref_count[block_id] == 0:
            self._free.append(block_id)

    def ref_count(self, block_id: int) -> int:
        """The number of references currently held on ``block_id``."""
        return self._ref_count[self._check_id(block_id)]

    def can_allocate(self, num_blocks: int) -> bool:
        """True if at least ``num_blocks`` blocks are free."""
        num_blocks = _check_count(num_blocks, "num_blocks")
        return self.num_free_blocks >= num_blocks
