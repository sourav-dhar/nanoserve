"""Block allocator correctness: reuse, no double free, capacity, id validation.

These tests are pure integer bookkeeping with no torch, so they run anywhere. If the
allocator is wrong here, nothing built on top of it can be right.
"""

import pytest

from nanoserve.kv import BlockAllocator, OutOfBlocksError


def test_allocate_and_free_roundtrip():
    alloc = BlockAllocator(num_blocks=4)
    assert alloc.num_free_blocks == 4
    a = alloc.allocate()
    b = alloc.allocate()
    assert alloc.num_free_blocks == 2
    assert a != b
    alloc.free(a)
    alloc.free(b)
    assert alloc.num_free_blocks == 4


def test_capacity_limit_raises():
    alloc = BlockAllocator(num_blocks=2)
    alloc.allocate()
    alloc.allocate()
    with pytest.raises(OutOfBlocksError, match="exhausted"):
        alloc.allocate()


def test_no_double_free():
    alloc = BlockAllocator(num_blocks=2)
    block = alloc.allocate()
    alloc.free(block)
    with pytest.raises(RuntimeError, match="double free"):
        alloc.free(block)


def test_refcount_shared_block_freed_once():
    alloc = BlockAllocator(num_blocks=2)
    block = alloc.allocate()
    alloc.incref(block)  # now referenced twice
    assert alloc.ref_count(block) == 2
    alloc.free(block)  # still held by one referent
    assert alloc.num_free_blocks == 1
    alloc.free(block)  # last referent -> back to the pool
    assert alloc.num_free_blocks == 2


def test_freed_blocks_are_reused():
    alloc = BlockAllocator(num_blocks=3)
    first = [alloc.allocate() for _ in range(3)]
    for b in first:
        alloc.free(b)
    second = [alloc.allocate() for _ in range(3)]
    assert sorted(second) == sorted(first)  # same physical ids come back


def test_fresh_allocator_hands_out_ids_in_order():
    alloc = BlockAllocator(3)
    assert [alloc.allocate() for _ in range(3)] == [0, 1, 2]


def test_used_plus_free_is_total():
    alloc = BlockAllocator(5)
    alloc.allocate()
    alloc.allocate()
    assert alloc.num_used_blocks == 2 and alloc.num_free_blocks == 3


def test_incref_on_free_block_raises():
    with pytest.raises(RuntimeError, match="cannot incref free block 0"):
        BlockAllocator(2).incref(0)


@pytest.mark.parametrize("bad", [-1, 4, 99, True, 1.0, "1"])
@pytest.mark.parametrize("method", ["free", "incref", "ref_count"])
def test_out_of_range_block_id_raises(method, bad):
    alloc = BlockAllocator(4)
    last = [alloc.allocate() for _ in range(4)][-1]
    with pytest.raises(ValueError, match="outside"):
        getattr(alloc, method)(bad)
    assert alloc.ref_count(last) == 1 and alloc.num_free_blocks == 0  # nothing was touched


@pytest.mark.parametrize("bad", [0, -1, True, 2.0, "4", None])
def test_invalid_num_blocks_raises(bad):
    with pytest.raises(ValueError, match="num_blocks"):
        BlockAllocator(bad)


def test_can_allocate():
    alloc = BlockAllocator(2)
    assert alloc.can_allocate(0) and alloc.can_allocate(2) and not alloc.can_allocate(3)
