"""Block allocator and block table correctness: reuse, no double free, capacity,
id validation, slot math, atomic growth, and forking.

These tests are pure integer bookkeeping with no torch, so they run anywhere. If the
allocator is wrong here, nothing built on top of it can be right.
"""

import pytest

from nanoserve.kv import BlockAllocator, BlockTable, OutOfBlocksError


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


@pytest.mark.parametrize("bad", [-1, True, 1.5, "1", None])
def test_can_allocate_rejects_invalid_counts(bad):
    with pytest.raises(ValueError, match="num_blocks"):
        BlockAllocator(2).can_allocate(bad)


def test_freed_block_goes_to_the_back_of_the_line():
    alloc = BlockAllocator(4)
    alloc.allocate()
    alloc.allocate()
    alloc.free(0)
    assert alloc.allocate() == 2  # 0 queues behind the blocks that were already free


def test_block_table_grows_only_when_block_fills():
    alloc = BlockAllocator(num_blocks=8)
    table = BlockTable(alloc, block_size=4)
    # First 4 tokens fit one block.
    assert table.blocks_needed_to_add(4) == 1
    table.allocate_for(4)
    assert table.num_blocks == 1
    # The 5th token needs a second block.
    assert table.blocks_needed_to_add(1) == 1
    table.allocate_for(1)
    assert table.num_blocks == 2
    assert table.num_tokens == 5


def test_block_table_slot_math():
    alloc = BlockAllocator(num_blocks=8)
    table = BlockTable(alloc, block_size=4)
    table.allocate_for(6)  # two blocks
    b0, b1 = table.blocks
    # Position 0 -> (block b0, offset 0); position 5 -> (block b1, offset 1).
    assert table.slot_for_position(0) == b0 * 4 + 0
    assert table.slot_for_position(5) == b1 * 4 + 1
    assert table.slots_for_range(0, 6) == [
        b0 * 4 + 0,
        b0 * 4 + 1,
        b0 * 4 + 2,
        b0 * 4 + 3,
        b1 * 4 + 0,
        b1 * 4 + 1,
    ]


def test_fork_shares_blocks_by_reference():
    alloc = BlockAllocator(num_blocks=8)
    parent = BlockTable(alloc, block_size=4)
    parent.allocate_for(4)
    used_before = alloc.num_used_blocks
    child = parent.fork(alloc)
    # Forking shares the same physical block, not a copy.
    assert child.blocks == parent.blocks
    assert alloc.num_used_blocks == used_before  # no new block consumed
    assert alloc.ref_count(parent.blocks[0]) == 2
    child.free()
    assert alloc.ref_count(parent.blocks[0]) == 1  # parent still holds it


def test_allocate_for_is_atomic_on_exhaustion():
    alloc = BlockAllocator(3)
    table = BlockTable(alloc, block_size=4)
    table.allocate_for(5)  # 2 blocks, 1 free
    free_before, blocks_before = alloc.num_free_blocks, list(table.blocks)
    with pytest.raises(OutOfBlocksError):
        table.allocate_for(12)  # needs 3 more blocks, only 1 free
    assert table.num_tokens == 5 and table.blocks == blocks_before
    assert alloc.num_free_blocks == free_before


def test_allocate_for_can_use_the_last_free_block():
    alloc = BlockAllocator(2)
    table = BlockTable(alloc, 4)
    table.allocate_for(5)  # takes both blocks; the tail block holds 1 token
    table.allocate_for(3)  # fills the tail, needs no new block
    assert alloc.num_free_blocks == 0 and table.num_tokens == 8
    with pytest.raises(OutOfBlocksError):
        table.allocate_for(1)
    assert table.num_tokens == 8 and table.num_blocks == 2


@pytest.mark.parametrize("method", ["allocate_for", "blocks_needed_to_add"])
def test_negative_token_count_raises(method):
    with pytest.raises(ValueError):
        getattr(BlockTable(BlockAllocator(2), 4), method)(-1)


@pytest.mark.parametrize("method", ["allocate_for", "blocks_needed_to_add"])
@pytest.mark.parametrize("bad", [True, 1.0, "1"])
def test_non_integer_token_count_raises(method, bad):
    with pytest.raises(ValueError):
        getattr(BlockTable(BlockAllocator(2), 4), method)(bad)


def test_slot_for_position_out_of_range():
    table = BlockTable(BlockAllocator(4), 4)
    table.allocate_for(5)
    for bad in (-1, 5, 8):
        with pytest.raises(ValueError):
            table.slot_for_position(bad)


def test_slot_for_position_rejects_non_integer():
    table = BlockTable(BlockAllocator(4), 4)
    table.allocate_for(5)
    for bad in (True, 1.0, "1"):
        with pytest.raises(ValueError):
            table.slot_for_position(bad)


@pytest.mark.parametrize("start,end", [(-1, 2), (3, 2), (0, 6), (6, 6)])
def test_slots_for_range_bounds(start, end):
    table = BlockTable(BlockAllocator(4), 4)
    table.allocate_for(5)
    with pytest.raises(ValueError):
        table.slots_for_range(start, end)


def test_slots_for_range_empty_range_is_empty_list():
    table = BlockTable(BlockAllocator(4), 4)
    table.allocate_for(5)
    assert table.slots_for_range(2, 2) == []


def test_interleaved_tables_never_share_a_slot():
    # grow two tables alternately so their physical blocks interleave (0,2 and 1,3)
    alloc = BlockAllocator(6)
    a, b = BlockTable(alloc, 4), BlockTable(alloc, 4)
    for _ in range(2):
        a.allocate_for(4)
        b.allocate_for(4)
    assert a.blocks == [0, 2] and b.blocks == [1, 3]
    sa, sb = a.slots_for_range(0, 8), b.slots_for_range(0, 8)
    assert sa[:4] == [0, 1, 2, 3] and sa[4:] == [8, 9, 10, 11]
    assert len(set(sa) | set(sb)) == 16 and not set(sa) & set(sb)


def test_free_releases_blocks_and_is_idempotent():
    alloc = BlockAllocator(4)
    table = BlockTable(alloc, 4)
    table.allocate_for(6)
    table.free()
    table.free()
    assert alloc.num_free_blocks == 4 and table.blocks == [] and table.num_tokens == 0


def test_fork_then_append_into_shared_partial_block_raises():
    alloc = BlockAllocator(8)
    parent = BlockTable(alloc, 4)
    parent.allocate_for(5)  # last block holds 1 of 4
    child = parent.fork()
    for t in (parent, child):
        with pytest.raises(RuntimeError, match="shared"):
            t.allocate_for(1)
    assert parent.num_tokens == child.num_tokens == 5


def test_allocate_zero_on_shared_partial_block_is_a_no_op():
    alloc = BlockAllocator(8)
    parent = BlockTable(alloc, 4)
    parent.allocate_for(5)  # last block holds 1 of 4
    child = parent.fork()
    free_before, blocks_before = alloc.num_free_blocks, list(parent.blocks)
    for t in (parent, child):
        t.allocate_for(0)
        assert t.num_tokens == 5 and t.blocks == blocks_before
    assert alloc.num_free_blocks == free_before


def test_append_succeeds_once_the_sibling_has_freed_the_shared_block():
    alloc = BlockAllocator(8)
    parent = BlockTable(alloc, 4)
    parent.allocate_for(5)  # last block holds 1 of 4
    child = parent.fork()
    parent.free()  # the shared tail is back to one reference
    child.allocate_for(1)
    assert child.num_tokens == 6 and alloc.ref_count(child.blocks[-1]) == 1


def test_fork_then_append_after_full_block_gets_a_private_block():
    alloc = BlockAllocator(8)
    parent = BlockTable(alloc, 4)
    parent.allocate_for(4)  # block full
    child = parent.fork()
    child.allocate_for(1)
    assert child.blocks[:1] == parent.blocks and alloc.ref_count(child.blocks[1]) == 1


def test_fork_with_foreign_allocator_raises():
    table = BlockTable(BlockAllocator(4), 4)
    table.allocate_for(4)
    with pytest.raises(ValueError, match="allocator"):
        table.fork(BlockAllocator(4))


@pytest.mark.parametrize("bad", [0, -4, True, 2.0])
def test_invalid_block_size_raises(bad):
    with pytest.raises(ValueError, match="block_size"):
        BlockTable(BlockAllocator(2), bad)
