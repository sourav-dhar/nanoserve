# S03 Paged KV Cache and Reference Attention Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port and fix the KV allocator and block table (issue #4) and the KV tensor pool and reference paged attention (issue #5), so that S04 onward can write K/V into a paged pool and attend over scattered blocks, with the GQA bug fixed and proven by mixed prefill+decode parity tests.

**Architecture:** Two feature branches and two PRs, in order: Part A `feat/4-kv-allocator-block-table` (`Closes #4`), then Part B `feat/5-kv-pool-paged-attention` (`Closes #5`), cut from `main` after Part A merges (`kv/cache.py` needs `BlockAllocator`, and both PRs edit the S03 entry in `docs/progress.yml` and the README). A third, docs-only PR closes the session (`Refs #4, #5`). Each unit is read from the reference tree, rewritten with the fixes below, and test-driven. Everything runs on CPU in CI; the MPS tests use `device="mps"` explicitly.

**Tech Stack:** Python 3.12 (uv), torch 2.15.0, pytest, ruff (versions from `uv.lock`).

**Spec:** `docs/superpowers/specs/2026-12-04-nanoserve-design.md` §7 rows #3 and #4, §10, §12; roadmap `docs/superpowers/plans/2026-12-04-nanoserve-roadmap.md` row S03 and Cross-session interfaces; `FACTS.md` §0; issues #4 and #5 (their acceptance criteria are binding); `docs/HANDOFF.md` (S03 to-dos).

## Global Constraints

The roadmap's Global Constraints all apply. In addition, for S03:

- Python 3.12 via uv only: every command is `uv run ...` or a `make` target; never the system Python.
- A command-line `-m` replaces the `-m 'not parity'` in pytest `addopts`, so every pytest command spells out `not parity`: fast gate `uv run pytest -m "not mps and not cuda and not parity"` (`make test`), MPS gate `uv run pytest -m "mps and not parity"` (`make test-mps`).
- Commits end with the trailer `Co-Authored-By: Claude <noreply@anthropic.com>`; PR bodies end with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.
- The reference tree `/Users/sourav/Workspace/capstone-mini-inference-engine-main` is read-only. Read each reference unit (`nanoserve/kv/*.py`, `nanoserve/attention/paged_attention.py`, `tests/test_block_allocator.py`, `tests/test_paged_attention.py`), then write the new file; never paste it unreviewed.
- `.env` in the repo is gitignored and holds real tokens. Never print a value; check existence only.
- Tests need no network, weights, or HF token. MPS tests are `@pytest.mark.mps`, pass `device="mps"` explicitly, and never fall back to CPU. The mixed-batch parity tests are NOT marked `parity`: that marker is for HF parity (S04) and is deselected by default, but this session's gate must run inside `make check`.
- No module under `nanoserve/` imports `triton`, `flash_attn`, `flashinfer`, or `vllm`, and importing `nanoserve` never initializes CUDA. `nanoserve/attention/__init__.py` must not import `triton_paged` (S10 adds it).
- Do not add fixtures or imports to `tests/conftest.py` (`tests/test_conftest_markers.py` replays its text in `pytester`). Shared test helpers go in `tests/paged_helpers.py`.
- Out of scope (later sessions): the Triton kernel (S10), building `AttentionMetadata` from block tables (S07 `model_runner`), copy-on-write block copies and prefix hashing (S18), the scheduler's use of these classes (S06), filling `EngineConfig.num_kv_blocks` (S07).
- `FACTS.md` §0 governs docstrings and PR text: no number that is neither measured nor pinned in `FACTS.md`. Prose follows `STYLE.md`.
- Run `uv run ruff format . && uv run ruff check .` before every commit; the code blocks in this plan are not pre-formatted.
- Subagents: implementers on Sonnet at high effort; reviewers on Opus at **high** effort (Sourav, 2026-12-04: not extra-high, for this session's PR reviews and the plan review).

## Review Focus

1. **The pool runs out halfway through growing a sequence.** `BlockTable.allocate_for` must leave both the table and the allocator exactly as they were when it raises `OutOfBlocksError` (the reference appended some blocks, then failed, leaving `blocks` and `num_tokens` out of step). Task 2 owns `test_allocate_for_is_atomic_on_exhaustion`.
2. **A negative or out-of-range block id, position, or layer.** In Python `free(-1)`, `slot_for_position(-1)`, and `kv.write(-1, ...)` silently address the last element. Each must raise `ValueError`. Task 1 owns `test_out_of_range_block_id_raises`; Task 2 owns `test_slot_for_position_out_of_range` and `test_slots_for_range_bounds`; Task 3 owns `test_layer_out_of_range_raises`.
3. **A forked sequence appends into a block it shares.** The parent and child would write different K/V into the same physical slots and corrupt each other. Until copy-on-write exists (S18), `allocate_for` must raise `RuntimeError` when the next token would land in a shared, partly filled block. Task 2 owns `test_fork_then_append_into_shared_partial_block_raises`.
4. **GPU memory too small for even one KV block.** The reference `compute_num_kv_blocks` returned `max(1, ...)`, so a pool that cannot fit one block still claimed one and failed later at allocation. It must raise `ValueError` instead, so a returned value is always at least 1. Task 3 owns `test_compute_raises_when_not_even_one_block_fits`.
5. **A malformed attention batch.** Examples: `num_query_heads` not divisible by `num_kv_heads`; `sum(query_lens)` not equal to the token count; a `query_len` longer than its context (the causal mask would give an all-masked row and NaN); K/V dtype different from the pool; an empty batch. Each must raise `ValueError` before anything is written to the pool. Task 4 owns `test_rejects_malformed_batches`.

## Rulings (decided in this plan)

- **R1 ids and positions are validated.** Block ids, token positions, and layer indices outside their range raise `ValueError` (never `IndexError`, never a wrap-around). "Integer" follows S02 (`numbers.Integral`, so numpy integers pass; bool and other types are rejected).
- **R2 no `assert` for caller errors.** The reference used `assert` for `incref` on a free block; that vanishes under `python -O`. It is a `RuntimeError` now.
- **R3 `allocate_for` is atomic.** It checks `allocator.can_allocate(need)` first and raises `OutOfBlocksError` before touching any state.
- **R4 `fork` has no copy-on-write yet.** `BlockTable.fork(allocator=None)` shares blocks by reference using `self.allocator`; passing a different allocator raises `ValueError` (the reference incref'd on whichever allocator it was handed). Appending into a shared partial tail block raises `RuntimeError` (Review Focus 3). Appending after a full shared block is fine, because the new block is private.
- **R5 `compute_num_kv_blocks` raises instead of clamping.** It validates its inputs (`free_bytes >= 0`, `0 < gpu_memory_utilization <= 1`, `bytes_per_token >= 1`, `block_size >= 1`) and raises `ValueError` when fewer than one block fits. This carries the HANDOFF to-do ("whoever fills `num_kv_blocks` must check `>= 1`"): `EngineConfig` validates only at construction, so S07 must assign the result of this function, which is never below 1, or check the value itself.
- **R6 GQA fix.** `paged_attention_reference` reads `num_kv_heads = key.shape[1]` (the reference read `key.shape[2]`, which is `head_dim`). The group size `num_query_heads // num_kv_heads` requires exact divisibility.
- **R7 validation happens before the pool write.** A rejected batch leaves the pool untouched.
- **R8 slot values are not bounds-checked in `KVCache.write` and `gather`**, because a check would force a device sync on every layer of every step. Callers build slots from a `BlockTable`, which keeps them in range. The docstrings say so.
- **R9 test shapes must expose the old bug.** Every attention test case uses `head_dim != num_kv_heads`; if they were equal, the old `shape[2]` bug would pass unnoticed. That is necessary but not sufficient: a case with a single KV head (`hkv == 1`) also passes under the bug if the wrong group is 1 or the head broadcasts, so the MQA case uses `head_dim = 4` (see `HEAD_CASES`). Under the old code the failure is a matmul shape error, not wrong numbers.

---

## Per-PR gates (run at the end of each part; `<N>` = issue, `<P>` = PR number)

- [ ] **G1 Local gates.** `make check`. Expected: ruff clean, pytest ends `passed` with no failures, `readme_sync --check` exits 0 silently. Then `make test-mps` (add `-rs` to show skip reasons). Expected: all MPS tests `passed`, none skipped (a skip means MPS was not used). If `gitleaks` is on PATH: `make secrets` reports no leaks. `git status --short` must not list `.env`.
- [ ] **G2 Open the PR.** `git push -u origin <branch>`, then `gh pr create --base main --title "<title>" --body-file <scratchpad>/pr-body.md`. The body file lives in the scratchpad, never in the repo, and follows `.github/pull_request_template.md`: `Closes #<N>`, what changed (bullets, including the rulings that apply), how it was tested (commands and pass lines), Devices CPU and MPS ticked, README ticked. The last line is `🤖 Generated with [Claude Code](https://claude.com/claude-code)`. Note `<P>`.
- [ ] **G3 Progress and README.** Edit `docs/progress.yml` as the part says, run `uv run python scripts/readme_sync.py` (prints `README.md updated`), then `make readme-check`, then commit `docs/progress.yml README.md` with `docs: track S03 progress (#<P>)` and the trailer, and push.
- [ ] **G4 Independent review.** A fresh reviewer (`model: "opus"`, `effort: "high"`) gets only `gh pr diff <P>`, the issue's acceptance criteria, and this plan's Review Focus, not the author's conclusions. Post its findings with `gh pr comment <P> --body-file <scratchpad>/review.md`; the body starts with the heading `## Automated review (Claude Opus)`. Fix each finding in a new commit (with the trailer) or answer it on the PR. `gh pr checks <P> --watch`: `lint`, `test`, `readme`, and `gitleaks` all pass.
- [ ] **G5 Merge.** Ask Sourav to merge this PR. An earlier approval never carries over. Do not merge yourself. After the merge: `git switch main && git pull --ff-only`.

---

## Part A: issue #4, branch `feat/4-kv-allocator-block-table`

This plan file is the branch's first commit (`docs: add S03 plan`).

### Task 1: BlockAllocator

**Files:**
- Create: `nanoserve/kv/block_allocator.py`, `nanoserve/kv/__init__.py`
- Test: `tests/test_block_allocator.py`

**Interfaces:**
- Consumes: nothing (reference: `nanoserve/kv/block_allocator.py`).
- Produces:
  - `class OutOfBlocksError(RuntimeError)`: raised when the pool is exhausted; the scheduler (S06) catches it.
  - `class BlockAllocator(num_blocks: int)`; `num_blocks` must be a positive integer (not bool), else `ValueError`.
  - Properties `num_blocks: int`, `num_free_blocks: int`, `num_used_blocks: int`.
  - `allocate() -> int`: lowest-order id from a FIFO free list (a fresh allocator yields 0, 1, 2, ...); refcount becomes 1; raises `OutOfBlocksError("KV pool exhausted: all {n} blocks are in use")`.
  - `incref(block_id: int) -> None`: `RuntimeError("cannot incref free block {id}")` if refcount is 0.
  - `free(block_id: int) -> None`: drop one reference, return the block to the free list at zero; `RuntimeError("double free of block {id}")` if refcount is 0.
  - `ref_count(block_id: int) -> int`; `can_allocate(num_blocks: int) -> bool`.
  - `incref`, `free`, and `ref_count` raise `ValueError("block id {id!r} is outside [0, {n})")` for any id that is not an integer (`numbers.Integral`, not bool) in range (negative, too large, bool, float, str).
  - `nanoserve/kv/__init__.py` exports `BlockAllocator`, `OutOfBlocksError` (Task 2 adds `BlockTable`, Task 3 adds the pool names), with the module docstring from the reference.

- [ ] **Step 1: Write the failing tests in `tests/test_block_allocator.py`.** Keep the reference's five tests (`test_allocate_and_free_roundtrip`, `test_capacity_limit_raises` now matching `"exhausted"`, `test_no_double_free`, `test_refcount_shared_block_freed_once`, `test_freed_blocks_are_reused`) and add:

```python
def test_fresh_allocator_hands_out_ids_in_order():
    alloc = BlockAllocator(3)
    assert [alloc.allocate() for _ in range(3)] == [0, 1, 2]

def test_used_plus_free_is_total():
    alloc = BlockAllocator(5)
    alloc.allocate(); alloc.allocate()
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
```

- [ ] **Step 2: Run** `uv run pytest tests/test_block_allocator.py -m "not mps and not cuda and not parity"`. Expected: collection error (`nanoserve.kv` does not exist).
- [ ] **Step 3: Implement `BlockAllocator` and `OutOfBlocksError`** in `nanoserve/kv/block_allocator.py` per the Interfaces block (rulings R1, R2). Keep the reference's `deque` free list and its explanatory docstrings; drop the `assert` in `allocate` (the free list cannot hold a referenced block). Add `nanoserve/kv/__init__.py`.
- [ ] **Step 4: Run the same command.** Expected: all pass.
- [ ] **Step 5: Commit** `feat: add KV block allocator (#4)` with the trailer (stage `nanoserve/kv/`, `tests/test_block_allocator.py`).

### Task 2: BlockTable

**Files:**
- Create: `nanoserve/kv/block_table.py`
- Modify: `nanoserve/kv/__init__.py` (export `BlockTable`)
- Test: `tests/test_block_allocator.py` (append; the issue names this file)

**Interfaces:**
- Consumes: `BlockAllocator` (`allocate`, `can_allocate`, `num_free_blocks`, `ref_count`, `incref`, `free`) from Task 1.
- Produces: `class BlockTable(allocator: BlockAllocator, block_size: int)` with attributes `allocator`, `block_size`, `blocks: list[int]`, `num_tokens: int`, property `num_blocks`; `block_size` must be a positive integer (not bool), else `ValueError`.
  - `blocks_needed_to_add(num_new_tokens: int) -> int` (new blocks only); `ValueError` if negative.
  - `allocate_for(num_new_tokens: int) -> None`: grows `blocks` and `num_tokens`. `ValueError` if negative. Atomic (R3): if `blocks_needed_to_add` exceeds `allocator.num_free_blocks`, raise `OutOfBlocksError` and change nothing. `RuntimeError(f"cannot append into shared block {id}: copy-on-write is not implemented (S18)")` if `num_new_tokens > 0`, the last block is partly filled (`num_tokens % block_size != 0`), and `allocator.ref_count(blocks[-1]) > 1` (R4).
  - `slot_for_position(position: int) -> int` (`block_id * block_size + offset`); `ValueError` unless `0 <= position < num_tokens`.
  - `slots_for_range(start: int, end: int) -> list[int]`; `ValueError` unless `0 <= start <= end <= num_tokens`.
  - `fork(allocator: BlockAllocator | None = None) -> BlockTable`: child shares every block, `incref`s each; `allocator` defaults to `self.allocator`; any other allocator raises `ValueError("fork must use this table's allocator")` (R4).
  - `free() -> None`: releases every block, clears `blocks`, sets `num_tokens = 0`; calling it twice is a no-op.

- [ ] **Step 1: Write the failing tests** (append). Keep the reference's `test_block_table_grows_only_when_block_fills`, `test_block_table_slot_math`, `test_fork_shares_blocks_by_reference`, then add:

```python
def test_allocate_for_is_atomic_on_exhaustion():
    alloc = BlockAllocator(3)
    table = BlockTable(alloc, block_size=4)
    table.allocate_for(5)                      # 2 blocks, 1 free
    free_before, blocks_before = alloc.num_free_blocks, list(table.blocks)
    with pytest.raises(OutOfBlocksError):
        table.allocate_for(12)                 # needs 3 more blocks, only 1 free
    assert table.num_tokens == 5 and table.blocks == blocks_before
    assert alloc.num_free_blocks == free_before

@pytest.mark.parametrize("method", ["allocate_for", "blocks_needed_to_add"])
def test_negative_token_count_raises(method):
    with pytest.raises(ValueError):
        getattr(BlockTable(BlockAllocator(2), 4), method)(-1)

def test_slot_for_position_out_of_range():
    table = BlockTable(BlockAllocator(4), 4); table.allocate_for(5)
    for bad in (-1, 5, 8):
        with pytest.raises(ValueError):
            table.slot_for_position(bad)

@pytest.mark.parametrize("start,end", [(-1, 2), (3, 2), (0, 6)])
def test_slots_for_range_bounds(start, end):
    table = BlockTable(BlockAllocator(4), 4); table.allocate_for(5)
    with pytest.raises(ValueError):
        table.slots_for_range(start, end)

def test_interleaved_tables_never_share_a_slot():
    # grow two tables alternately so their physical blocks interleave (0,2 and 1,3)
    alloc = BlockAllocator(6)
    a, b = BlockTable(alloc, 4), BlockTable(alloc, 4)
    for _ in range(2):
        a.allocate_for(4); b.allocate_for(4)
    assert a.blocks == [0, 2] and b.blocks == [1, 3]
    sa, sb = a.slots_for_range(0, 8), b.slots_for_range(0, 8)
    assert sa[:4] == [0, 1, 2, 3] and sa[4:] == [8, 9, 10, 11]
    assert len(set(sa) | set(sb)) == 16 and not set(sa) & set(sb)

def test_free_releases_blocks_and_is_idempotent():
    alloc = BlockAllocator(4); table = BlockTable(alloc, 4); table.allocate_for(6)
    table.free(); table.free()
    assert alloc.num_free_blocks == 4 and table.blocks == [] and table.num_tokens == 0

def test_fork_then_append_into_shared_partial_block_raises():
    alloc = BlockAllocator(8)
    parent = BlockTable(alloc, 4); parent.allocate_for(5)   # last block holds 1 of 4
    child = parent.fork()
    for t in (parent, child):
        with pytest.raises(RuntimeError, match="shared"):
            t.allocate_for(1)
    assert parent.num_tokens == child.num_tokens == 5

def test_fork_then_append_after_full_block_gets_a_private_block():
    alloc = BlockAllocator(8)
    parent = BlockTable(alloc, 4); parent.allocate_for(4)   # block full
    child = parent.fork(); child.allocate_for(1)
    assert child.blocks[:1] == parent.blocks and alloc.ref_count(child.blocks[1]) == 1

def test_fork_with_foreign_allocator_raises():
    table = BlockTable(BlockAllocator(4), 4); table.allocate_for(4)
    with pytest.raises(ValueError, match="allocator"):
        table.fork(BlockAllocator(4))

@pytest.mark.parametrize("bad", [0, -4, True, 2.0])
def test_invalid_block_size_raises(bad):
    with pytest.raises(ValueError, match="block_size"):
        BlockTable(BlockAllocator(2), bad)
```

  Also `test_slots_for_range_empty_range_is_empty_list` (`slots_for_range(2, 2) == []`).
- [ ] **Step 2: Run** `uv run pytest tests/test_block_allocator.py -m "not mps and not cuda and not parity"`. Expected: the new tests FAIL (`BlockTable` not importable).
- [ ] **Step 3: Implement `BlockTable`** in `nanoserve/kv/block_table.py` per the Interfaces block and rulings R1, R3, R4. Keep the reference's docstring about the page-table idea; update the `fork` docstring to say copy-on-write is not implemented and that appending into a shared partial block raises.
- [ ] **Step 4: Run the same command.** Expected: all pass. Then `uv run pytest -m "not mps and not cuda and not parity"` (whole suite) passes.
- [ ] **Step 5: Commit** `feat: add KV block table (#4)` with the trailer.

### Part A close

- [ ] Run **G1**, **G2** (title `feat: KV block allocator and block table (S03, #4)`, `Closes #4`), then **G3** with this `docs/progress.yml` edit: S03 `status: in_progress`, `prs: [<P>]`. Then **G4**, **G5**.

---

## Part B: issue #5, branch `feat/5-kv-pool-paged-attention`

Cut from `main` after Part A merges (`git switch main && git pull --ff-only && git switch -c feat/5-kv-pool-paged-attention`). The S03 entry already says `in_progress` with Part A's PR, so edit `docs/progress.yml` only in G3 and append the new PR number.

### Task 3: KVCache and compute_num_kv_blocks

**Files:**
- Create: `nanoserve/kv/cache.py`, `tests/test_kv_cache.py`
- Modify: `nanoserve/kv/__init__.py` (export `KVCache`, `compute_num_kv_blocks`)

**Interfaces:**
- Consumes: nothing from earlier tasks (the package `__init__` gains two exports).
- Produces:
  - `class KVCache(num_layers: int, num_blocks: int, block_size: int, num_kv_heads: int, head_dim: int, dtype: torch.dtype, device: str)`: the five integers must be positive (not bool), `dtype` floating point, else `ValueError`. Attributes with those names; `k_cache` and `v_cache` are `list[torch.Tensor]`, one zero tensor of shape `(num_blocks * block_size, num_kv_heads, head_dim)` per layer, on `device` (an unavailable device raises from torch; no fallback). Property `num_slots`.
  - `bytes_per_token() -> int`: `2 * num_layers * num_kv_heads * head_dim * element_size` where the element size comes from the pool tensor (`self.k_cache[0].element_size()`), not `torch.finfo`.
  - `write(layer: int, slot_mapping: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None`: `index_copy_` into both pools. `ValueError` for: `layer` not in `[0, num_layers)`; `slot_mapping` not 1-D int64; `key.shape != value.shape`; `key.shape != (len(slot_mapping), num_kv_heads, head_dim)`; `key.dtype`, `value.dtype`, or the pool dtype differ; `key`, `value`, or `slot_mapping` not on the pool's device (compare `.device.type`). All of these are metadata reads (no device sync) and run before the first `index_copy_`, so a rejected call never half-writes the pool (K written, V failed).
  - `gather(layer: int, slot_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`: `index_select` on both pools; `ValueError` for a bad layer or non-1-D slot tensor.
  - `compute_num_kv_blocks(free_bytes: int, gpu_memory_utilization: float, bytes_per_token: int, block_size: int) -> int`: `int(free_bytes * gpu_memory_utilization) // (bytes_per_token * block_size)`; validation and the raise are ruling R5 (message contains `"one KV block"` and the bytes one block needs).

- [ ] **Step 1: Write the failing tests in `tests/test_kv_cache.py`** (CPU, float32 unless noted):
  - `test_pool_shapes_and_dtype`: 3 layers, 8 blocks, block size 4, 2 heads, dim 8: `len(k_cache) == 3`, each `(32, 2, 8)`, all zeros, `num_slots == 32`.
  - `test_write_then_gather_roundtrip`: write 3 tokens to scattered slots `[9, 2, 5]` and gather `[5, 9, 2]`; the rows come back in the gather order and equal the written values.
  - `test_write_is_per_layer_and_leaves_other_slots_alone`: a write to layer 1 leaves layer 0 all zeros and every unwritten slot of layer 1 zero.
  - `test_layer_out_of_range_raises`: layers `-1` and `num_layers` raise `ValueError` for both `write` and `gather`.
  - `test_write_rejects_bad_shapes`: 2-D slot mapping, int32 slot mapping, key rows not equal to slot count, wrong head count, wrong head dim, value shape different from key: each `ValueError`.
  - `test_bytes_per_token`: 2 layers, 3 heads, dim 4: float32 gives 192, bfloat16 gives 96.
  - `test_invalid_constructor_args_raise`: parametrized zero, negative, bool for each integer; `dtype=torch.int64` raises.
  - `test_compute_num_kv_blocks_arithmetic`: `compute_num_kv_blocks(1_000_000, 0.5, 100, 16) == 312` (500_000 // 1_600, rounded down), and the boundary `compute_num_kv_blocks(1_600, 1.0, 100, 16) == 1`.
  - `test_compute_raises_when_not_even_one_block_fits`: `pytest.raises(ValueError, match="one KV block")` for `(1_000, 0.5, 100, 16)`.
  - `test_compute_validates_inputs`: negative `free_bytes`; `gpu_memory_utilization` of 0, 1.5, nan; `bytes_per_token` 0; `block_size` 0.
  - `@pytest.mark.mps test_mps_write_gather_roundtrip` parametrized over `float32` and `bfloat16` (skip bf16 unless `default_dtype("mps") is torch.bfloat16`): `device="mps"`, slot tensors on `mps`, round-trip equal, `k_cache[0].device.type == "mps"`.
- [ ] **Step 2: Run** `uv run pytest tests/test_kv_cache.py -m "not mps and not cuda and not parity"`. Expected: collection error (module missing).
- [ ] **Step 3: Implement `nanoserve/kv/cache.py`** per the Interfaces block and R5, R8. Keep the reference's layout docstring (flat slot axis, `index_copy_` write, `index_select` read) and add the R8 note on unchecked slot values.
- [ ] **Step 4: Run the same command, then** `uv run pytest tests/test_kv_cache.py -m "mps and not parity" -rs`. Expected: all pass, MPS tests not skipped.
- [ ] **Step 5: Commit** `feat: add KV pool and compute_num_kv_blocks (#5)` with the trailer.

### Task 4: Reference paged attention with the GQA fix

**Files:**
- Create: `nanoserve/attention/__init__.py`, `nanoserve/attention/paged_attention.py`, `tests/paged_helpers.py`, `tests/test_paged_attention.py`

**Interfaces:**
- Consumes: `KVCache` (`write`, `gather`, `num_kv_heads`, `head_dim`, `dtype`, `num_layers`) from Task 3 and `BlockAllocator`/`BlockTable` from Part A.
- Produces:
  - `@dataclass class AttentionMetadata(slot_mapping: torch.Tensor, query_lens: list[int], context_slots: list[torch.Tensor])` with property `num_seqs`. Docstring states the invariant: each sequence's new tokens are the last `query_lens[i]` entries of its `context_slots[i]`, and `slot_mapping` is the concatenation of those entries (not checked, to avoid a device sync).
  - `paged_attention_reference(query, key, value, kv_cache, layer, meta, scale) -> torch.Tensor` with shapes `(T, Hq, D)`, `(T, Hkv, D)`, `(T, Hkv, D)`, returning `(T, Hq, D)` in the query dtype. It validates first (R7), then writes K/V, then per sequence gathers its context, expands KV heads with `num_kv_heads = key.shape[1]` and `group = Hq // Hkv` (R6), and runs fp32 causal softmax where query row `j` sits at absolute position `s_len - q_len + j`.
  - `ValueError` (before any write) for: `query`/`key`/`value` not 3-D; `key.shape != value.shape`; token counts of `query` and `key` differ; head dims differ; `Hq % Hkv != 0`; `kv_cache.num_kv_heads != Hkv` or `kv_cache.head_dim != D`; `key.dtype` or `value.dtype` differs from `kv_cache.dtype`; layer out of range; empty batch (`query_lens == []`); `len(query_lens) != len(context_slots)`; `sum(query_lens) != T`; `slot_mapping.shape != (T,)`; any `q_len < 1`; any `q_len > len(context_slots[i])`.
  - `nanoserve/attention/__init__.py` exports `AttentionMetadata`, `paged_attention_reference` only.
  - Test helper `tests/paged_helpers.py`: `HEAD_CASES` (the `(Hq, Hkv, D)` triples below), `def build_batch(specs: list[tuple[int, int]], *, hq, hkv, d, dtype, device, block_size=4, interleave=True, seed=0) -> Batch`, and `def dense_oracle(batch) -> torch.Tensor`. `specs` is a list of `(ctx_len, q_len)`: `ctx_len` tokens are already cached, `q_len` are new this step. `build_batch` generates full-sequence random q/k/v per sequence on CPU, creates the `KVCache` (one layer, enough blocks) on `device`, grows the `BlockTable`s in round-robin block-size chunks when `interleave` (so physical blocks interleave) after allocating and freeing a few blocks to scramble the free list, writes the first `ctx_len` K/V rows of each sequence with `kv.write`, and returns a `Batch` dataclass with `kv`, `meta` (built from the tables; `slot_mapping` and every `context_slots` tensor are int64 on `device`, because MPS rejects CPU indices), this step's `query`/`key`/`value` (moved to `device` and cast to `dtype`), `scale = d ** -0.5`, and the full CPU float32 tensors (kept on CPU for the oracle). `dense_oracle` is independent of paging: per sequence it runs `torch.nn.functional.scaled_dot_product_attention(q_full, k_full, v_full, is_causal=True, enable_gqa=True)` on CPU in float32 (from the dtype-rounded inputs) and keeps the last `q_len` rows, concatenated over sequences.
  - `HEAD_CASES = [(4, 4, 8), (4, 2, 8), (16, 8, 16), (8, 1, 4), (16, 2, 8)]` (groups 1, 2, 2, 8, 8; Qwen3's ratio is 16/8; every case has `d != hkv`, R9). Probed under the old `key.shape[2]` code on the mixed specs: (4,4,8) passes, because the group is 1 either way; (4,2,8), (16,8,16), (16,2,8), and (8,1,4) fail with a matmul shape error. The earlier choice (8,1,16) would have passed under the bug, because a single KV head broadcasts, so it is not used.

- [ ] **Step 1: Write the failing tests in `tests/test_paged_attention.py`** (CPU float32 unless noted; tolerance `atol=1e-5, rtol=1e-4`; each compares `paged_attention_reference(b.query, b.key, b.value, b.kv, 0, b.meta, b.scale)` with `dense_oracle(b)`):
  - `test_prefill_matches_dense` over `HEAD_CASES`: specs `[(0, 6)]`.
  - `test_decode_matches_dense` over `HEAD_CASES`: specs `[(5, 1)]`.
  - `test_chunked_prefill_matches_dense` over `HEAD_CASES`: specs `[(7, 3)]` (query shorter than context, more than one row: exercises the mask offset).
  - `test_mixed_prefill_and_decode_batch_matches_dense` over `HEAD_CASES`: specs `[(0, 6), (9, 1), (7, 3), (1, 1)]`, and `meta.query_lens == [6, 1, 3, 1]`. This is the issue's "mixed prefill+decode parity" criterion.
  - `test_gqa_group_sizes_2_and_8_are_covered`: asserts `{hq // hkv for hq, hkv, _ in HEAD_CASES} >= {2, 8}` (guards the parametrization against edits).
  - `test_gqa_uses_kv_head_count_not_head_dim`: `hq=8, hkv=2, d=4` mixed batch matches the oracle. The reference read `key.shape[2]` (`head_dim`, 4), so it computes group 2 instead of 4 and fails with a matmul shape error (8 query heads against 4 repeated KV heads). The docstring says so.
  - `test_output_does_not_depend_on_block_layout`: the same specs and seed with `interleave=True` and `interleave=False` give bit-identical output (`torch.equal`).
  - `test_write_stores_new_kv_at_slot_mapping`: after the call, `kv.gather(0, meta.slot_mapping)` equals this step's key and value; every slot outside all `context_slots` is still zero.
  - `test_output_dtype_follows_query_dtype`: bfloat16 on CPU gives a bfloat16 output within `atol=3e-2, rtol=3e-2` of the oracle.
  - `test_rejects_malformed_batches`: parametrized over the `ValueError` cases listed in Interfaces (each built by mutating a valid batch: mismatched `Hq % Hkv`, `query_lens` summing wrong, `q_len > context`, key token count, cache head count, key dtype mismatch, value dtype mismatch, empty batch, zero `q_len`, `len(query_lens) != len(context_slots)`, layer 1 on a one-layer pool). The base batch uses specs `[(5, 1), (0, 4)]`, so the pool already holds context rows. Each case clones `kv.k_cache[0]` and `kv.v_cache[0]` before the call, asserts `pytest.raises(ValueError)`, and asserts both pools are `torch.equal` to their clones afterwards (R7: unchanged, not zero).
  - `test_attention_metadata_num_seqs`.
  - `@pytest.mark.mps test_mps_mixed_batch_matches_dense`: parametrized over `HEAD_CASES` and `dtype` in `float32`, `bfloat16` (bf16 skipped unless `default_dtype("mps") is torch.bfloat16`); `device="mps"`; the output's `device.type == "mps"`; tolerance `atol=1e-4, rtol=1e-4` for float32 and `atol=3e-2, rtol=3e-2` for bfloat16 (compare `out.float().cpu()` with the CPU oracle).
- [ ] **Step 2: Run** `uv run pytest tests/test_paged_attention.py -m "not mps and not cuda and not parity"`. Expected: collection error (`nanoserve.attention` missing; the helper module imports it too).
- [ ] **Step 3: Implement `nanoserve/attention/paged_attention.py`** per the Interfaces block and R6, R7. Keep the reference's module docstring and `_sdpa_causal(q, k, v, q_len, s_len, scale)` (fp32 softmax, causal mask with the `s_len - q_len` offset, cast back to the input dtype). Add the validation block at the top. Fix the GQA line. Add `nanoserve/attention/__init__.py`.
- [ ] **Step 4: Verify the regression test is real.** Temporarily change `key.shape[1]` to `key.shape[2]`, run `uv run pytest tests/test_paged_attention.py -m "not mps and not cuda and not parity" -k "gqa or mixed or prefill"`, and confirm the group-2 and group-8 cases FAIL; revert the change. Record the failing test names for the PR body.
- [ ] **Step 5: Run** `uv run pytest tests/test_paged_attention.py -m "not mps and not cuda and not parity"`, then `uv run pytest -m "mps and not parity" -rs`. Expected: all pass, MPS tests not skipped.
- [ ] **Step 6: Commit** `feat: add reference paged attention with GQA fix (#5)` with the trailer.

### Part B close

- [ ] Run **G1**, **G2** (title `feat: KV pool and reference paged attention (S03, #5)`, `Closes #5`; the body lists the failing test names from Task 4 Step 4), then **G3** with this `docs/progress.yml` edit: S03 stays `in_progress`, `prs: [<A>, <P>]`. Then **G4**, **G5**.

---

## Part C: session close-out, branch `docs/5-s03-handoff` (`Refs #4, #5`)

Cut from `main` after Part B merges.

### Task 5: HANDOFF, progress, memory

**Files:**
- Modify: `docs/HANDOFF.md`, `docs/progress.yml`, `README.md` (generated)

- [ ] **Step 1: Rewrite `docs/HANDOFF.md`**, keeping its structure: State (merged PR numbers and squash commits for S03, test counts from `make check` and `make test-mps`), Decisions (rulings R1 to R9 as they landed; Sourav's 2026-12-04 instruction that this session's reviewers run on Opus at high effort, not extra-high, which overrides the roadmap and `~/.claude/CLAUDE.md` for S03 only; anything else decided during the session), Interfaces now frozen for S04 to S09 (the Produces blocks of Tasks 1 to 4, with exact signatures), Known risks and to-dos (carry the still-open S01/S02 items unchanged; add: `fork` has no copy-on-write (S18); `KVCache.write`/`gather` do not bounds-check slots (R8); S07 must take `num_kv_blocks` from `compute_num_kv_blocks`, which never returns below 1 (R5), or check `>= 1` itself), Next session (S04: loader, layers, Qwen3 forward, HF parity; design rows #5 = issue #6; the S04 plan is written first; note #6 should mention `ModelConfig.eos_token_ids`).
- [ ] **Step 2: Open the PR first** (commit the HANDOFF rewrite, push, `gh pr create`, body `Refs #4, #5`), so its number is known. Then edit `docs/progress.yml`: S03 `status: done`, `prs: [<A>, <B>, <this PR>]`; run `uv run python scripts/readme_sync.py`, `make check`; commit `docs: close out S03` with the trailer; push.
- [ ] **Step 3: Wait for CI, then ask for the merge.** The diff is docs only, so the Opus reviewer is skipped; still run `gh pr checks <P> --watch` (`lint`, `test`, `readme`, `gitleaks` pass), then ask Sourav to merge (**G5**).
- [ ] **Step 4: Memory.** Save any non-obvious facts learned this session to `~/.claude/projects/-Users-sourav-Workspace-capstone-mini-inference-engine-main/memory/` (for example, the `enable_gqa` and MPS findings, if any) and index them in `MEMORY.md`.

---

## Self-review notes

- Spec coverage: design §7 row #3 (allocator, block table, `test_block_allocator.py`) is Tasks 1 and 2; row #4 (pool, reference attention, GQA fix, `test_paged_attention.py` with prefill, decode, mixed, group > 1) is Tasks 3 and 4; roadmap gates (GQA fix, mixed parity, groups 2 and 8) map to `test_gqa_uses_kv_head_count_not_head_dim`, `test_mixed_prefill_and_decode_batch_matches_dense`, and `test_gqa_group_sizes_2_and_8_are_covered`. Issue #4 criteria: allocation, free, exhaustion tests in Task 1. Issue #5 criteria: all four are tests in Task 4.
- HANDOFF to-dos touching S03: `num_kv_blocks >= 1` (R5, Task 3, close-out note); strict-branch ordering (Parts A, B, C cut after the previous merge); "not parity" in every command (Global Constraints).
- Interface names match the roadmap's Cross-session interfaces (`BlockAllocator(num_blocks)`, `OutOfBlocksError`, `BlockTable(allocator, block_size)`, `KVCache(...)`, `compute_num_kv_blocks(...)`, `AttentionMetadata(...)`, `paged_attention_reference(...)`). The only signature change is `fork(allocator=None)` (R4), which nothing in the reference calls.
