# Handoff

State as of 2026-12-04: S01, S02, and S03 are done and merged. Next is S04.

## State

- S01 merged as PR #34 (squash commit `1f1541c`, closed issue #1) and its close-out PR #35
  (`Refs #1`).
- S02 merged as two PRs. PR #36 (squash commit `1ab3d5a`) closed issue #2: config, utils, env
  report. PR #37 (squash commit `38082a5`) closed issue #3: tokenizer and incremental
  detokenizer. Its close-out PR #38 (`Refs #2, #3`) rewrote this file and set S02 to done in
  `docs/progress.yml`.
- S03 merged as two PRs. PR #39 (squash commit `8ea9c9a`) closed issue #4: block allocator and
  block table. PR #40 (squash commit `2c087c9`) closed issue #5: KV pool and reference paged
  attention, with the GQA fix. This close-out PR (`Refs #4, #5`) rewrites this file and sets S03
  to done in `docs/progress.yml`.
- `main` passes 478 tests with `make check`; `make test-mps` runs 16 MPS tests, all passed.
- The GQA regression was proven: with the fix reverted to `key.shape[2]`, 13 of the 16 selected
  attention tests fail with a matmul shape error. The 3 that pass are the group size 1 cases,
  where the wrong axis gives the same answer.
- The repo is public: https://github.com/sourav-dhar/nanoserve. `main` holds the toolchain
  (`pyproject.toml`, `uv.lock`, `Makefile`), CI and gitleaks workflows, issue and PR templates,
  `LICENSE`, `NOTICE`, `SPEC.md`, `FACTS.md`, `STYLE.md`, the design and plans under
  `docs/superpowers/`, the README framework (`scripts/readme_sync.py`, `docs/progress.yml`,
  `docs/assets/hero-{dark,light}.svg`), and now `nanoserve/config.py`, `nanoserve/utils/`,
  `nanoserve/tokenizer.py`, `nanoserve/kv/`, `nanoserve/attention/`, and `scripts/env_report.py`.
- Branch protection on `main`: required checks `lint`, `test`, `readme`, `gitleaks`; a pull
  request is required; linear history; 0 required approvals; `strict: true` (a branch must be up
  to date with `main` before merging); admins are not enforced, so the owner can bypass protection
  (pull requests stay the norm). Squash-only merges and delete-on-merge are on.
- The repo description (changed by the owner): "A PyTorch LLM serving engine: paged KV cache,
  continuous batching, streaming. Benchmarks against vLLM are planned."
- 33 issues (#1 to #33) exist in four milestones: v0.1-baseline 18, v0.2-fast 8, v0.3-production 1,
  v1.0-companion 6.

## Design row to GitHub issue

Use ISSUE numbers, not design row numbers, in branch names (`feat/<issue#>-<slug>`) and in
`Closes #<issue>`. The two are off by one.

| Design section 7 row | GitHub issue |
|---|---|
| #N for N = 0 to 17 (bootstrap is #0, baseline results is #17) | #N+1 (#1 to #18) |
| #18 (website) | moved to v1.0-companion as `[S22]`, issue #28 |

Later milestones have no design row number:

- v0.2-fast: S13 is split into #19 (profile first) and #20 (tensorized batch prep); S14 #21;
  S15 #22; S16 #23; S17 #24; S18 #25; S19 #26.
- v0.3-production: #27 covers S20 and S21 (`[S20-S21]`); PRs for either session say "Part of #27".
- v1.0-companion: S22 #28, S23 #29, S24 #30, S25 #31, S26 #32, S27 #33.

## Decisions

Carried over from S01:

- The commit trailer is `Co-Authored-By: Claude <noreply@anthropic.com>`.
- Four milestones (design section 13 confirmed v1.0-companion).
- gitleaks runs as a pinned CLI over the full history with `.gitleaks.toml` (default rules plus
  Kaggle and Modal tokens); `GITLEAKS_VERSION` and `GITLEAKS_SHA256` are bumped together by hand.
  `make secrets` runs the same scan locally. `make check` is the local gate (lint, test, README
  check).
- `requirements.txt` (listed in design section 7 #0 and SPEC Part A) is replaced by
  `pyproject.toml` plus `uv.lock`.
- The package version lives only in `nanoserve/__init__.py` (hatch dynamic version);
  `[tool.uv] cache-keys` makes `uv sync` rebuild the editable install when it changes.
- Hero files are `hero-dark.svg` and `hero-light.svg`. Triton and vLLM badges carry no logo because
  simple-icons has no slug for them.
- The README results section shows only "measure with the harness" rows until S09 extends
  `render_results` in `scripts/readme_sync.py`. `bench/results/*.json` is committed (not ignored).

Rulings from the S02 plan (R1 to R10):

- R1 dtype: on CUDA the default is BF16 only when the GPU supports it natively
  (`torch.cuda.is_bf16_supported(including_emulation=False)`), else FP32. FP16 is never chosen
  silently; the caller opts in. MPS uses BF16 when a probe matmul succeeds, else FP32; CPU is FP32.
- R2: an explicitly requested device that is not available raises `ValueError`; unknown strings
  (including `"cuda:0"`) raise too.
- R3: `preemption_mode="swap"` is rejected at construction.
- R4: `attention_backend="triton"` needs the resolved device to be `cuda`.
- R5: `log_step` logs at DEBUG, and `log_json` skips serialization when its level is off.
- R6: `add_token(token_id, finished=False)` flushes in the same call when `finished=True`; the last
  5 prompt tokens seed the detokenizer window.
- R7: `env_report` prints credentials as `set` or `not set` only, never a value or length; the
  bandwidth table keeps the `FACTS.md` §3 rows only.
- R8: `tokenizers` is in the `dev` extra.
- R9: Part B is cut from `main` after the Part A PR merges, because both PRs edit the S02 entry in
  `docs/progress.yml` and the README, and branch protection is strict. In practice PR #37's branch
  was cut from `main` early, while #36 was open (not stacked on it); `main` was merged into it
  after #36 merged; and `progress.yml` and the README were edited only after that merge. That
  ordering is why there was no conflict. Two branches cut together that both edit the same
  `progress.yml` entry would conflict.
- R10: `EngineConfig.from_env` also reads `NANOSERVE_DEVICE`.

Decisions made during the S02 session:

- `match_bandwidth` matches only a whole pinned device name. The `PINNED_BANDWIDTH_GBPS` keys
  (`A100-SXM4-40GB`, `H100 80GB HBM3`, `RTX 4090`) are the spellings `torch.cuda.get_device_name()`
  reports (minus a leading `NVIDIA ` and `GeForce `), not `FACTS.md` §3's wording; the values are
  the §3 figures. The match is case-insensitive and collapses whitespace. A name containing `mig`
  or `laptop` returns None, and so do the RTX 4090 D, other sibling SKUs, and an A100 80GB name;
  those need `--bandwidth-gbps`. `FACTS.md` §0 outranked the plan's substring key, and the plan
  file was updated to match.
- The roofline output carries `bandwidth_source` (`FACTS.md section 3` or `--bandwidth-gbps`).
- `RequestTiming.arrival` reads the clock through the module at call time (`lambda: now()`), so a
  patched `timing.now` takes effect. This deliberately differs from the reference.
- Integer config fields accept `numbers.Integral` but never `bool`.
- The `SamplingParams.seed` and `EngineConfig.seed` range is -2**63 to 2**64-1, what
  `torch.Generator.manual_seed` accepts. Torch takes the seed modulo 2**64, so every negative seed
  `s` gives the same generator state as `s + 2**64` (checked with a probe on `-1`, `-5`, `-12345`,
  and `-2**63`). `top_k` is
  bounded by int64 max; `stop_token_ids` entries by 0 to 2**63-1.
- `EngineConfig` is mutable on purpose: `num_kv_blocks` and `max_model_len` are filled at load
  time. Validation runs only at construction, so whoever fills those fields later must check
  `>= 1` themselves (for `num_kv_blocks`, S03 now covers the clamp inside
  `compute_num_kv_blocks`; see R5 below and the S07 to-do). `dtype` stays typed
  `torch.dtype | None`; after construction it is never None (the docstring says so). No type
  checker is configured.
- An empty or unset `NANOSERVE_LOG_LEVEL` means INFO (the stale `.env.example` comment that said
  otherwise was fixed in S02). `.env.example` documents that `.env` is not
  auto-loaded; use `uv run --env-file .env`.
- PR #37 was brought up to date by merging `main` into the branch (the session's permission check
  declined a force push; branch protection blocks force pushes only on `main`); the squash
  flattened it.

Rulings from the S03 plan (R1 to R9), as they landed in the code:

- R1 ids, positions, counts, and layers are validated. A block id, token position, token count,
  or layer outside its range raises `ValueError`, never `IndexError` and never a wrap-around
  from a negative index. "Integer" follows S02: `numbers.Integral`, so numpy integers pass and
  are returned as plain `int`; bool and other types are rejected. `_check_count` (a non-negative
  integer) lives in `nanoserve/kv/block_allocator.py` and is imported by `block_table.py` and
  `cache.py`. `BlockAllocator.can_allocate` validates its argument with it (the PR #39 review
  asked for this).
- R2 no `assert` for caller errors: `incref` on a free block and a double free raise
  `RuntimeError`.
- R3 `BlockTable.allocate_for` is atomic. It compares the blocks it needs with
  `allocator.num_free_blocks` (it does not go through `can_allocate`) and raises
  `OutOfBlocksError` before it changes the table or the allocator.
- R4 `fork` has no copy-on-write yet. `fork(allocator=None)` shares blocks through
  `self.allocator`; any other allocator raises `ValueError`. Appending into a shared, partly
  filled last block raises `RuntimeError` for both tables, and appending after a full shared
  block is fine because the new block is private. "Shared" means reference count above 1, so the
  append works again once the sibling has freed.
- R5 `compute_num_kv_blocks` raises instead of clamping. It validates its inputs and raises
  `ValueError` when fewer than one block fits, so a returned value is always at least 1.
- R6 GQA fix: `paged_attention_reference` reads `num_kv_heads = key.shape[1]`, where the reference
  read `key.shape[2]` (`head_dim`). The query head count must be a multiple of the KV head count.
- R7 validation runs before the pool write, and it reads tensor metadata and Python values only,
  so no check forces a device sync. `KVCache.write` compares full devices (`tensor.device`);
  `_validate` in attention compares device type. A rejected call leaves the pool unchanged only
  for the failures those checks cover (see the slot-values risk below).
- R8 slot values are not bounds-checked in `KVCache.write`, `KVCache.gather`, or attention,
  because a check would force a device sync on every layer of every step. Callers build slots
  from a `BlockTable`, which keeps them in range. The docstrings say so.
- R9 every attention test case uses `head_dim != num_kv_heads`, and the multi-query case uses
  `head_dim = 4`, so the old `shape[2]` bug cannot pass by coincidence. `HEAD_CASES` has an
  import-time `assert` that group sizes 2 and 8 stay present, which replaced a plan test over a
  constant.

Decisions made during the S03 session:

- Sourav's 2026-12-04 instruction: S03's reviewers ran on Opus at high effort, not extra-high.
  This overrides the roadmap's extra-high default for S03 only. Later sessions use the roadmap
  default unless Sourav says otherwise.
- The ordering from S02 was used again: Part A (#39) merged before Part B (#40) was cut, and both
  edited the S03 entry in `docs/progress.yml` sequentially, so there was no conflict.
- Each PR carries an independent review comment headed "Automated review (Claude Opus)" (one on
  #39, one on #40). Neither found a blocking issue. Findings were fixed in later commits inside
  each PR.
- PR #39 findings fixed: a test that fills the pool exactly (an off-by-one in the exhaustion check
  had passed every test); `can_allocate` validates its argument; docstrings no longer claim
  copy-on-write or a scheduler that does not exist yet; three small test gaps (`slots_for_range(6,
  6)`, `allocate_for(0)` on a shared tail, appending after the sibling frees); and a docstring
  note that `blocks_needed_to_add` does not count a shared partial tail.
- PR #40 findings fixed: `_validate` now checks `query` and `context_slots` device type,
  `context_slots` dtype, integer `query_lens`, and a floating-point `query`, before the write; a
  multi-layer test (an attention that ignored its `layer` argument had passed); a float16 test with
  large scores (a softmax run in half precision had passed); zero-head inputs raise `ValueError`;
  `KVCache.write` compares full devices; docstrings no longer claim callers that do not exist yet;
  `compute_num_kv_blocks` converts the utilization with `float()` before multiplying.
- Parked, not fixed (see the to-dos below): the shared `_is_int` helper, an
  `AttentionMetadata.from_context_slots` constructor, a copy-on-write predicate, and the device
  type versus full device comparison in attention.

## Interfaces now frozen for S04 to S09

Config (`nanoserve/config.py`), frozen in S02:

- `DEVICES: tuple[str, ...] = ("cuda", "mps", "cpu")`, in auto-select order.
- `resolve_device(preferred: str | None) -> str`.
- `default_dtype(device: str) -> torch.dtype`.
- `EngineConfig` dataclass: `model`, `model_dir`, `dtype`, `device`, `seed`, `block_size`,
  `max_num_seqs`, `max_num_batched_tokens`, `max_model_len`, `gpu_memory_utilization`,
  `num_kv_blocks`, `enable_preemption`, `preemption_mode`, `attention_backend`;
  `EngineConfig.from_env(**overrides)`.
- `SamplingParams` dataclass: `max_tokens`, `temperature`, `top_k`, `top_p`, `stop`,
  `stop_token_ids`, `ignore_eos`, `seed`; property `is_greedy`.

Utils (`nanoserve/utils`, all exported in `__all__` together with `now`):

- `get_logger(name: str = "nanoserve") -> logging.Logger`.
- `log_json(logger, event: str, *, level: int = logging.INFO, **fields) -> None`.
- `log_step(logger, **fields) -> None` (DEBUG).
- `ENV_STAMP_KEYS: tuple[str, ...]` and `env_stamp() -> dict[str, Any]` (exactly those keys).
- `StepTimer` (context manager with `.elapsed`) and `RequestTiming` (`arrival`, `first_token`,
  `token_times`, `finish`; `record_token`, `record_finish`; `ttft`, `itls`, `num_output_tokens`,
  `latency`).

Tokenizer (`nanoserve/tokenizer.py`):

- `Tokenizer(model_id_or_path, trust_remote_code=False)` with `hf`, `eos_token_id`,
  `pad_token_id`, `encode`, `apply_chat_template` (returns `list[int]`), `decode`.
- `Tokenizer.new_detokenizer(prompt_token_ids) -> IncrementalDetokenizer`.
- `IncrementalDetokenizer(hf_tokenizer, prompt_token_ids)` with `add_token(token_id,
  finished=False) -> str`, `flush() -> str`, and property `finished`. `add_token` after finishing
  raises `RuntimeError`.
- `PROMPT_CONTEXT_TOKENS = 5`.

KV cache (`nanoserve.kv`, exports `BlockAllocator`, `BlockTable`, `KVCache`, `OutOfBlocksError`,
`compute_num_kv_blocks`), frozen in S03:

- `class OutOfBlocksError(RuntimeError)`: the pool is exhausted. It is a normal condition under
  load.
- `BlockAllocator(num_blocks: int)`; `num_blocks` must be a positive integer, else `ValueError`.
  - Properties `num_blocks`, `num_free_blocks`, `num_used_blocks`.
  - `allocate() -> int`: FIFO free list, so a fresh allocator yields 0, 1, 2, and a freed block
    goes to the back of the line; the reference count becomes 1; raises `OutOfBlocksError`.
  - `incref(block_id: int) -> None` (`RuntimeError` on a free block), `free(block_id: int) ->
    None` (drops one reference, frees at zero, `RuntimeError` on a double free),
    `ref_count(block_id: int) -> int`, `can_allocate(num_blocks: int) -> bool` (`ValueError` for a
    negative or non-integer count).
  - `incref`, `free`, and `ref_count` raise `ValueError` for an id that is not an integer in
    `[0, num_blocks)`.
- `BlockTable(allocator: BlockAllocator, block_size: int)`; `block_size` must be a positive
  integer. Attributes `allocator`, `block_size`, `blocks: list[int]`, `num_tokens: int`; property
  `num_blocks`.
  - `blocks_needed_to_add(num_new_tokens: int) -> int`: new blocks only. It does not count a
    shared partial tail (see the S18 to-do).
  - `allocate_for(num_new_tokens: int) -> None`: atomic; `OutOfBlocksError` when the pool cannot
    supply every block; `RuntimeError` when the new tokens would be written into a shared,
    partly filled last block (copy-on-write is not implemented, S18).
  - `slot_for_position(position: int) -> int` and `slots_for_range(start: int, end: int) ->
    list[int]`: flat slots, `block_id * block_size + offset`; `ValueError` outside
    `[0, num_tokens)` (the range form needs `0 <= start <= end <= num_tokens`).
  - `fork(allocator: BlockAllocator | None = None) -> BlockTable`: the child shares every block
    and each gains one reference; a different allocator raises `ValueError`.
  - `free() -> None`: releases every block; a second call does nothing.
- `KVCache(num_layers: int, num_blocks: int, block_size: int, num_kv_heads: int, head_dim: int,
  dtype: torch.dtype, device: str)`. The sizes must be positive integers and `dtype` a
  floating-point dtype, else `ValueError`. Attributes `k_cache` and `v_cache` (lists of one
  `(num_blocks * block_size, num_kv_heads, head_dim)` tensor per layer, zero-filled) and the
  constructor arguments; property `num_slots` (`num_blocks * block_size`).
  - `bytes_per_token() -> int`: `2 * num_layers * num_kv_heads * head_dim * element_size`, with
    the element size read from the pool.
  - `write(layer: int, slot_mapping: torch.Tensor, key: torch.Tensor, value: torch.Tensor) ->
    None`: `slot_mapping` is 1-D int64; `key` and `value` are `(len(slot_mapping), num_kv_heads,
    head_dim)` in the pool's dtype and on the pool's device. Layer, shapes, dtypes, and devices
    are checked before the first copy (`ValueError`); slot values are not (R8).
  - `gather(layer: int, slot_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`: keys
    and values, each `(len(slot_indices), num_kv_heads, head_dim)`; `slot_indices` must be 1-D;
    slot values are not checked.
- `compute_num_kv_blocks(free_bytes: int, gpu_memory_utilization: float, bytes_per_token: int,
  block_size: int) -> int`: `int(free_bytes * gpu_memory_utilization) // (bytes_per_token *
  block_size)`. `ValueError` for `free_bytes < 0`, a utilization outside `(0, 1]` (NaN and bool
  included), a non-positive `bytes_per_token` or `block_size`, and when fewer than one block fits.

Attention (`nanoserve.attention`, exports `AttentionMetadata` and `paged_attention_reference`),
frozen in S03:

- `AttentionMetadata(slot_mapping: torch.Tensor, query_lens: list[int], context_slots:
  list[torch.Tensor])`, a dataclass with property `num_seqs`. `slot_mapping` is `(num_tokens,)`
  int64; `context_slots[i]` is a 1-D int64 tensor of the physical slots of sequence `i`'s whole
  live context, including the tokens written this step. The invariant: sequence `i`'s new tokens
  are the last `query_lens[i]` entries of `context_slots[i]`, and `slot_mapping` is the
  concatenation of those entries in sequence order. It is not checked, because comparing slot
  values would force a device sync on every layer.
- `paged_attention_reference(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
  kv_cache: KVCache, layer: int, meta: AttentionMetadata, scale: float) -> torch.Tensor`.
  `query` is `(num_tokens, num_query_heads, head_dim)`; `key` and `value` are `(num_tokens,
  num_kv_heads, head_dim)` in the cache's dtype. It writes this step's K/V into the pool, gathers
  each sequence's context, expands KV heads by `repeat_interleave`, and runs a causal softmax in
  float32. Query row `j` of a sequence sits at absolute position `s_len - q_len + j`. The output is
  `(num_tokens, num_query_heads, head_dim)` in the dtype of `query`.
  - Validation (`ValueError`, before any write): 3-D tensors; matching `key` and `value` shapes
    and token counts; `head_dim` and `num_kv_heads` equal to the cache's; query heads a multiple of
    KV heads and at least 1; floating-point `query`; K/V dtype equal to the cache dtype; `query`
    and `context_slots` on the pool's device type; `context_slots` int64 and 1-D; integer
    `query_lens` with each at least 1 and at most its context length; a non-empty batch;
    `sum(query_lens)` equal to the token count; `slot_mapping` of shape `(num_tokens,)`; a layer in
    range.

Scripts and test helpers:

- `scripts/env_report.py`: `PINNED_BANDWIDTH_GBPS`, `match_bandwidth(gpu_name) -> int | None`,
  `roofline(weight_gb, bandwidth_gbps, bandwidth_source) -> dict`, `credential_status`,
  `main(argv)`.
- `tests/tiny_tokenizer.py`: `CHAT_TEMPLATE`, `build_tiny_tokenizer(path)`,
  `build_metaspace_tokenizer()`, `build_cleanup_tokenizer(path)`,
  `build_bytefallback_tokenizer()`; S07 and S08 may reuse them for CPU tests in CI.
- `tests/paged_helpers.py` (S04 and S07 may reuse it): `HEAD_CASES` (`(num_query_heads,
  num_kv_heads, head_dim)` tuples with group sizes 1, 2, and 8) and `HEAD_CASE_IDS`; the `Batch`
  dataclass; `build_batch(specs, *, hq, hkv, d, dtype, device, block_size=4, interleave=True,
  seed=0, num_layers=1, layer=0, magnitude=1.0) -> Batch`, where `specs` is a list of `(ctx_len,
  q_len)` pairs and the blocks come from real block tables over a scrambled free list; and
  `dense_oracle(batch) -> torch.Tensor`, dense causal attention that never touches the pool.

## Known risks and to-dos

1. Linux CI installs CPU torch (`uv.lock` resolves `+cpu` there). GPU hosts (Kaggle T4, Modal)
   would also receive CPU-only torch from the lock, and tests marked `cuda` would skip silently.
   S10 and S11 must add a GPU extra or conflicts group, or install the host's CUDA torch, and
   should consider an environment flag that turns a cuda skip into a failure. A GPU host also
   needs the `dev` extra to run the tests, because `pytest` and `pytest-asyncio` live there (CI uses
   `uv sync --locked --extra dev`); `tokenizers` comes with `transformers` regardless, and the
   `dev` extra lists it too.
2. `vllm` is not in the lock. Linux and macOS resolve the same torch (2.15.0, `+cpu` on Linux),
   numpy, transformers, and fastapi. S11 must install the pinned vLLM inside its own Modal image,
   or as an extra behind `[tool.uv] conflicts` with its own CUDA torch index.
3. A command-line `-m` replaces the `-m 'not parity'` in pytest `addopts`, so every command must
   spell out `not parity` itself (the Makefile targets and CI do).
4. Issue-body polish is deferred to each session's plan: #20 lacks the GPU logit-tolerance gate;
   #25 lacks "golden ids unchanged"; the S10 `scripts/kaggle_run.py` has no issue line; #6 should
   mention `ModelConfig.eos_token_ids`; #17 and #18 both mention the v0.1.0 tag; #26 should cite
   design section 12 (not section 3) for the compute policy.
5. Author identity: every commit carries the owner's personal (non-noreply) git email, and
   already-pushed commits stay reachable. The owner chose to leave it as is, and the local git
   author identity stays the same.
6. A PR's own `.gitleaks.toml` is used to scan that PR, so a PR could weaken its own scan. Review
   any `.gitleaks.toml` change by eye.
7. The four gitleaks rule tests are skipped in CI (the `test` job has no gitleaks binary). They run
   locally through `make test` and `make check` when gitleaks is installed.
8. S11 to-do: once measured A100 results exist, update the repo description from "Benchmarks
   against vLLM are planned" to wording that states the measured result.
9. Slot values are not bounds-checked in `KVCache.write`, `KVCache.gather`, or attention (R8). An
   out-of-range slot can fail during the copy and leave the pool partly written. Callers must
   build slots from a `BlockTable`.
10. `_is_int` is duplicated in `nanoserve/config.py` and `nanoserve/kv/block_allocator.py`, and
    the kv and attention packages import it across modules as a private name. Consolidate it
    (for example one public helper in `nanoserve/utils`) when next touching config.
11. Multi-GPU: attention's `_validate` compares device type, not the full device, so on a
    multi-GPU host a wrong-index device fails after the write. Multi-GPU is a design non-goal;
    this is noted only.

New to-dos from S02, by session:

1. S05, and every later text comparison (the S04 and S05 parity gates compare logits; text
   comparisons first appear in S07 golden tests and S08 server tests): do not assume streamed text
   equals `decode(output_ids)`.
   - For a Metaspace-style tokenizer the stream equals
     `decode(prompt_tail + output) - decode(prompt_tail)`, and the first output token keeps its
     leading space only if the prompt tail decodes to non-empty text (a tail of only special tokens
     is skipped, so the space is still dropped).
   - That equality holds for byte-level BPE (Qwen3). It does not hold for a ByteFallback decoder
     (Gemma 3): the stream and the one-shot decode can differ on invalid byte runs.
2. S06 (sampler, scheduler): torch takes a seed modulo 2**64, so every negative seed `s` is the
   same seed as `s + 2**64` (for example -1 and 2**64-1); do not special-case only -1.
   `stop_token_ids` entries are bounded 0 to 2**63-1 and are not checked against the vocab size.
3. S07 (engine):
   - Call `log_step` for the per-step log. If its arguments force a device sync (for example
     `.item()`), guard the call with `logger.isEnabledFor(logging.DEBUG)`.
   - Pass `finished=True`, or call `flush()`, on every finish path: EOS, stop token id, and
     `max_tokens`.
   - Where a stop-string match needs emitted text and held text told apart, use the two-call form:
     `add_token(t)`, then `flush()`.
   - Build the non-streaming response text from the concatenated deltas, so both API paths agree.
     With a ByteFallback decoder such as Gemma 3, a one-shot decode can differ from the stream:
     the stream can repeat already-emitted bytes as U+FFFD, and can keep valid text that the
     one-shot decode turns into U+FFFD.
   - The detokenizer window advances only when text becomes stable, so garbage or out-of-vocabulary
     streams cost quadratic time. Advancing only `read` would not bound it, and advancing `prefix`
     onto a skipped special token re-breaks Metaspace leading-space handling. Lone continuation
     bytes or a literal U+FFFD need a cap on the held window instead.
   - A token-id prompt that ends mid-glyph merges with the first output bytes. This is reachable
     from the engine API (the reference `add_request(..., prompt_token_ids=...)` takes token ids)
     as well as from a server path such as `/v1/completions` if it accepts token ids.
   - `log_json` and `log_step` reserve the keyword names `level`, `event`, and `logger`; do not
     use them as field names.
4. S08 (server): a tokenizer without a chat template makes `apply_chat_template` raise
   transformers' `ValueError`; map it to HTTP 400.
5. S09 (bench): add a `git_commit` key to the env stamp (from `git rev-parse HEAD`) before the
   results-JSON schema is fixed, because the S19 chart has one point per merged commit. This
   changes `ENV_STAMP_KEYS` on purpose, so the "exactly those keys" line above is amended there.
   `git rev-parse HEAD` returns None outside a checkout, and Modal or Kaggle images built from
   copied sources usually have no `.git`, so the runner should pass the commit in (for example
   through an environment variable set from the host's checkout).
6. S10 (CUDA, Kaggle): pass `dtype=torch.float16` explicitly on the T4. Add a `@pytest.mark.cuda`
   twin of `test_import_without_triton` that asserts `torch.cuda.is_initialized()` stays False
   after importing `nanoserve`; the Kaggle run (`-m cuda`) deselects the unmarked test, so
   nothing checks it on a GPU host otherwise.
7. S11: compare the string `torch.cuda.get_device_name` reports on Modal with the
   `PINNED_BANDWIDTH_GBPS` keys (a whole-name match, not `FACTS.md` §3's wording). If Modal
   provides the A100 80GB part, its name returns None by design and the run needs
   `--bandwidth-gbps`.
8. S17: building an `EngineConfig` or calling `env_stamp` initializes CUDA in the calling process
   (see the `nanoserve/config.py` module docstring), which matters when the engine core moves
   into its own process: build them in the process that owns the device.

New to-dos from S03, by session:

1. S06 (scheduler): pre-check with `BlockTable.blocks_needed_to_add` against
   `allocator.num_free_blocks`, or catch `OutOfBlocksError`. `OutOfBlocksError` subclasses
   `RuntimeError`, as do the copy-on-write error and the double-free error, so catch it by its own
   type; a bare `except RuntimeError` would also swallow those two bugs.
2. S07 (engine), sizing: take `EngineConfig.num_kv_blocks` from `compute_num_kv_blocks`, which
   never returns below 1 (it raises `ValueError` when not even one block fits), or check `>= 1`
   yourself, because `EngineConfig` validates only at construction. This replaces the S02
   handoff to-do on this point: the function now handles the clamp, and S07 still has to assign
   its result rather than a hand-computed number.
3. S07 (engine), metadata: build `AttentionMetadata` so that `slot_mapping` equals the
   concatenation of the last `query_lens[i]` entries of each `context_slots[i]`, with int64
   tensors on the model device. Nothing checks this, and a mismatch makes attention run over
   stale or zero K/V without an error. Consider a constructor that derives `slot_mapping` from
   `context_slots` and `query_lens` (the PR #40 review suggested
   `AttentionMetadata.from_context_slots`; it is parked as S07 work). `tests/paged_helpers.py`
   already derives it that way.
4. S18 (copy-on-write): `BlockTable.fork` shares blocks without copy-on-write, and
   `blocks_needed_to_add` does not count a shared partial tail. S18 must add the copy block to
   that count and likely a predicate such as `needs_copy_on_write(num_new_tokens)`, and must
   replace the `RuntimeError` in `allocate_for`.

## Next session

S04: loader, layers, Qwen3 forward, and Hugging Face parity (design row #5 = issue #6), so its
branch is `feat/6-<slug>`. The roadmap row lists `nanoserve/model/{__init__,loader,layers,qwen3}.py`,
`scripts/download_model.py`, `tests/test_parity.py`, and `tests/tiny_model.py`; the acceptance
criteria on issue #6 are Qwen3 first-token logits matching Hugging Face in FP32 on MPS and CPU,
and a tiny random Qwen3 for CI. The roadmap's cross-session interfaces also add
`ModelConfig.eos_token_ids: list[int]` in S04, which issue #6 does not mention yet (see risk 4).
First read this file, the S04 roadmap row, and the design sections it cites; write the S04 plan
first with `superpowers:writing-plans`; branch from `main`. Every pytest command spells out
`not parity`. The S04 parity gate itself uses the `parity` marker, and the HF parity tests are
deselected by default, so the S04 plan must say how and where they are run (a command line `-m`
replaces the default, so it names the marker itself). Each PR updates `docs/progress.yml` first,
then runs `uv run python scripts/readme_sync.py`, then commits (a stale README fails the `readme`
check). The model objects will call
`paged_attention_reference(query, key, value, kv_cache, layer, meta, scale)` with `key` and
`value` shaped `(tokens, num_kv_heads, head_dim)`.
