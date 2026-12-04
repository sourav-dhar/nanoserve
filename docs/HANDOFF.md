# Handoff

State as of 2026-12-04: S01, S02, S03, and S04 are done and merged. Next is S05.

## State

- S01 merged as PR #34 (squash commit `1f1541c`, closed issue #1) and its close-out PR #35
  (`Refs #1`).
- S02 merged as two PRs. PR #36 (squash commit `1ab3d5a`) closed issue #2: config, utils, env
  report. PR #37 (squash commit `38082a5`) closed issue #3: tokenizer and incremental
  detokenizer. Its close-out PR #38 (`Refs #2, #3`) rewrote this file and set S02 to done in
  `docs/progress.yml`.
- S03 merged as two PRs. PR #39 (squash commit `8ea9c9a`) closed issue #4: block allocator and
  block table. PR #40 (squash commit `2c087c9`) closed issue #5: KV pool and reference paged
  attention, with the GQA fix. Its close-out PR #41 (`Refs #4, #5`) rewrote this file and set S03
  to done in `docs/progress.yml`.
- S04 merged as PR #42 (squash commit `36c3e1a`) and closed issue #6: the Qwen3 loader, the layer
  functions, the forward over the paged KV cache, and Hugging Face parity on the real
  Qwen3-0.6B. This close-out PR (`Refs #6`) rewrites this file and sets S04 to done in
  `docs/progress.yml`.
- Test counts on `main` at `36c3e1a`, run for this PR:
  - `make check` passes with 649 tests (`uv run pytest -m "not mps and not cuda and not parity"`:
    649 passed, 64 deselected), plus lint, format, and the README check.
  - `uv run pytest -m "mps and not parity" -rs`: 56 passed, 657 deselected, no skips.
  - `make test-parity` (needs the downloaded weights): 8 passed, no skips. The 64 deselected tests
    in the first line are these 56 and 8.
- The S03 GQA regression was proven: with the fix reverted to `key.shape[2]`, 13 of the 16
  selected attention tests fail with a matmul shape error. The 3 that pass are the group size 1
  cases, where the wrong axis gives the same answer.
- The measured differences against Hugging Face (FP32, max absolute difference over the full
  vocabulary), from the PR #42 body and the comments in `tests/test_parity.py`. On the real
  Qwen3-0.6B, HF runs on the same device as our model. The logit range is about 18 to 34
  depending on the prompt.

  | Case | CPU measured | MPS measured | Tolerance (CPU / MPS) |
  |---|---|---|---|
  | first token, "The capital of France is" (5 tokens) | 2.77e-5 | 1.21e-5 | 3e-4 / 2e-4 |
  | first token, "Hello" (1 token) | 0 | 0 | `torch.equal` |
  | first token, 75-token paragraph | 2.38e-5 | 3.34e-5 | 3e-4 / 4e-4 |
  | prefill and 5 greedy decode steps, "The capital of France is" | 4.72e-5 | 4.82e-5 | 5e-4 / 5e-4 |

  Each tolerance is the smallest one-digit number at least 10 times the measurement (plan rule
  R11), and a measured 0 is asserted with `torch.equal`. The tiny-model tolerances are in the
  comment next to each constant in `tests/test_qwen3.py` and `tests/test_layers.py`. The fix wave
  re-measured them after the tiny `rms_norm_eps` changed, so the PR body's tiny-model table is
  out of date and the test comments are the record. The layer functions against HF are exactly 0
  on CPU. On MPS the worst case is RoPE at position 30000 with theta 10000 (measured 2.4e-4 for
  the cache and 4.7e-4 for the rotation). The CPU full-model difference is not exactly 0, except
  for the 1-token case, because our paged attention takes a different softmax path.
- Mutants checked (each applied alone, seen failing, then reverted):
  - On the real model: theta hard-coded to 10000.0 and QK-Norm dropped. The first-token tests
    failed on CPU and MPS by 2.256 and 2.780 (theta; "France" and the paragraph) and by 19.54 and
    21.15 (no QK-Norm), against tolerances of 3e-4 to 4e-4. The single-token prompt passes both
    mutants: with one token, position 0 has zero rotation and the softmax over one key is 1, so
    attention ignores q and k. The 5- and 75-token prompts carry that signal.
  - On the tiny model: no QK-Norm, layer 0 weights in every layer, positions ignored, theta
    hard-coded to 10000, K viewed with the query head count, no final norm, an untied model that
    falls back to the embeddings, a different `lm_head` ignored on a tied checkpoint,
    `num_kv_heads` returning the group size, and the cache check moved after the layer loop. Each
    failed at least one test; the PR #42 body lists the tests and the sizes. The positions mutant
    is invisible to prefill-only tests and is caught only by the chunked and mixed-batch tests.
  - On the layers: the RMSNorm weight multiplied before the dtype cast (fails the BF16 test only),
    swapped `_rotate_half` halves, and theta hard-coded in `build_rope_cache`.
  - On the loader: theta read from one location only, a theta default, eos ids from `config.json`
    only, and any rope scaling accepted.
- The repo is public: https://github.com/sourav-dhar/nanoserve. `main` holds the toolchain
  (`pyproject.toml`, `uv.lock`, `Makefile`), CI and gitleaks workflows, issue and PR templates,
  `LICENSE`, `NOTICE`, `SPEC.md`, `FACTS.md`, `STYLE.md`, the design and plans under
  `docs/superpowers/`, the README framework (`scripts/readme_sync.py`, `docs/progress.yml`,
  `docs/assets/hero-{dark,light}.svg`), `nanoserve/config.py`, `nanoserve/utils/`,
  `nanoserve/tokenizer.py`, `nanoserve/kv/`, `nanoserve/attention/`, `scripts/env_report.py`, and
  now `nanoserve/model/` (`__init__.py`, `loader.py`, `layers.py`, `qwen3.py`),
  `scripts/download_model.py`, `tests/tiny_model.py`, `tests/model_helpers.py`, and
  `tests/test_{tiny_model,loader,layers,qwen3,parity}.py`. The real weights live in `./models/`,
  which is gitignored; `.env` is gitignored too.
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

Rulings from the S04 plan (R1 to R14), as they landed in the code:

- R1 config form (`nanoserve/model/loader.py`, `load_config`). The required keys are
  `model_type`, `vocab_size`, `hidden_size`, `num_hidden_layers`, `num_attention_heads`,
  `num_key_value_heads`, `head_dim`, `intermediate_size`, `max_position_embeddings`, and a
  `rope_theta`; the first eight sizes must be positive integers (`bool` rejected), because HF
  would silently default several of them. `rms_norm_eps` defaults to 1e-6 and
  `tie_word_embeddings` to false.
  - `rope_theta` is read from three places: the top level (where Qwen3-0.6B publishes it),
    `rope_parameters` (where transformers 5 writes it), and `rope_scaling`. HF 5.22.2 treats
    `rope_scaling` as the legacy alias of `rope_parameters`: a non-empty `rope_scaling` replaces
    `rope_parameters` wholesale, and its theta wins over the top-level one. This was the PR
    review's Important finding, fixed with a test. Every place that holds a theta must agree
    (else `ValueError` naming the places), none at all raises naming all three, and a theta that
    is not a positive finite int or float (bool, `inf`, a huge int) raises. An int such as the
    published `1000000` loads as a float.
  - `rope_scaling` and `rope_parameters` both non-empty raises, because HF would discard one.
    Any `rope_type` or `type` other than `default` raises, and so does any dict-valued entry
    inside either object (nested per-layer rope parameters, which Gemma 3 uses; see the S05
    to-do). The scaling check runs before the theta read, so yarn without a theta reports the
    scaling.
  - `attention_bias: true`, a `hidden_act` other than `silu`, `use_sliding_window: true`, a
    `layer_types` entry other than `full_attention`, and a `layer_types` length different from
    `num_hidden_layers` each raise a `ValueError` naming the field.
- R2 `rms_norm` follows HF's op order: normalize in float32, cast back to the input dtype, then
  multiply by the weight in the input dtype. The two orders agree in FP32 and differ in BF16,
  and the later tolerance gates compare against HF.
- R3 the LM head follows `tie_word_embeddings`, never the presence of a key. A tied checkpoint
  with no `lm_head.weight` uses the embedding matrix. A tied checkpoint with an `lm_head.weight`
  `torch.equal` to the embeddings is accepted and the copy is dropped from the model's dict (the
  real Qwen3-0.6B ships such a copy, 311 tensors in all); a different one raises `ValueError`
  (HF 5.22.2 would silently untie it, which S04 does not support). A tied copy of the wrong
  shape, dtype, or device type raises `ValueError` before the comparison. An untied checkpoint
  with no `lm_head.weight` raises (the reference fell back to the embeddings). The caller's dict
  is never changed: the model keeps a shallow copy.
- R4 `eos_token_ids` is `generation_config.json`'s ids first, then `config.json`'s, each an int
  or a list of ints (`null` counts as absent), without repeats, in order; empty when neither file
  names one. Entries must be non-negative integers (bool rejected).
- R5 `build_model` rejects an unsupported attention backend first, before any path is resolved
  (`_check_attention_backend`). It then resolves `device` and `dtype` through `resolve_device`
  and `default_dtype` (S02; the reference defaulted to CUDA and BF16), where an explicit dtype
  must be float32, float16, or bfloat16. It then locates the checkpoint, reads the config, and
  rejects an unknown `model_type` before reading any weight. For a Hub id the files may already
  be downloaded by then (see the parked minors).
- R6 `attention_backend="triton"` raises `NotImplementedError` naming S10; any other string but
  `"reference"` raises `ValueError`. `forward` keeps `block_tables` and `seq_lens` and ignores
  them on the reference backend.
- R7 `forward` validates before it writes anything, from tensor metadata and Python values only
  (no device sync). The pool's layer count must equal the model's exactly (too few and too many
  both raise), and so must its KV head count, `head_dim`, dtype, and device type. Position
  values and `slot_mapping` values are not checked, as in S03 R8, and `compute_logits` does not
  range-check `indices`.
- R8 the constructor checks the weight dict against the config: a missing key, a wrong shape, a
  wrong dtype, or a wrong device type raises `ValueError` listing up to the first 5 problems.
  Unexpected keys are ignored on purpose, as HF ignores them.
- R9 the parity tests fail with a setup error, not a skip, when the real weights are missing; the
  message prints the path looked at and the download command.
- R10 the tiny checkpoint is written by HF (`save_pretrained`) from a seeded init, then every
  matrix is re-drawn from N(0, 0.2^2) and every norm weight from 1 + 0.25 N(0, 1), because HF's
  default init makes the logits nearly flat. Its sizes all differ from each other, `head_dim`
  differs from `hidden_size // num_attention_heads`, its theta is 54321.0, and (after the PR
  review) its `rms_norm_eps` is 1e-5, so a hard-coded default fails.
- R11 every tolerance is measured: the observed maximum is in the comment next to it and the
  tolerance is the smallest one-digit number at least 10 times larger. A measured 0 is asserted
  with `torch.equal`. CPU and MPS have separate tolerances.
- R12 `huggingface-hub>=1.31.0` is a direct dependency (the loader and the script import it;
  `transformers==5.22.2` requires that floor), and the `transformers` floor rose from `>=4.56` to
  `>=5.22`, because the loader and tests depend on 5.x behavior. No locked version moved.
- R13 the parity fixture reads `MODEL_DIR` when set and non-empty, else `<repo root>/models`,
  and looks for `<that>/Qwen__Qwen3-0.6B`. `scripts/download_model.py` and
  `EngineConfig.from_env` use the same variable.
- R14 oracle device: in the tiny-model tests HF runs on the CPU in FP32, so an MPS result is
  checked against an oracle that did not run on MPS. In `tests/test_parity.py` HF runs on the
  same device as our model. The integer rule (`numbers.Integral`, bool rejected) is imported from
  `nanoserve.config._is_int` by the loader.

Decisions made during the S04 session:

- Sourav's instruction mid-session (2026-12-04): "going forward use opus high not extra high for
  reviews". It overrides the roadmap's and `~/.claude/CLAUDE.md`'s extra-high default for all
  later sessions, not only S04 (S03's note above covered S03 only). The S04 plan review had
  already started at extra-high; every later review ran on Opus at high effort.
- Sourav approved the 1.5 GB download of Qwen3-0.6B (ungated). It is saved under `./models/`,
  which is gitignored.
- The plan review (Opus) found 14 issues, all folded into the plan before any code. The most
  important: HF 5.22.2 does not ignore a tied checkpoint's differing `lm_head.weight` (the plan had
  it backwards, and the real checkpoint ships an equal copy); theta needed required-key,
  precedence, and distinctive-value rules; the BF16 RMSNorm test needed a non-unit weight to see
  the op order; and `TINY_DIMS` had a look-alike (group size 2 equal to the KV head count 2).
- Each of Tasks 1 to 5 had its own Opus task review. The SDD whole-branch review and the PR
  review were one review (a ruling: two passes would cost the same twice), posted on PR #42 as
  the comment "Automated review (Claude Opus)": 0 Critical, 1 Important, 8 Minor; all six of
  issue #6's acceptance criteria met.
  - Important, fixed with a test: a theta inside `rope_scaling` was ignored (R1).
  - Minor, fixed: nested per-layer rope dicts now raise (finding 2); the tiny `rms_norm_eps` is
    1e-5 (5); `assert_close` and `blocks_for` moved to `tests/model_helpers.py` (7, in part); long
    lines reflowed (8).
  - Minor, documented only: the docstrings now say weights are not read before the config check
    but a Hub id's files may already be downloaded (3); the `build_model` docstring notes the
    622 MB transient peak from a tied duplicate head (4); unexpected weight keys are ignored
    knowingly, with a comment (9).
  - Minor, skipped: consolidating the two `_is_int` helpers and the private cross-module imports
    (6). The two helpers differ in what they accept, so swapping is not a drive-by; see to-do 10.
  - The `device` fixture stays duplicated per test file, because importing it trips ruff F401 and
    F811 (the rest of finding 7).
- One cleanup wave over the deferred task-review minors ran before the PR was opened (glob
  escaping, a huge-int theta, `inf` theta, the backend check order, `input_ids` dtype, a tied head
  of the wrong device, and more), each with a test seen failing first. Then one PR-review fix wave
  and its scoped re-review (approved), with a follow-up commit `cf8816e` that re-measured the BF16
  comment and reworded `MODEL_DIR`.
- The Task 5 real-model mutants (theta 10000, no QK-Norm) failed by orders of magnitude. The
  single-token prompt cannot detect RoPE or QK-Norm errors (attention over one token ignores q
  and k), so the 5- and 75-token prompts carry the gate.
- Facts about the checkpoint and library: the real Qwen3-0.6B ships a `lm_head.weight` equal to
  the embeddings (311 tensors; checked by the reviewer). Its `config.json` has
  `eos_token_id` 151645 while `generation_config.json` has `[151645, 151643]`, so reading only
  `config.json` would miss 151643. transformers 5 writes `rope_parameters` where the published
  config has a top-level `rope_theta`.

## Interfaces now frozen for S05 to S09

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

Model (`nanoserve.model`, exports `ModelConfig`, `Qwen3ForCausalLM`, and `build_model`; the other
names below are imported from their submodules), frozen in S04. `nanoserve/model/loader.py`:

- `ModelConfig`, a dataclass: `model_type: str`, `vocab_size: int`, `hidden_size: int`,
  `num_hidden_layers: int`, `num_attention_heads: int`, `num_key_value_heads: int`,
  `head_dim: int`, `intermediate_size: int`, `rms_norm_eps: float`, `rope_theta: float`,
  `max_position_embeddings: int`, `tie_word_embeddings: bool`, `eos_token_ids: list[int]`
  (default empty), `extra: dict[str, Any]` (default empty; the whole `config.json`). Property
  `num_query_groups` (`num_attention_heads // num_key_value_heads`).
  `max_position_embeddings` is the checkpoint's own field (40960 in Qwen3-0.6B), not the
  context length.
- `load_config(path) -> ModelConfig`: reads `<path>/config.json` and `generation_config.json` if
  present; the rules are R1 and R4 above.
- `load_weights(path, device: str, dtype: torch.dtype) -> dict[str, torch.Tensor]`: every
  `*.safetensors` shard in sorted order, one tensor at a time, each moved and cast as it is
  read, keyed by the checkpoint's own names. No shard raises `FileNotFoundError`; a key in two
  shards raises `ValueError`.
- `download_model(model: str, model_dir: str, token: str | None = None) -> str`:
  `snapshot_download` into `<model_dir>/<model with "/" as "__">`, fetching `*.safetensors`,
  `*.json`, `*.model`, `*.txt`, and `tokenizer*` only. Returns the local path.
- `resolve_model_path(model: str, model_dir: str, token: str | None = None) -> str`: `model`
  itself when it is a directory, else the cached directory when it holds a `*.safetensors` file,
  else `download_model`.
- `hf_token_from_env() -> str | None`: `HF_TOKEN`, or `None` when unset or empty.

`nanoserve/model/layers.py` (plain functions over tensors; weights are `(out_features,
in_features)`; no `nn.Module`):

- `rms_norm(x, weight, eps: float) -> Tensor`: R2 op order. Used on the hidden state and per head
  as QK-Norm.
- `build_rope_cache(positions: Tensor, head_dim: int, theta: float, dtype: torch.dtype) ->
  tuple[Tensor, Tensor]`: `cos, sin`, each `(len(positions), head_dim)`, neox layout, computed in
  float32 on the positions' device and then cast. `positions` is a 1-D integer tensor (any
  integer dtype, bool rejected); `head_dim` a positive even integer; `theta` a positive finite
  number; else `ValueError`.
- `apply_rope(q, k, cos, sin) -> tuple[Tensor, Tensor]`: `q` is `(T, num_query_heads, head_dim)`,
  `k` is `(T, num_kv_heads, head_dim)`, `cos` and `sin` are `(T, head_dim)`.
- `swiglu_mlp(x, gate_weight, up_weight, down_weight) -> Tensor`: `down(silu(gate(x)) * up(x))`.
- `linear(x, weight) -> Tensor`: `x @ weight.T`, no bias.

`nanoserve/model/qwen3.py`:

- `Qwen3ForCausalLM(weights: dict[str, Tensor], config: ModelConfig, device: str, dtype:
  torch.dtype, attention_backend: str = "reference")`. The constructor applies R3, R6, and R8.
  Attributes `config`, `device`, `dtype`, `attention_backend`, `scale` (`head_dim ** -0.5`), and
  `weights` (a shallow copy, minus a dropped tied `lm_head.weight`). Properties `num_layers`,
  `num_kv_heads`, `num_query_heads`, `head_dim`, read from the config.
- `forward(input_ids, positions, kv_cache: KVCache, meta: AttentionMetadata, block_tables:
  Tensor | None = None, seq_lens: Tensor | None = None) -> Tensor`: runs every layer over a flat
  batch, writes each token's K and V into the pool at `meta.slot_mapping`, and returns the
  hidden states `(T, hidden_size)` in the model dtype, not final-normed. `input_ids` is 1-D int32
  or int64; `positions` is 1-D of any integer dtype; both have the same non-zero length on the
  model's device type. Validation is R7. `block_tables` and `seq_lens` are ignored on the
  reference backend. `T` is `sum(meta.query_lens)`.
- `compute_logits(hidden: Tensor, indices: Tensor) -> Tensor`: the rows `indices` of `hidden`
  (1-D int64 on the model's device, not range-checked), then the final RMSNorm, then the head
  (the embedding matrix for a tied model). Returns `(len(indices), vocab_size)` in the model
  dtype.
- `build_model(model: str, model_dir: str = "./models", device: str | None = None, dtype:
  torch.dtype | None = None, attention_backend: str = "reference") -> tuple[Qwen3ForCausalLM,
  ModelConfig, str]`: returns the model, its config, and the local checkpoint path. R5 gives the
  order of its checks. `_REGISTRY = {"qwen3": Qwen3ForCausalLM}`; a new model is one entry there
  and a new `model/<name>.py`. It reads the weights on every call.

`scripts/download_model.py`: `python scripts/download_model.py --model Qwen/Qwen3-0.6B` (also
`--model-dir`). `--model` defaults to `MODEL_ID` and `--model-dir` to `MODEL_DIR` when those are
non-empty, else to the `EngineConfig` defaults. `main(argv) -> int` prints `Downloaded <model> to
<path>`. The token comes from `HF_TOKEN` only and is never printed or written.

Test helpers (S05 and S07 may reuse them):

- `tests/tiny_model.py`: `TINY_DIMS` (vocab 97, hidden 48, intermediate 80, 5 layers, 6 query
  heads, 2 KV heads, `head_dim` 16, max positions 256, `rms_norm_eps` 1e-5, `rope_theta` 54321.0;
  an import-time `assert` keeps every dimension distinct); `MATRIX_STD = 0.2`,
  `NORM_JITTER = 0.25`; `CONFIG_EOS_TOKEN_ID = 11`, `GENERATION_EOS_TOKEN_IDS = [11, 13]`;
  `write_tiny_checkpoint(path, *, seed=0, tie_word_embeddings=True, rope_style="theta") ->
  Path`, which writes `config.json`, `generation_config.json`, and `model.safetensors`
  (`rope_style="theta"` is the published format with a top-level theta and `rope_scaling: null`;
  `"parameters"` is what transformers 5 writes); `load_hf_reference(path, device="cpu")`, the HF
  FP32 eager eval-mode oracle; `random_token_ids(n, seed=0)`.
- `tests/model_helpers.py`: `PagedRunner(model, *, num_blocks, block_size=4, seed=0)`, which owns a
  pool, a scrambled allocator, and one block table per sequence id (attributes `model`, `kv`,
  `allocator`, `tables`); `run(work: dict[int, list[int]]) -> Tensor` (hidden states of one flat
  step) and `step(work) -> dict[int, Tensor]` (float32 CPU logits of each sequence's last new
  token); the `slot_mapping` it builds is the last `query_lens[i]` entries of each
  `context_slots[i]`. Also `hf_last_logits(hf, ids) -> Tensor` (HF's float32 CPU logits for the
  last position), `assert_close(actual, expected, tol)` (`torch.equal` when `tol == 0`), and
  `blocks_for(block_size, *totals) -> int` (the blocks for those sequence lengths plus 4 spare).
  The `device` fixture is not shared; each test file defines its own.

Test-run commands (a command-line `-m` replaces the default `-m 'not parity'`, so each spells out
`not parity` unless it runs parity on purpose):

- Fast gate (CPU, CI): `uv run pytest -m "not mps and not cuda and not parity"` (`make test`).
- MPS gate: `uv run pytest -m "mps and not parity"` (`make test-mps`); add `-rs` to see skips.
- Parity gate: first `uv run python scripts/download_model.py --model Qwen/Qwen3-0.6B`, then
  `uv run pytest -m "parity and not cuda" -rs tests/test_parity.py`, which is `make test-parity`.
  `-rs` must show no skips on the Mac.
- One test by node id: add the marker the test carries, for example
  `uv run pytest -m "not parity" tests/test_qwen3.py::test_name`, or `-m parity` for a parity test.

Scripts and test helpers from S02 and S03:

- `scripts/env_report.py`: `PINNED_BANDWIDTH_GBPS`, `match_bandwidth(gpu_name) -> int | None`,
  `roofline(weight_gb, bandwidth_gbps, bandwidth_source) -> dict`, `credential_status`,
  `main(argv)`.
- `tests/tiny_tokenizer.py`: `CHAT_TEMPLATE`, `build_tiny_tokenizer(path)`,
  `build_metaspace_tokenizer()`, `build_cleanup_tokenizer(path)`,
  `build_bytefallback_tokenizer()`; S07 and S08 may reuse them for CPU tests in CI.
- `tests/paged_helpers.py` (S07 may reuse it): `HEAD_CASES` (`(num_query_heads,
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
   #25 lacks "golden ids unchanged"; the S10 `scripts/kaggle_run.py` has no issue line; #17 and
   #18 both mention the v0.1.0 tag; #26 should cite design section 12 (not section 3) for the
   compute policy. (Issue #6 was polished in S04 and now names `ModelConfig.eos_token_ids`.)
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
    the kv and attention packages import it across modules as a private name. S04 extends this:
    the two helpers accept different things (`block_allocator`'s takes any `numbers.Integral`,
    `config`'s takes `int` and numpy integers, bool rejected), `nanoserve/model/layers.py` imports
    the one in `kv/block_allocator.py`, and `loader.py` imports the one in `config.py`.
    `qwen3.py` and `__init__.py` also import private names (`_is_integer_dtype`,
    `_ACCEPTED_INTEGER_DTYPES`, `_ALLOWED_DTYPES`, `_check_attention_backend`). Consolidate them
    (for example one public helper in `nanoserve/utils`) when next touching config, and decide
    then which rule wins, since swapping one for the other changes what is accepted.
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

New to-dos from S04, by session:

1. S05 (Gemma 3 1B):
   - `ModelConfig` has only Qwen3's fields. Gemma needs its extras and `text_config` nesting;
     `load_config` reads the top level of `config.json` only. Read the real Gemma 3 1B
     `config.json` and `modeling_gemma3.py` in the installed transformers before fixing the field
     list.
   - Layers: `rms_norm_gemma` and a GELU MLP. `swiglu_mlp` lost the reference's
     `approximate_gelu` argument, and `linear` lost `bias`; add back what is needed.
   - `load_config` today raises for what Gemma uses: nested per-layer rope dicts inside
     `rope_parameters` or `rope_scaling`, `use_sliding_window: true`, and any `layer_types`
     entry other than `full_attention`. S05 must relax each of those per `model_type`, and keep
     rejecting them for `qwen3`.
   - The model-level checks in `Qwen3ForCausalLM._checked_weights` and `_expected_shapes` are
     Qwen3-specific; give the registry a per-model check rather than loosening Qwen3's.
   - Gemma is gated: it needs `HF_TOKEN` in the environment (the script and `build_model` read
     it with `hf_token_from_env`), and its `eos_token_id` is a list. Do not print the token.
2. S07 (engine, model runner):
   - Build `AttentionMetadata` for real (see the S03 to-do 3). `PagedRunner` in
     `tests/model_helpers.py` shows the invariant and is test code only.
   - `ModelConfig.max_position_embeddings` is the checkpoint's field (40960 for Qwen3-0.6B), not
     the context length `FACTS.md` section 1 quotes (32,768). Decide `max_model_len` on purpose.
   - Take the stop ids from `model.config.eos_token_ids`, not from the tokenizer's single
     `eos_token_id`; for Qwen3-0.6B that is `[151645, 151643]`.
   - The default MPS dtype is BF16, and the BF16 smoke test (`test_bf16_forward_runs_on_mps` in
     `tests/test_qwen3.py`) measured a maximum difference of 0.0878 on a logit range of 7.346, a
     fraction of 0.0120 (the bound is 0.2), so S07's golden ids are per device and dtype.
   - `build_model` reads the weights on every call; load once and reuse the model.
   - `Qwen3ForCausalLM.forward` ignores `block_tables` and `seq_lens` on the reference backend.
3. S10 (Triton): `attention_backend="triton"` raises `NotImplementedError` naming S10 today, from
   `_check_attention_backend` in `nanoserve/model/qwen3.py`; `build_model` and the constructor
   both call that helper, so S10 relaxes it in one place. `forward` already takes `block_tables`
   and `seq_lens` for the kernel.
4. Parked minors from the S04 reviews, not fixed:
   - `load_config` raises `OverflowError`, not `ValueError`, for a huge integer `rms_norm_eps`
     (for example `10**400`), because `float(eps)` overflows after the check.
   - For a Hub id, `build_model` downloads the files (`resolve_model_path`) before it can read
     `model_type`, so an unsupported model still downloads first. Fetching `config.json` before
     the snapshot would fix it.
   - A tied checkpoint's duplicate `lm_head.weight` is moved to the device by `load_weights`
     before the constructor drops it. The PR reviewer measured 622 MB in FP32 for Qwen3-0.6B,
     which raises the load peak from about 2.4 GB to about 3.0 GB.
   - Unexpected weight keys are ignored, as HF ignores them.
   - The `device` fixture is duplicated in each test file, because importing it from a helper
     module trips ruff F401 and F811.
   - Two `_is_int` helpers with different acceptance rules (see risk 10).
5. Parity is on demand only. The parity tests are deselected by default, need the 1.5 GB download
   (`uv run python scripts/download_model.py --model Qwen/Qwen3-0.6B`), and are not run in CI. No
   `.github/workflows/parity.yml` nightly exists yet, although design section 6 describes one.
   The Makefile target `test-parity` runs the gate locally. A missing checkpoint is a setup error with a non-zero exit, not a skip.
6. CI platform: the CPU `torch.equal` test cases (the layer functions, the BF16 RMSNorm, and the
   1-token prefill) passed on the Linux CI runner as well as on the Mac, per the PR #42 review and
   its green `test` job. If a later torch or BLAS change breaks one, re-measure it (R11) and
   record the new number in the comment; do not loosen a tolerance without a measurement.
7. Tolerances come from one run per device on one machine (the fix wave saw two identical MPS
   runs on this Mac; the PR body notes MPS values can vary slightly, and the 10 times margin is
   there for that). A different Mac or torch version needs a re-measurement before a failure is
   read as a bug.
8. Not run in S04: CUDA, and BF16 or FP16 parity on the real model. S10 measures the T4 (FP16).

## Next session

S05: Gemma 3 1B with a real sliding window (design row #6 = issue #7), so its branch is
`feat/7-<slug>`. First read this file, the S05 row of the roadmap
(`docs/superpowers/plans/2026-12-04-nanoserve-roadmap.md`), the design sections that row cites,
and issue #7. Then write the S05 plan with `superpowers:writing-plans`; branch from `main`. The
S05 to-dos above list what the S04 code does not yet handle (Gemma's config extras, `text_config`
nesting, `rms_norm_gemma`, the GELU MLP, nested rope parameters, sliding-window and layer-type
checks, the gated download).

Standing rules for the session:

- Reviewers run on Opus at high effort, not extra-high (Sourav's instruction in S04, which
  overrides the roadmap and `~/.claude/CLAUDE.md`). Implementers run on Sonnet at high effort.
- Every pytest command spells out `not parity` (a command-line `-m` replaces the default).
  The parity gate is run by name: `uv run pytest -m "parity and not cuda" -rs
  tests/test_parity.py` (`make test-parity`), after the weights are downloaded.
- Each PR updates `docs/progress.yml` first, then runs `uv run python scripts/readme_sync.py`,
  then commits (a stale README fails the `readme` check).
- The model objects call `paged_attention_reference(query, key, value, kv_cache, layer, meta,
  scale)` with `key` and `value` shaped `(tokens, num_kv_heads, head_dim)`; how a sliding window
  reaches attention is S05's decision.
