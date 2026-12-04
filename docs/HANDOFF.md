# Handoff

State as of 2026-12-04: S01 and S02 are done and merged. Next is S03.

## State

- S01 merged as PR #34 (squash commit `1f1541c`, closed issue #1) and its close-out PR #35
  (`Refs #1`).
- S02 merged as two PRs. PR #36 (squash commit `1ab3d5a`) closed issue #2: config, utils, env
  report. PR #37 (squash commit `38082a5`) closed issue #3: tokenizer and incremental
  detokenizer. This close-out PR (`Refs #2, #3`) rewrites this file and sets S02 to done in
  `docs/progress.yml`.
- `main` passes 306 tests with `make check`; `make test-mps` runs 3 MPS tests, all passed.
- The repo is public: https://github.com/sourav-dhar/nanoserve. `main` holds the toolchain
  (`pyproject.toml`, `uv.lock`, `Makefile`), CI and gitleaks workflows, issue and PR templates,
  `LICENSE`, `NOTICE`, `SPEC.md`, `FACTS.md`, `STYLE.md`, the design and plans under
  `docs/superpowers/`, the README framework (`scripts/readme_sync.py`, `docs/progress.yml`,
  `docs/assets/hero-{dark,light}.svg`), and now `nanoserve/config.py`, `nanoserve/utils/`,
  `nanoserve/tokenizer.py`, and `scripts/env_report.py`.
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
  `>= 1` themselves. `dtype` stays typed `torch.dtype | None`; after construction it is never None (the
  docstring says so). No type checker is configured.
- An empty or unset `NANOSERVE_LOG_LEVEL` means INFO (the stale `.env.example` comment that said
  otherwise is fixed in this PR). `.env.example` documents that `.env` is not
  auto-loaded; use `uv run --env-file .env`.
- PR #37 was brought up to date by merging `main` into the branch (the session's permission check
  declined a force push; branch protection blocks force pushes only on `main`); the squash
  flattened it.

## Interfaces now frozen for S03 to S09

Config (`nanoserve/config.py`):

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

Scripts and test helpers:

- `scripts/env_report.py`: `PINNED_BANDWIDTH_GBPS`, `match_bandwidth(gpu_name) -> int | None`,
  `roofline(weight_gb, bandwidth_gbps, bandwidth_source) -> dict`, `credential_status`,
  `main(argv)`.
- `tests/tiny_tokenizer.py`: `CHAT_TEMPLATE`, `build_tiny_tokenizer(path)`,
  `build_metaspace_tokenizer()`, `build_cleanup_tokenizer(path)`,
  `build_bytefallback_tokenizer()`; S07 and S08 may reuse them for CPU tests in CI.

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

## Next session

S03: paged KV cache and reference attention (design rows #3 and #4 = issues #4 and #5), so its
branches are `feat/4-<slug>` and `feat/5-<slug>`. Issue #5 carries the GQA fix
(`num_kv_heads = key.shape[1]`, not `key.shape[2]`); its acceptance criteria are: the fix applied,
`tests/test_paged_attention.py` covering prefill, decode, and mixed batches, GQA group sizes 2 and
8 covered, and mixed prefill+decode parity with a plain attention reference. Read this file, the
S03 row of the roadmap, and the design sections it cites; write the S03 plan first; branch from
`main`. Both S03 PRs edit the S03 entry in `docs/progress.yml` and the README, so cut `feat/5-...`
after #4's PR merges, or defer its `progress.yml` and README edit until after `main` has been
merged into it. Each PR updates `docs/progress.yml` first, then runs
`uv run python scripts/readme_sync.py`, then commits (a stale README fails the `readme` check).
`compute_num_kv_blocks` results written into `EngineConfig.num_kv_blocks` skip validation, so check
that the value is at least 1. Every pytest command must spell out `not parity`.
