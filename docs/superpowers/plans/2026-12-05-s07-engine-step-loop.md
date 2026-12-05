# S07 Engine Step Loop and Golden Regression Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire the scheduler, model and sampler into `LLMEngine.step()` and the offline `LLM` front end, with stop strings that never leak, stopping on every model EOS id, and golden greedy token ids on CPU and MPS (issue #10, design row #9).

**Architecture:** `ModelRunner` flattens one scheduler step into model tensors and returns one logits row per sampling sequence. `OutputProcessor` (in `engine/sequence.py`) turns each sampled token into streamable text, holds back any suffix that could begin a stop string, and decides the stop. `LLMEngine.step()` is the step protocol from `FakeEngine.step`, with real tensors. `LLM` drives `step()` to completion and builds text from the deltas.

**Tech Stack:** Python 3.12 (uv), PyTorch (CPU, MPS), transformers 5, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-04-nanoserve-design.md` §7 row #9, §10, §12; roadmap row S07 (`docs/superpowers/plans/2026-12-04-nanoserve-roadmap.md`); `docs/HANDOFF.md` (S07 to-dos under S02, S03, S04, S05, S06; the frozen scheduler and sampler interfaces); `FACTS.md` §0.

## Global Constraints

- Python **3.12** via uv; never the system Python 3.15.
- Commits end with `Co-Authored-By: Claude <noreply@anthropic.com>`; PR bodies end with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.
- Review comment title: `Automated review (Claude Opus)`; reviewers and rechecks run on Opus at **high** effort (Sourav's standing instruction, overrides the roadmap's extra-high); implementers on Sonnet at high effort.
- `FACTS.md` §0: no number in code, docs or PR text that the harness did not measure. Every tolerance is measured, exact 0 uses `torch.equal`, scoped in a comment to the machine and versions.
- No file from the reference tree is copied without review (the reference engine files are the interface spec only).
- Branch `feat/10-engine-step-loop` from `main`; one PR, "Closes #10"; then a docs-only close-out PR `docs/10-s07-handoff` ("Refs #10"). Squash merge; ask Sourav before every merge.
- Every pytest command spells out `not parity` (a command-line `-m` replaces the default). Real-model tests carry `parity`; CI tests never do; MPS tests carry `mps` and pass `device="mps"` explicitly.
- Do not touch `tests/conftest.py`. Helpers go in their own modules.
- Compute: Mac only (CPU and MPS). Anything that could cost money or run long: ask Sourav first.
- The PR updates `docs/progress.yml` first, then `uv run python scripts/readme_sync.py`, then commits.
- Out of scope (later sessions): server, HTTP mapping, `AsyncEngine`, threads (S08); benchmark harness (S09); Triton or CUDA (S10); prefix caching (S18).

## Decisions made in this plan

- **D1 (Sequence stays).** `Sequence` stays in `nanoserve/scheduler/request.py`; no fork, no re-export. `engine/sequence.py` holds `RequestOutput` and `OutputProcessor`, the same split as the reference tree.
- **D2 (`AsyncEngine` is S08).** The roadmap's cross-session list names `AsyncEngine` under `nanoserve.engine`, but its engine thread is design row #10's "engine loop off the event loop". S07 ships `LLMEngine`, `LLM`, `RequestOutput`; `nanoserve/__init__.py` exports those plus `EngineConfig`, `SamplingParams`; `__version__` is untouched. (Flagged for Sourav.)
- **D3 (`check_stop`).** Signature becomes `check_stop(eos_token_ids: int | Collection[int] | None)`. An `int` is a one-element set, so the S06 tests and `FakeEngine` keep working; `str`, `bytes`, `bytearray`, `bool` entries and non-int entries raise `ValueError` before any state change. New `Sequence.mark_stop_string()` finishes a sequence as `FINISHED_STOPPED` / `"stop"` unless it was aborted (a stop string that completes on the last token wins over `length`).
- **D4 (lengths).** Default `max_model_len` is the checkpoint's `max_position_embeddings` (40960 Qwen3-0.6B, 32768 Gemma 3 1B, read from the local `config.json`; `FACTS.md` quotes 32,768 for Qwen3, the model card's native context). An explicit `config.max_model_len` above it raises `ValueError`. The engine works on `dataclasses.replace(config, max_model_len=..., num_kv_blocks=...)`; the caller's config is never mutated. The scheduler's `RequestTooLargeError` replaces the reference's `prompt >= max_model_len` check.
- **D5 (pool sizing).** An explicit `num_kv_blocks` is kept. Otherwise `compute_num_kv_blocks(free_bytes, gpu_memory_utilization, bytes_per_token, block_size)`, with `free_bytes` = `torch.cuda.mem_get_info()[0]` on CUDA (after the weights are loaded) and the named constant `NON_CUDA_KV_BUDGET_BYTES = 2 * 1024**3` on MPS and CPU (no reliable free-memory query; the value is logged in `engine_ready`). A test pins `bytes_per_token` equal to `KVCache.bytes_per_token()` of the built pool. The constant is read at call time (tests patch it). Known consequence, recorded for the close-out: on CPU and MPS `gpu_memory_utilization` scales this constant, not the device, so a long request can fail with a pool-size `RequestTooLargeError` below `max_model_len`.
- **D6 (EOS).** Stop ids are exactly `model.config.eos_token_ids`; the tokenizer's single `eos_token_id` is never consulted. An empty list raises `ValueError` at construction (no silent default). `stop_token_ids` and prompt ids at or above `model_config.vocab_size` raise `ValueError` in `add_request`. The loader merges `generation_config.json` ids first and `config.json`'s after, without repeats (probed), so a test that wants an exact list must rewrite both files.
- **D7 (stop strings).** Per sampled token, in this order: append the token and record timing; `done = seq.check_stop(eos_ids)`. If `done` and the reason is `stop` (EOS id or `stop_token_ids`), the token is **not decoded** (its text never appears, like a matched stop string; this follows OpenAI semantics and was reported to match vLLM, which is not verified here, so S11's text diffs must watch it) and the detokenizer is only flushed. Otherwise `delta = detok.add_token(token)` and, when `done`, `delta += detok.flush()`. **Only then** `pending = held + delta`: the detokenizer itself holds text back (probe: `add_token(260)` then EOS gives `''`, and `flush()` gives `'caf\ufffd'`), so searching before the flush would leak the start of a stop string. Search every stop string in `pending`; the leftmost start wins; emit `pending[:start]`, finish with reason `stop` (`mark_stop_string`, which also beats `length`), discard the rest, and flush the detokenizer if it was not flushed yet. No match and not done: emit all of `pending` except its longest suffix that is a proper prefix of some stop string; that suffix is `held`. Done without a match: emit all of `pending`. Stop strings never match across text already emitted, because nothing that could start one is emitted. Not done here, deferred to S08 with a risk entry: the S02 cap on a held window of lone continuation bytes or a literal U+FFFD (a stream of such tokens stalls and costs quadratic time, and a stop string inside a held run cannot match before the flush); a token-id prompt that ends mid-glyph merges with the first output bytes.
- **D8 (failure).** The engine keeps `_seqs: dict[str, Sequence]` (request id to live sequence), because `scheduler.abort` returns a bool and processor state is keyed by `seq_id`. A non-finite logits row fails only that row. `sample` raises `ValueError` when a row's maximum is not finite; a row with some `-inf` entries and a finite maximum is legal (probed on CPU and MPS: `isfinite(x.max(-1).values)` flags `[True, False, True]` where `isfinite(x).all(-1)` would also flag a legal `-inf` row). On a `ValueError` from `sample`, compute `bad = ~torch.isfinite(logits.max(dim=-1).values)`; if no row is bad the error is an engine bug and propagates. Otherwise, before any sequence advances: abort each bad row's request (`scheduler.abort`, then `seq.finish_reason = "error"`), release its generator, drop it from `_seqs`, build `processor.fail(seq)` outputs (`token_id=None`, `finished=True`, `finish_reason="error"`), then rebuild `SamplingMetadata` from the healthy rows' params and re-sample the healthy logits rows with their generators (a rejected `sample` leaves every generator untouched: `_validate` runs fully before any draw). The `advance_computed` loop skips aborted sequences; non-sampling sequences in the step advance normally (their KV was written). Other exceptions propagate; the engine is then not reusable (stated in the docstring).
- **D9 (logging).** One `log_json` `engine_ready` (INFO) at construction (including `kv_budget_bytes` and `num_kv_blocks`); per step `log_step` (DEBUG) with Python ints only, guarded by `isEnabledFor(logging.DEBUG)`. No phase counts from `SchedulerOutput.num_prefill/num_decode`. Never use `level`, `event` or `logger` as a field name.
- **D10 (chunked prefill).** `enable_chunked_prefill` is not exposed (`EngineConfig` has no field); chunking is exercised with a small `max_num_batched_tokens`.
- **D12 (defaults, documented not changed).** `SamplingParams()` is `temperature=1.0`, `max_tokens=128`, and the engine seed defaults to 0, so `LLM().generate(p)` samples but is repeatable per process; `LLM` auto-picks MPS/BF16 on the Mac. The `LLM` docstring says so. `LLM.generate(text)` encodes with special tokens, so a chat rendered to text with `tokenize=False` and passed as `prompt` would double a Gemma BOS; `LLM.chat` uses ids and the docstring says to use it.
- **D11 (golden).** Real-model golden ids live in `tests/golden/<model>.<device>.<dtype>.json`, recorded by `scripts/record_golden.py` (a new file: the recording must be reproducible, and "regenerated only on purpose" needs a command). Real-model tests carry `parity` and run with `make test-golden` (new Makefile target). CPU FP32 ids are also checked against HF greedy as an independent oracle. CI gets the same oracle on the tiny checkpoints instead of checked-in numbers.

## Review Focus

1. **A stop string split across deltas, or a near-miss at the end** — nothing of a stop string is ever emitted; a held near-miss prefix is emitted when the request ends (`test_stop_string_across_deltas`, `test_held_text_released_on_every_finish_path`, the stop-string fuzz).
2. **EOS ids** — a reply stops at any id of the model's list that is not the tokenizer's EOS and not the first in the list (the stop token's own text is not emitted); `ignore_eos` and `stop_token_ids` still work (`test_stops_on_any_eos_id`).
3. **A request that cannot run** — oversize, out-of-vocabulary ids, a duplicate id, or a bad batch in `LLM.generate` leaves queues, allocator, generators and processor state exactly as they were (`test_rejected_request_leaves_no_state`, `test_generate_is_atomic`).
4. **A tight KV pool** — three requests that cannot coexist all finish through preemption and chunked prefill, and afterwards every block is free and no generator is cached (`test_tight_pool_preempts_and_finishes_without_leaks`, Task 7b).
5. **NaN or infinite logits** — the bad request finishes with reason `error`, never returns a token, frees its blocks, and its batch neighbours finish normally (`test_nonfinite_row_fails_only_that_request`, Task 7b).

## File structure

- Modify `nanoserve/scheduler/request.py`: `check_stop` widened, `mark_stop_string` added.
- Modify `nanoserve/attention/paged_attention.py` (+ `nanoserve/attention/__init__.py` only if it re-exports): `AttentionMetadata.from_context_slots` (S03 to-do 3).
- Create `nanoserve/engine/sequence.py`: `RequestOutput`, `OutputProcessor`.
- Create `nanoserve/engine/model_runner.py`: `ModelRunnerOutput`, `ModelRunner`.
- Create `nanoserve/engine/llm_engine.py`: `EngineGenerators`, `EngineError`, `LLMEngine`, `LLM`.
- Modify `nanoserve/engine/__init__.py`, `nanoserve/__init__.py`.
- Create `scripts/record_golden.py`; modify `Makefile` (`test-golden`).
- Tests: `tests/engine_helpers.py`, `tests/test_engine_helpers.py`, `tests/test_output_processor.py`, `tests/test_model_runner.py`, `tests/test_engine_setup.py`, `tests/test_engine.py`, `tests/test_llm.py`, `tests/test_golden.py`; add to `tests/test_sequence.py`, `tests/test_paged_attention.py`; data in `tests/golden/*.json`.

## Task protocol (every task)

TDD: failing test first, run it and see the failure, implement, run, then **mutants**: for each mutant named in the task, break the code on purpose, see the named test fail, revert; record the mutant list in the commit body (a surviving mutant is a missing test). Tiny test data is distinct from every default: engine `block_size=3`, `max_num_seqs=4`, `max_num_batched_tokens=7`, engine seed 1234, request seeds 31337 and 0, prompt lengths 11, 17, 5 (longer than block, chunk and the tiny Gemma window of 7). Run `uv run ruff check . && uv run ruff format --check .` and `uv run pytest -m "not mps and not cuda and not parity"` before each commit; Mac-only tasks also run `uv run pytest -m "mps and not parity"`.

---

### Task 1: `Sequence.check_stop` takes the EOS list; `mark_stop_string`

**Files:** Modify `nanoserve/scheduler/request.py`; Test `tests/test_sequence.py`.

**Interfaces:**
- Produces: `Sequence.check_stop(eos_token_ids: int | Collection[int] | None) -> bool`; `Sequence.mark_stop_string() -> None`.

- [ ] **Step 1: tests.** `test_check_stop_any_id_in_list`: ids `[11, 13]`, last token 13 stops with reason `stop`; last token 12 does not. `test_check_stop_int_and_none_still_work`. `test_check_stop_ignore_eos_covers_the_whole_list`. `test_stop_token_ids_apply_even_with_ignore_eos`: a token in both `stop_token_ids` and the EOS list stops with `ignore_eos=True`, and a token only in the EOS list does not. `test_check_stop_rejects_bad_eos_arg`: `"13"`, `[True]`, `[1.5]`, `b"x"`, `bytearray(b"x")` raise `ValueError` and leave the sequence unchanged. `test_mark_stop_string_beats_length`: a sequence already `FINISHED_LENGTH` becomes `FINISHED_STOPPED` / `"stop"`. `test_mark_stop_string_never_overwrites_abort`: `FINISHED_ABORTED` stays.
- [ ] **Step 2:** run them (`uv run pytest -m "not parity" tests/test_sequence.py`); expect FAIL.
- [ ] **Step 3: implement** both methods in `request.py`. Normalize the argument once (None → empty, int → one element, a list, tuple, set or frozenset of non-bool ints → frozenset; `str`, `bytes`, `bytearray` and anything else → `ValueError`, before any state change); keep the existing order of checks.
- [ ] **Step 4:** run the tests, then `tests/test_scheduler*.py`; all pass. Mutants: only the first list element checked; list compared with `==` to the last token; `ignore_eos` not applied to the list; `mark_stop_string` leaving `FINISHED_LENGTH`; `mark_stop_string` overwriting an abort.
- [ ] **Step 5: commit** `feat: check_stop takes the model's EOS id list (S07, #10)`.

---

### Task 2: `AttentionMetadata.from_context_slots`

**Files:** Modify `nanoserve/attention/paged_attention.py`; Test `tests/test_paged_attention.py`.

**Interfaces:**
- Produces: `AttentionMetadata.from_context_slots(context_slots: list[torch.Tensor], query_lens: list[int]) -> AttentionMetadata`: `slot_mapping` is the concatenation of `context_slots[i][-query_lens[i]:]`, int64, on the tensors' device.

- [ ] **Step 1: tests.** `test_from_context_slots_takes_the_last_entries`: three sequences, `query_lens=[1, 4, 2]` over contexts of lengths 6, 9, 2 with distinct slot values; expect the exact concatenation (a hand-written list, and equal to the derivation in `tests/paged_helpers.py::build_batch`). `test_from_context_slots_rejects`: empty batch, length mismatch, a `query_len` of 0, a `query_len` above the context length, a non-int64 or non-1-D tensor, a `bool` query length: each `ValueError`.
- [ ] **Step 2:** run; FAIL.
- [ ] **Step 3: implement** the classmethod (validate everything first, then `torch.cat`; no device sync, no slot-value checks, as in R8).
- [ ] **Step 4:** run; the whole attention suite passes on CPU and MPS (`-m "mps and not parity"` for the MPS twin of the first test). Mutants: first `q` entries instead of last; concatenation in reversed order; off-by-one slice.
- [ ] **Step 5: commit** `feat: AttentionMetadata.from_context_slots (S07, #10)`.

---

### Task 3: Tiny engine fixtures

**Files:** Create `tests/engine_helpers.py`, `tests/test_engine_helpers.py`.

**Interfaces:**
- Produces: `build_engine_tokenizer(path: pathlib.Path, special_ids: Collection[int] = (9, 11, 12, 13)) -> pathlib.Path`: a tokenizer of exactly 97 ids matching the tiny models (`TINY_DIMS["vocab_size"]`): ids 0 (`<|pad|>`) and 1 (`<|eos|>`, the tokenizer's own EOS) always special; every id in `special_ids` an additional special token (skipped on decode); every remaining id one printable ASCII character, taken from the sorted list of the 95 printable characters in order, as many as needed (so `97 - len({0, 1} | set(special_ids))` characters, at most 95). Built as `WordLevel` + `Split(Regex("."), "isolated")` + `decoders.Fuse()` (probed: one id per character, round-trips, specials decode to `''`; a character outside the table encodes to the unk id 0, so tests use only table characters). `write_tiny_engine_checkpoint(path, *, arch: Literal["qwen3", "gemma3"] = "qwen3", seed: int = 0, eos_ids: list[int] | None = None) -> pathlib.Path`: writes the tiny model (`write_tiny_checkpoint` or `write_tiny_gemma_checkpoint`) and the tokenizer with `special_ids` = the default set plus `eos_ids`. When `eos_ids` is given it rewrites **both** `generation_config.json` (`eos_token_id`) and `config.json` (`eos_token_id`) to it, because the loader merges the two. `hf_greedy_ids(hf_model, prompt_ids: list[int], n: int) -> list[int]`: n greedy ids by full-recompute argmax in FP32 on CPU, no KV cache (tiny models only). `tiny_config(path, **overrides) -> EngineConfig`: `model=str(path)`, `device="cpu"`, `dtype=torch.float32`, `block_size=3`, `max_num_seqs=4`, `max_num_batched_tokens=7`, `seed=1234`, `num_kv_blocks=40`, overridable. Every tiny-engine request passes an explicit `SamplingParams(max_tokens=M, ...)` with `ceil((P + M - 1) / 3) <= num_kv_blocks` (the default `max_tokens=128` would be rejected by a 40-block pool); greedy tests pass `temperature=0.0`.

- [ ] **Step 1: tests** (`test_engine_helpers.py`): the tokenizer has 97 ids and every id decodes; encode/decode round-trips printable text with one id per character; ids in `special_ids` decode to `""`; the tiny Qwen and Gemma checkpoints each load through `build_model` and `Tokenizer(path)` side by side; an `eos_ids` override gives exactly that `ModelConfig.eos_token_ids` for both architectures; `hf_greedy_ids` on a tiny Qwen equals iterating `PagedRunner.step` argmax for 6 tokens.
- [ ] **Step 2:** run; FAIL. **Step 3:** implement (probe how `tokenizers` splits per character and fuses decode; fix what the probe shows). **Step 4:** run; PASS. **Step 5: commit** `test: tiny engine checkpoints with a matching tokenizer (S07, #10)`.

---

### Task 4: `OutputProcessor` with stop-string hold-back

**Files:** Create `nanoserve/engine/sequence.py`; Test `tests/test_output_processor.py`.

**Interfaces:**
- Consumes: `Tokenizer.new_detokenizer`, `IncrementalDetokenizer.add_token / flush`, `Sequence.check_stop`, `Sequence.mark_stop_string` (Task 1).
- Produces:
  - `RequestOutput(request_id: str, seq_id: int, token_id: int | None, delta_text: str, finished: bool, finish_reason: str | None, num_output_tokens: int)`, a dataclass (`token_id` is `None` only for an error finish).
  - `OutputProcessor(tokenizer: Tokenizer, eos_token_ids: Collection[int])` (ids normalized once; empty raises `ValueError`) with `register(seq)` (`ValueError` if the `seq_id` is already registered), `process(seq, token_id: int) -> RequestOutput` (`KeyError` naming the request if not registered; appends the token, records timing, runs D7), `fail(seq) -> RequestOutput` (error finish: `token_id=None`, `delta_text=""`, `finish_reason="error"`, timing finished, state dropped), `cleanup(seq)` (idempotent), `num_registered` property.

- [ ] **Step 1: tests.** Scripted-token tests use a `FakeTokenizer` (in the test file) whose `new_detokenizer` returns a duck-typed detokenizer mapping each id to a fixed string (multi-character and empty strings allowed) with `add_token(token_id, finished=False)` and `flush()`, and an optional held-back mode like the real one, so the hold-back is tested apart from real decoding; tests with real glyph splitting use `build_tiny_tokenizer` (byte-level, `"café"` is `[260, 104]`).
  - `test_stop_string_split_across_tokens`: stop `"STOP"`, tokens `a`,`S`,`T`,`O`,`P`: the concatenated deltas are `"a"`, and after the `S` step the cumulative emitted text is still `"a"` (never `"aS"`).
  - `test_stop_string_inside_one_multichar_token`, `test_stop_string_at_start_of_output`, `test_stop_cuts_before_the_match_not_after`.
  - `test_near_miss_is_released`: stop `"STOP"`, tokens `S`,`T`,`X`: `S` and `T` are held, then everything (`"STX"`) is emitted by the `X` step.
  - `test_held_text_released_on_every_finish_path`: tokens `a`,`S`,`T` (strings `a`, `S`, `T`; the EOS id and the stop id map to `"X"` in the fake) then finish by (a) EOS id, (b) `stop_token_ids`, (c) `max_tokens` with a normal token `U`: the deltas concatenate to `"aST"` for (a) and (b) (the finishing token's `"X"` is not emitted) and to `"aSTU"` for (c), `finished=True`, reasons `stop`, `stop`, `length`.
  - `test_stop_token_text_is_not_emitted`; `test_detokenizer_hold_is_searched_after_flush`: real tiny byte-level tokenizer, stop `"ca"`, tokens `[260, EOS id]` (260 is `caf\xc3`): the detokenizer holds everything until the flush, emitted text is `""`, reason `stop`.
  - `test_stop_string_completing_on_the_last_token_beats_length`: `max_tokens=3`, stop `"ST"` completes on token 3: reason `stop`, text `"a"`.
  - `test_leftmost_start_wins_within_one_token`: stops `["abcd", "bc"]`, one token `"bcd"` after `"a"`: output `""`; and the one-char-at-a-time stream gives `"a"` (stated, both pinned).
  - `test_overlapping_stops_longest_prefix_held`: stops `["abc", "bcx"]`: after `"ab"` the emitted text is `""` (held `"ab"`); then `"d"` releases `"abd"`; and the stream `a`,`b`,`c` finishes with `""` emitted (`abc` matched).
  - `test_detokenizer_flushed_on_every_finish_path`: after a finish by each path `detok.finished` is True, for the real detokenizer; and a half-glyph held by the detokenizer (token 260 then EOS) is emitted, not lost.
  - `test_stop_string_across_a_glyph_boundary` (real tokenizer): tokens `[260, 104]` decode to `"café"` in one delta; stop `"é"` gives emitted text `"caf"`.
  - `test_process_requires_register`, `test_register_twice_raises`, `test_cleanup_idempotent_and_fail_output`.
  - `test_stop_string_fuzz`: seeded (60 cases, `random.Random(case)`), random token → string tables over alphabet `abc` with strings of 0 to 3 characters, 1 to 3 random stop strings of length 1 to 4, random streams of 30 tokens. The oracle is a separate quadratic implementation: after each token, over the whole accumulated text, find matches ending after the previous accumulated length, cut at the leftmost start. Assert the emitted text equals the oracle's and that every intermediate cumulative emission is a prefix of the final emission (nothing is ever taken back). Every case is bounded by its token count.
- [ ] **Step 2:** run; FAIL. **Step 3: implement** per D7 (`held` and the per-sequence detokenizer in dicts keyed by `seq_id`); the hold length is the longest `k < len(s)` with `pending.endswith(s[:k])` over all stop strings. **Step 4:** run; PASS. Mutants: no hold-back (emit at once and truncate later, as the reference did); hold including the full stop string (`<=`); `flush` skipped on `length`; match searched in `delta` only; stop-beats-length removed; leftmost replaced by first listed stop; `fail` emitting held text; `cleanup` missing.
- [ ] **Step 5: commit** `feat: output processor holds back possible stop strings (S07, #10)`.

---

### Task 5: `ModelRunner`

**Files:** Create `nanoserve/engine/model_runner.py`; Test `tests/test_model_runner.py`.

**Interfaces:**
- Consumes: `AttentionMetadata.from_context_slots` (Task 2), `build_sampling_metadata`, `ScheduledSequence`, the model's `forward` / `compute_logits`.
- Produces: `ModelRunnerOutput(logits: Tensor, sampling_seqs: list[Sequence], sampling_metadata: SamplingMetadata)` (`logits` is `(len(sampling_seqs), vocab)` in the model dtype; zero rows are allowed); `ModelRunner(model: PagedCausalLM, kv_cache: KVCache)` with `execute(scheduled: Sequence[ScheduledSequence]) -> ModelRunnerOutput`. It reads `seq.will_sample_this_step()` and never advances a sequence. Precondition: called right after `Scheduler.schedule()` (each block table already holds the step's tokens). The device is `model.device`. No Triton branch (S10): `block_tables` and `seq_lens` are not passed.

- [ ] **Step 1: tests** (tiny Qwen and tiny Gemma, FP32 CPU; an MPS twin of the first test, `device="mps"` explicit, tolerance measured on the machine). Build a real `Scheduler` over a scrambled `BlockAllocator` and drive `schedule()` by hand.
  - `test_runner_matches_paged_runner_and_hf`: a mixed step (an 11-token prefill, a decode, a 5-token chunk of a 9-token prompt that does not finish it; this test sets `max_num_batched_tokens=17` and its own `block_size=3`, the plan-wide 7 would chunk the first prefill) yields logits for exactly the sampling rows, in schedule order, equal to `PagedRunner.step` for the same work (`torch.equal`) and within a measured bound of `hf_last_logits`.
  - `test_slot_mapping_is_the_tail_of_context_slots`: spy on `model.forward` to capture `meta`; assert the invariant, int64, on the model device.
  - `test_mid_prompt_chunk_does_not_sample`; `test_step_with_no_sampling_row_runs`: all rows mid-prompt gives zero rows, the KV pool is written, no exception.
  - `test_runner_does_not_advance_sequences`: `num_computed_tokens` unchanged.
  - `test_sampling_metadata_rows_follow_sampling_seqs`: mixed greedy and seeded `SamplingParams`.
- [ ] **Step 2:** run; FAIL. **Step 3: implement.** **Step 4:** run (CPU, then MPS). Mutants: logits index `chunk` instead of `chunk - 1`; every sequence sampled; slot mapping from the first `q` slots; sampling rows in reverse order.
- [ ] **Step 5: commit** `feat: model runner builds the flat batch (S07, #10)`.

---

### Task 6: `LLMEngine` construction, sizing, `add_request`, generators

**Files:** Create `nanoserve/engine/llm_engine.py` (construction, `add_request`, `abort_request`, `has_unfinished`; `step` is Task 7); Test `tests/test_engine_setup.py`.

**Interfaces:**
- Consumes: Tasks 1, 4, 5; `build_model`, `Tokenizer`, `compute_num_kv_blocks`, `SchedulerPolicy.from_engine_config`, `make_generator`.
- Produces:
  - `NON_CUDA_KV_BUDGET_BYTES = 2 * 1024**3`.
  - `EngineGenerators(engine_seed: int, device: str)` with `for_rows(rows: Sequence[tuple[str, SamplingParams]]) -> list[torch.Generator]` and `release(request_id: str) -> None`, the contract of `tests/test_sampler.py::EngineGenerators` (shared generator from `make_generator(engine_seed, device)`; own generator created once per `params.seed is not None`, cached by request id; no truthiness test). A property `num_cached` for tests.
  - `EngineError(RuntimeError)`.
  - `LLMEngine(config: EngineConfig)`; attributes `config` (the resolved copy), `model`, `model_config`, `model_path`, `tokenizer`, `eos_token_ids: tuple[int, ...]`, `max_model_len`, `allocator`, `kv_cache`, `scheduler`, `runner`, `output_processor`, `generators`.
  - `_seqs` (request id to live sequence, kept until the request finishes or is aborted); `add_request(prompt: str | None = None, sampling_params: SamplingParams | None = None, request_id: str | None = None, prompt_token_ids: list[int] | None = None) -> Sequence`: exactly one of `prompt` and `prompt_token_ids` (else `ValueError`); `prompt` is encoded with `add_special_tokens=True` (Gemma gets one BOS); `sampling_params=None` means `SamplingParams()`. Order: build the `Sequence` (validates ids), check ids and `stop_token_ids` against `vocab_size`, `scheduler.add_sequence` (`RequestTooLargeError`, duplicate id), and only then register the processor. Any failure changes nothing.
  - `abort_request(request_id: str) -> bool`: `scheduler.abort`, then release the generator and processor state; returns the scheduler's answer. Between steps only.
  - `has_unfinished() -> bool`.

- [ ] **Step 1: tests** (tiny Qwen and Gemma, CPU FP32 via `tiny_config`):
  - `test_max_model_len_resolution`: default is `max_position_embeddings` (256); explicit 64 is kept; 257 raises `ValueError`; the caller's config object is unchanged.
  - `test_kv_pool_sizing` (monkeypatches `llm_engine.NON_CUDA_KV_BUDGET_BYTES` to 1 MiB so CI does not allocate about 1.9 GB): explicit `num_kv_blocks` kept; with `None` the pool has `compute_num_kv_blocks(NON_CUDA_KV_BUDGET_BYTES, util, bytes_per_token, block_size)` blocks and the formula's `bytes_per_token` equals `engine.kv_cache.bytes_per_token()`. Real-weight CUDA branch is not tested (no CUDA); the test monkeypatches `torch.cuda.mem_get_info` and device `"cuda"` resolution only through a pure helper `_free_kv_bytes(device)` that the test calls directly.
  - `test_eos_ids_come_from_the_model_config`: `(11, 13)` for tiny Qwen (the tokenizer's id 1 is not in it), `GEMMA_GENERATION_EOS_TOKEN_IDS` for tiny Gemma (it contains id 1 and ids other than the tokenizer's); an `eos_ids=[]` checkpoint raises `ValueError` naming the checkpoint (the helper's both-files rewrite makes the list truly empty).
  - `test_rejected_request_leaves_no_state`: parametrized over oversize (`RequestTooLargeError`), prompt id 97, `stop_token_ids=[97]`, empty prompt, both/neither of `prompt` and `prompt_token_ids`, a live duplicate `request_id`: afterwards `scheduler.waiting`/`running`, `allocator.num_free_blocks`, `output_processor.num_registered` and `generators.num_cached` equal their values before.
  - `test_add_request_encodes_with_special_tokens_once`: tiny Gemma prompt gets no doubled BOS (a tokenizer fixture whose `post_processor` is a `TemplateProcessing` adding BOS, built in the test, shows what a doubled BOS would look like); chat-template ids are passed through unchanged.
  - `test_generators_contract`: port the assertions of `test_engine_wiring_example` against `EngineGenerators` (seed 0 own stream, shared engine stream, id reuse after `release`, no rebuild per call).
  - `test_abort_request_releases_everything`: (no `step()` yet) place a running request by calling `engine.scheduler.schedule()` and cache a generator by calling `engine.generators.for_rows(...)` by hand; abort a waiting and a running request; blocks freed, generator and processor state dropped, unknown id returns False, id reusable afterwards.
- [ ] **Step 2:** run; FAIL. **Step 3: implement.** **Step 4:** run. Mutants: tokenizer EOS used; only the first EOS id; `if seed:` truthiness; generator rebuilt on every `for_rows`; processor registered before the scheduler accepts; `abort_request` not releasing the generator; `max_model_len` taken from `config` unchecked.
- [ ] **Step 5: commit** `feat: LLMEngine construction, sizing and request intake (S07, #10)`.

---

### Task 7: `LLMEngine.step()`, the two gates, and the HF oracle

**Files:** Modify `nanoserve/engine/llm_engine.py`; Test `tests/test_engine.py` (engine fixture over `arch` in `qwen3`, `gemma3`; device `cpu` FP32 via `tiny_config`).

**Interfaces:**
- Consumes: Tasks 1 to 6.
- Produces: `LLMEngine.step() -> list[RequestOutput]` (`@torch.inference_mode()`), one output per sequence that sampled, plus error outputs (D8).

Step protocol (the contract, from `FakeEngine.step`): `schedule()`; an empty output returns `[]` (and if it is empty while `has_unfinished()` is true, raise `EngineError`: a scheduler bug becomes an error, not a hang); `runner.execute`; `generators.for_rows` for the sampling rows; `sample` (D8 on a non-finite row, in Task 7b); then `advance_computed()` on every scheduled sequence that was not aborted; then for each sampling row `process` and, when finished, `scheduler.free_finished(seq)`, `generators.release`, `output_processor.cleanup`, and drop it from `_seqs`, at once. Plain `int`s from `tokens.tolist()`. `log_step` per D9. `abort_request` uses `_seqs`.

Discovery helper `greedy_run(engine, prompt_ids, n)`: one run with `SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)` returning the ids and per-token texts. Data-driven tests pick their stop id or stop string from that run and **assert their preconditions** (`len(set(T[:4])) == 4`, `T[0] != T[1]`, and so on); the checkpoint seed and prompt are chosen by probing so they hold on both architectures, and the comment says so.

- [ ] **Step 1: tests.**
  - `test_stops_on_any_eos_id` (gate): `T` from `greedy_run(n=8)`; build a checkpoint with `write_tiny_engine_checkpoint(..., eos_ids=[a, T[3]])` (`a` an id not in `T`, which also keeps ids 11 and 13 out of the list); assert `engine.eos_token_ids == (a, T[3])` first; then `SamplingParams(temperature=0.0, max_tokens=8)` gives exactly `T[:4]` with reason `stop`; `ignore_eos=True` runs to 8 tokens; `stop_token_ids=[T[1]]` with `ignore_eos=True` stops after 2 tokens; a request whose output hits the tokenizer's id 1 (forced by an `eos_ids` list without it, via a wrapped `compute_logits` that makes token 1 the argmax for one step) does not stop.
  - `test_stop_string_across_deltas` (gate): `ignore_eos=True` discovery text `X`; pick `stop = X[i:i+3]` spanning at least two tokens (one token is one character here, so any 3 characters do; `X.find(stop) == i` asserted, no earlier occurrence); the concatenated deltas equal `X[:i]`; every cumulative emission is a prefix of `X[:i]` at every step (so no character of the stop string is ever emitted); reason `stop`. A second stop string equal to the last two characters of `X` minus its final character (a near miss at the end of a `max_tokens` run) leaves the full text emitted.
  - `test_engine_matches_hf_greedy`: FP32 CPU, three prompts together (lengths 11, 17, 5), `max_tokens=12`, `ignore_eos=True`, equal to `hf_greedy_ids`; the minimum top-1 versus top-2 logit gap over those steps is measured on this machine and asserted above 1e-3 (comment: machine and versions).
  - `test_chunked_prefill_equals_unchunked`: `max_num_batched_tokens=7` versus 64, FP32 CPU, same ids (CPU FP32 only; the comment names this Mac and Linux CI as the places it was measured).
  - `test_stops_after_one_sample_per_sequence_per_step`: no `RequestOutput` list from one step holds two outputs for a request.
  - `test_idle_step_returns_empty`; `test_step_raises_engine_error_if_schedule_is_empty_while_unfinished` (monkeypatched scheduler).
- [ ] **Step 2:** run; FAIL. **Step 3: implement `step()`.** **Step 4:** run; PASS. Mutants: `advance_computed` skipped for non-sampling sequences; `free_finished` missing; `will_sample_this_step` read after advancing; tokenizer EOS only; first EOS id only; a stop token's text emitted; `sample` called when no row samples.
- [ ] **Step 5: commit** `feat: LLMEngine step loop and the EOS and stop-string gates (S07, #10)`.

---

### Task 7b: Engine behavior under pressure

**Files:** Modify `nanoserve/engine/llm_engine.py` (failure path); Test `tests/test_engine.py` (continued) or `tests/test_engine_pressure.py` if `test_engine.py` passes 400 lines.

- [ ] **Step 1: tests** (tiny Qwen and Gemma, CPU FP32 unless stated):
  - `test_tight_pool_preempts_and_finishes_without_leaks`: `num_kv_blocks=9`, three requests (P 11, 17, 5; `temperature=0.0, max_tokens=8, ignore_eos=True`), at least one preemption observed (sum of `num_preempted` through a spy on `scheduler.schedule`), all finish within a step cap of 400, `allocator.num_free_blocks == 9`, `generators.num_cached == 0`, `output_processor.num_registered == 0`, `_seqs` empty; greedy ids equal the roomy-pool run (CPU FP32, measured, comment names the machine).
  - `test_step_protocol_no_hang_fuzz`: seeded (30 cases) random workloads: 1 to 5 requests, prompt length 1 to 20, `max_tokens` 1 to 9, chunk 4 to 9, random `stop_token_ids` and `stop` strings, a random abort between steps; the pool is drawn from 9 to 20 and then raised to the largest drawn worst-case block count `ceil((P+M-1)/3)` so every request is admissible (rejection is Task 6's test); a hard step cap; after every step `allocator.num_used_blocks == sum(table.num_blocks)` over live sequences; at the end the pool is full and every cache is empty.
  - `test_nonfinite_row_fails_only_that_request` (D8): wrap `model.compute_logits` to put a NaN in the row of one chosen request for one step; that request ends `FINISHED_ABORTED` with `finish_reason == "error"`, `RequestOutput.token_id is None`, no token was appended, its blocks are free, its generator is released; the other requests produce the same ids as a run without the fault; a wrapper that returns NaN for every row fails all of them and the step returns only error outputs; a row of `-inf` entries with a finite maximum is not failed; a `ValueError` from `sample` with all-finite logits (monkeypatched) propagates.
  - `test_seed_zero_request_has_its_own_stream`, `test_unseeded_streams_follow_the_engine_seed`: engine seeds 0 and 0 give identical unseeded output (and equal the draws of `make_generator(0, "cpu")` over the same logits rows), seeds 1234 and 5678 differ; a seed-0 request equals itself on engines with seeds 1234 and 5678 and is not seed-1234's stream (a mutant `if seed:` fails the first, a shared generator fails the second).
  - `test_seeded_request_is_reproducible_given_the_same_logits_row`: the same seeded request alone twice gives the same ids; the docstring says "given the same logits row" (HANDOFF risk 13); no claim about batch neighbours.
  - `test_abort_between_steps`: abort a running request after one step; the next `schedule()` does not raise; its blocks are free; its generator and processor state are gone; the id is reusable.
  - `test_log_step_does_not_sync`: with DEBUG off `torch.Tensor.item` is never called by `step`; with DEBUG on the record fields are ints and floats.
  - `test_engine_runs_on_mps` and `test_tight_pool_mps_without_leaks` (`mps`, explicit `device="mps"`, default dtype) are the only MPS engine tests besides Task 7's gates: they check completion, a full pool, empty caches and a set `finish_reason`, and make no id-equality claim across devices or batch shapes (BF16 on MPS is batch dependent).
- [ ] **Step 2:** run; FAIL. **Step 3: implement the failure path and anything the fuzz finds.** **Step 4:** run CPU then `-m "mps and not parity"`. Mutants: `free_finished` or generator release missing on abort or on finish; the error row aborted after `advance_computed`; healthy rows dropped on a fault; a token appended before the fault check; engine seed handled with `if seed:`; `isfinite(x).all(-1)` instead of the max rule.
- [ ] **Step 5: commit** `feat: engine failure handling and pressure tests (S07, #10)`.

---

### Task 8: `LLM` front end and package exports

**Files:** Modify `nanoserve/engine/llm_engine.py`, `nanoserve/engine/__init__.py`, `nanoserve/__init__.py`; Test `tests/test_llm.py`; `tests/test_package.py` and `tests/test_imports.py` must still pass.

**Interfaces:**
- Produces: `LLM(model: str = "Qwen/Qwen3-0.6B", **engine_kwargs)` (`EngineConfig.from_env(model=model, **engine_kwargs)`; `LLM.engine`); `LLM.generate(prompts: list[str], sampling_params: SamplingParams | list[SamplingParams] | None = None) -> list[str]`; `LLM.chat(messages_list: list[list[dict[str, str]]], sampling_params=None) -> list[str]` (ids from `Tokenizer.apply_chat_template`, no second BOS). Text is the concatenation of the step deltas. On an error finish, `generate` first drains the engine (steps to completion or aborts the rest) and then raises `EngineError` naming the request ids, so the engine is reusable. The `LLM` docstring states D12. Tests build `LLM` with `model=<checkpoint path>`, `device="cpu"`, `dtype=torch.float32`, `block_size=3`, `num_kv_blocks=40`, `seed=1234` and explicit `max_tokens`, so no `NANOSERVE_*` variable and no MPS auto-pick reaches them.
- `nanoserve.engine` exports `LLMEngine`, `LLM`, `RequestOutput`, `OutputProcessor`, `ModelRunner`, `ModelRunnerOutput`, `EngineGenerators`, `EngineError` plus the sampler names; `nanoserve.__all__` is `LLM`, `LLMEngine`, `EngineConfig`, `SamplingParams`, `RequestOutput`, `__version__`.

- [ ] **Step 1: tests.** `test_generate_returns_texts_in_prompt_order` (the first prompt finishes last); `test_generate_text_is_the_concatenated_deltas` (stop string case: the text never contains the stop string); `test_generate_per_prompt_params_and_length_mismatch_raises`; `test_generate_is_atomic`: the third prompt is oversize, the call raises `RequestTooLargeError`, and afterwards the engine has no waiting or running sequence, a full pool, and no cached generator or processor state; `test_chat_uses_the_template_ids` (tiny tokenizer's `CHAT_TEMPLATE`); `test_generate_raises_engine_error_after_draining` (a NaN fault in one request: `EngineError` names it, `has_unfinished()` is False, a following `generate` works); `test_package_exports`; the existing `test_import_without_triton` still passes (nothing initializes CUDA at import).
- [ ] **Step 2:** run; FAIL. **Step 3: implement**; `generate` aborts the requests it already added when a later `add_request` raises, then re-raises. **Step 4:** run the full fast gate. Mutants: results in finish order; text from `decode(output_ids)`; no rollback on a failed add; raising before draining.
- [ ] **Step 5: commit** `feat: LLM offline front end and package exports (S07, #10)`.

---

### Task 9: Golden regression (real models, CPU and MPS)

**Files:** Create `scripts/record_golden.py`, `tests/test_golden.py`, `tests/golden/*.json`; Modify `Makefile`.

**Controller steps first (not delegated):** choose the prompt set and `max_tokens` by measurement on this Mac, then hand the fixed list to the implementer. Per model: three short text prompts, one prompt longer than two blocks and longer than `max_num_batched_tokens` (chunked), one chat case (messages) that ends on an EOS id within its `max_tokens` (Qwen3: add `/no_think` to the user message if the template honors it, otherwise a short answer; Gemma: its `<end_of_turn>` id 106 is the not-first, not-tokenizer-EOS case), and for Gemma one prompt of about 600 tokens (past the 512 window). Record the chosen prompts and the measured times in the commit body.

**Interfaces:**
- `scripts/record_golden.py --model {Qwen/Qwen3-0.6B,google/gemma-3-1b-it} --device {cpu,mps}` writes `tests/golden/<model with "/" as "__">.<device>.<dtype>.json`: `{"model", "device", "dtype", "torch", "transformers", "machine_note", "max_tokens", "engine": {"block_size", "max_num_batched_tokens", "num_kv_blocks", "seed"}, "batch": "all cases submitted together", "hf_match_len", "cases": [{"name", "messages" or "prompt_text", "prompt_token_ids", "output_token_ids", "finish_reason"}]}`. dtype is `default_dtype(device)` (FP32 on CPU, BF16 on MPS). Greedy, one engine, all cases submitted together, `block_size=16`, `max_num_batched_tokens=256`, `seed=1234`. Each (model, device) pair is recorded twice and the script refuses to write unless both runs give identical ids. For CPU FP32 the script also runs HF `generate(do_sample=False)` (with its KV cache, so it is not O(n²)) and stores `hf_match_len`, the number of leading ids all cases share with the engine (a case that diverges before 12 tokens is reported and the controller replaces the prompt).
- `make test-golden`: `uv run pytest -m "parity and not cuda" -rs tests/test_golden.py`.

- [ ] **Step 1: write the recorder and the tests, record on the Mac.** Tests (parity-marked; a missing checkpoint or golden file is a setup error with the command, not a skip; MPS cases carry `mps`):
  - `test_golden_ids_match` per model and device: re-tokenize each prompt (`messages` through `apply_chat_template`) and assert it equals the stored `prompt_token_ids` (tokenizer drift), run the engine on the stored ids in the recorded configuration, assert exact id equality and `finish_reason`.
  - `test_chat_case_stops_on_an_eos_id`: the chat case's last id is in `model.config.eos_token_ids`, not the first of the list for Gemma, and not in the output before it, with reason `stop`.
  - `test_gemma_prompts_have_one_bos`: the stored ids start with exactly one BOS id, for the text and chat cases.
  - `test_engine_matches_hf_greedy_fp32_cpu`: engine versus the stored `hf_match_len` prefix of an HF `generate` run (CPU FP32).
  - `test_golden_files_cover_every_case` (CI-safe, no `parity`): the four files exist, parse, hold the schema's keys, and every case has non-empty ids; this is the one golden test that runs in CI.
- [ ] **Step 2:** run the recorder for four (model, device) pairs, then `make test-golden`, `make test-mps`, `make check`. Record the golden test time. **Step 3: commit** `test: golden greedy ids on CPU and MPS (S07, #10)`; the body lists the machine, torch and transformers versions, `hf_match_len` per model, and the mutants (a changed id in a golden file; recording with BOS doubled; recording with the tokenizer EOS only) and the test that failed for each.

---

### Task 10: Cleanup, docs, PR

Controller task (not delegated).

- [ ] One cleanup pass over the minors collected in the ledger; `ruff check` and `ruff format`; `make check`; `make test-mps`; `make test-golden`.
- [ ] Open the PR first (title `feat: engine step loop and golden regression (S07, #10)`, "Closes #10") to learn its number; update `docs/progress.yml` (S07 `in_progress` with the PR number; the close-out PR sets `done`); `uv run python scripts/readme_sync.py`; commit.
- [ ] Independent Opus review (high): give it only the diff, issue #10's acceptance criteria and this plan's Review Focus; post as `Automated review (Claude Opus)`; fix or answer every finding; a scoped re-review. Ask Sourav to merge.
- [ ] Close-out PR (`docs/10-s07-handoff`, "Refs #10"): rewrite `docs/HANDOFF.md` (merged, test counts, measurements, mutants, decisions D1 to D11 and rulings, interface notes for S08 to S10, risks and to-dos, next session S08); S07 `done`; `readme_sync`; ask Sourav to merge; save non-obvious facts to memory.

## Self-review against the spec

- Gate `test_stops_on_any_eos_id`, `test_stop_string_across_deltas`: Task 7; golden ids: Task 9. Design row #9 stop-string and EOS fixes: Tasks 1, 4, 7. Section 10 regression rule (per device and dtype, regenerated only on purpose): Task 9.
- HANDOFF S07 items: sizes and lengths (D4, D5, Task 6); `Sequence` location (D1); `check_stop` widening (Task 1); free_finished, protocol order, plain ints (Task 7); aborts (Tasks 6 and 7b); sampler wiring (Tasks 6 and 7b) and the `ValueError` conversion (D8, Task 7b); `AttentionMetadata` (Task 2); detokenizer flush and delta-built text (Tasks 4 and 8), the held-window cap and mid-glyph token-id prompt (deferred to S08, D7); BOS (Tasks 6 and 9); load-once (the engine builds the model once in `__init__`); `log_step` (D9); S06 to-do 5 (HTTP) is S08.
- Types: `RequestOutput.token_id: int | None`, `OutputProcessor(tokenizer, eos_token_ids)`, `ModelRunner(model, kv_cache)`, `EngineGenerators(engine_seed, device)`, `LLMEngine.add_request(...)` agree across tasks 4 to 8; `_seqs` (D8) is declared in Task 6 and used in Tasks 7 and 7b.
