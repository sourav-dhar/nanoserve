# Handoff

State as of 2026-12-05: S01 to S07 are done and merged. Next is S08.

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
  Qwen3-0.6B. Its close-out PR #43 (`Refs #6`) rewrote this file and set S04 to done.
- S05 merged as PR #44 (squash commit `1727947`) and closed issue #7: Gemma 3 1B with a real
  sliding window (the window in the reference paged attention, the Gemma config and layer
  functions, a shared `PagedCausalLM` base class, `Gemma3ForCausalLM`, the gated-download
  message), with Hugging Face parity on both real models. Its close-out PR #45 (`Refs #7`)
  rewrote this file and set S05 to done.
- S06 merged as two PRs. PR #46 (squash commit `90e1905`) closed issue #8: the scheduler (the
  policy, the sequence state machine, admission control, and `schedule()`). PR #47 (squash commit
  `49cd96e`) closed issue #9: the batched sampler with per-request seeds. Its close-out PR #48
  (`Refs #8, #9`) rewrote this file and set S06 to done in `docs/progress.yml`.
- S07 merged as PR #49 (squash commit `c05b735`, 2026-12-05) and closed issue #10: the engine
  step loop (`ModelRunner`, `OutputProcessor` with stop-string hold-back, `LLMEngine`, and the
  offline `LLM`), the widened `check_stop`, `AttentionMetadata.from_context_slots`, and golden
  greedy ids for both real models on CPU and MPS. This close-out PR #50 (`Refs #10`) rewrites this
  file and sets S07 to done in `docs/progress.yml`.
- Test counts on `main` at `c05b735` (this branch adds docs only), run for this PR on the Apple M6
  (torch 2.15.0, transformers 5.22.2), next to the S06 baseline at `4bde3ff` (the S06 close-out
  commit), which was run in a scratch worktree with `uv run --extra dev` (pytest lives in the
  `dev` extra):

  | Command | S06 baseline (`4bde3ff`) | S07 (`c05b735`) |
  |---|---|---|
  | `make test` (`not mps and not cuda and not parity`) | 1174 passed, 1 skipped, 298 deselected in 7.57 s | 1662 passed, 1 skipped, 317 deselected in 13.01 s |
  | `make test-mps` (`mps and not parity`) | 273 passed, 1 skipped, 1199 deselected in 4.68 s | 280 passed, 1 skipped, 1699 deselected in 5.37 s |
  | `make test-golden` (`parity and not cuda`, `tests/test_golden.py`) | does not exist | 12 passed, 6 deselected in 32.34 s |
  | `make test-parity` (`tests/test_parity.py`) | 24 passed, about 39 s (S06 handoff) | 24 passed in 37.03 s |

  - `make check` passes at `c05b735` (lint, format, the 1662-test run in 11.12 s, and the README
    check). S07 adds 488 tests to the CPU gate and 7 to the MPS gate. The 317 deselected are the
    281 MPS tests (280 passed and 1 skipped), the 24 parity tests, and the 12 golden tests (S06:
    274 and 24). The CPU skip is the sampler's wrong-device-generator case, which needs a second
    device type; the MPS skip is the float64 sampler case (MPS has no float64).
  - The 24 parity tests are 2 models x (3 first-token cases + 1 greedy decode) x 2 devices, plus
    the Gemma window tests (3 prefill lengths + 1 long decode) x 2 devices.
- The S03 GQA regression was proven: with the fix reverted to `key.shape[2]`, 13 of the 16
  selected attention tests fail with a matmul shape error. The 3 that pass are the group size 1
  cases, where the wrong axis gives the same answer.
- The S05 measured differences against Hugging Face (FP32, max absolute difference over the full
  vocabulary; HF runs eager on the same device as our model), from the task 8 and PR fix-wave
  reports and the comments in `tests/test_parity.py`, on Apple M6, torch 2.15.0, transformers
  5.22.2. Every tolerance is the smallest one-digit number at least 10 times the measurement
  (plan rule R11), and a measured 0 is asserted with `torch.equal` (shown as 0). Both models were
  also run again for S06: all 24 cases pass inside these tolerances.

  | Case | CPU measured | MPS measured | Tolerance (CPU / MPS) |
  |---|---|---|---|
  | Qwen3 "The capital of France is" (5 tokens) | 0 | 1.14e-5 | 0 / 2e-4 |
  | Qwen3 "Hello" (1 token) | 0 | 0 | 0 / 0 |
  | Qwen3 75-token paragraph | 0 | 3.10e-5 | 0 / 4e-4 |
  | Qwen3 prefill and 5 greedy decode steps (max) | 4.48e-5 | 4.58e-5 | 5e-4 / 5e-4 |
  | Gemma "The capital of France is" (6 tokens, BOS first) | 0 | 9.5e-6 | 0 / 1e-4 |
  | Gemma `[BOS]` alone (1 token) | 0 | 0 | 0 / 0 |
  | Gemma 76-token paragraph | 0 | 2.86e-5 | 0 / 3e-4 |
  | Gemma prefill and 5 greedy decode steps (max) | 7.39e-5 | 4.39e-5 | 8e-4 / 5e-4 |
  | Gemma window, 512 tokens | 0 | 1.17e-4 | 0 / 2e-3 |
  | Gemma window, 513 tokens | 0 | 4.67e-5 | 0 / 5e-4 |
  | Gemma window, 640 tokens | 0 | 3.34e-5 | 0 / 4e-4 |
  | Gemma 640-token prefill and 3 decode steps (max) | 5.34e-5 | 1.030e-4 | 6e-4 / 2e-3 |

  - The Qwen CPU first-token tolerances were 3e-4 in S04 (measured 2.8e-5, 0, 2.4e-5) and are now
    exact 0. The cause: `hf_last_logits` now passes `logits_to_keep=1`, so HF projects one row
    exactly as our model does, where S04's HF projected every position. R11 (a measured 0 is
    asserted with `torch.equal`) outranked the plan's "S04 numbers verbatim"; nothing was
    loosened. The Qwen MPS tolerances are unchanged. The 1-token Qwen case in S04 was already 0.
  - The CPU exact 0 covers every prefill and window case. CPU decode is not exact (the cached KV
    against HF recomputing the whole sequence), which is why the decode rows carry a bound. The
    prefill cases were identical on 1, 2, and 8 threads; the long decode and greedy decode
    were measured at those thread counts too (cleanup report item 24).
  - The exact 0 is machine-specific: Apple M6, torch 2.15.0, transformers 5.22.2. The Linux CI
    runner passes the tiny-model exact-0 cases but does not run parity.
  - The MPS long-decode maximum is 1.030e-4 unrounded; a reviewer used the rounded 1.0e-4 and
    asked for 1e-3. The unrounded number gives 2e-3, so the tolerance stays.
  - The tiny-model tolerances (Gemma and Qwen3) are in the comment next to each constant in
    `tests/test_gemma3.py`, `tests/test_qwen3.py`, `tests/test_layers.py`, and
    `tests/test_paged_attention.py`. After the fix wave the CPU tiny-model prefill cases are
    exact 0 for both models. The attention window cases against the dense oracle are
    4.77e-7 on CPU and MPS (atol 5e-6), and 0 for window 1 (`torch.equal`).
- S05 mutants checked (each applied alone, seen failing, then reverted):
  - On the real Gemma model (CPU, the window tests; the failure size is the maximum difference
    at 512 / 513 / 640 tokens):
    - Window ignored: 512 passes (a window of 512 drops nothing at 512 tokens), 513 fails by
      0.235, 640 by 8.15.
    - Window 511: fails at all three, by 0.849 at 512 down to 0.0458 at 640.
    - Window 513: 512 passes, 513 fails by 0.235, 640 by 0.0393 (the weakest case, one extra
      non-BOS key, still about 65 times the long-decode tolerance).
    - One theta for all layers: 25.5 / 13.6 / 8.39.
    - `layer_types` all full: 25.5 / 14.4 / 7.78.
    - The attention-scale mutant cannot show on the real 1B, because `query_pre_attn_scalar` and
      `head_dim` are both 256; the tiny checkpoint (scalar 24, `head_dim` 16) owns that case.
  - On the tiny Gemma model (25 mutants, none survived): window ignored, window plus or minus
    one, local or global theta everywhere or swapped, `head_dim ** -0.5` scale, no embedding
    scale, post-attention or post-feedforward norm dropped or swapped or moved after the
    residual, layer types derived with pattern 6, 2, or 3, Qwen3-style final or input norm,
    QK-Norm dropped or moved after RoPE or only one of the two, a hard-coded `rms_norm_eps`, and
    rope chosen by layer index. Each failed at least the prefill, chunked, row-selection, and
    layer-types tests.
  - On attention (4): mask one key too few, one too many, the wrong key axis, window ignored.
  - On the layers (4): `1 + weight` dropped, Qwen3 op order in BF16, exact GELU instead of tanh,
    embedding scale kept in float32 (fails the BF16 case only).
  - On the loader: layer types always derived, a wrong pattern formula, the local theta read from
    the global location, a tied default of false for Gemma, Qwen3 accepting sliding layers, and
    the private `_sliding_window_pattern` read (the Task 4 report lists the rest). On the
    script: dropping the no-weights check, printing the token, catching every exception.
  - On the base class: the pool layer-count check disabled (fails the two cache tests).
  - In the cleanup and fix waves: a window of one key too few against a window equal to the
    context, `approximate="none"` GELU, a norm output scaled by `1 + 1e-6 * i` (the MPS prefill
    independence test now catches it), an attention output scaled by `1 + 2e-7` (the all-full
    versus HF test now catches it), and `number == math.inf or number <= 0` (a NaN
    `query_pre_attn_scalar`).
- S06 evidence, from the session ledger, the task and fix-wave reports, the two PR reviews, and
  the comments in `tests/test_sampler.py` (scheduler counts are from the PR #46 fix-wave report;
  sampler measurements are on Apple M6, torch 2.15.0).
  - Reviews, all Opus at high effort:
    - The plan review found 19 findings (1 blocker, 5 major, 13 minor) and none were rejected;
      all were folded into the plan before any code. The blocker: the A2 test data contradicted
      itself, and became two fixtures, one where the model length binds and one where the pool
      does. The majors added the hand-built resident-cap test, the chunking-off budget case and
      the liveness checks in `check_invariants`, the pre-queued request in the preempt-queue
      test, top-k then top-p on the renormalized survivors, and the per-group slice pipeline for
      seeded batch invariance with an MPS test at 151936 columns.
    - Tasks A1, A2, A3, B1, and B2 each had their own task review, all clean (0 Critical, 0
      Important). The ledger records no separate review of A4 (ruled: the PR review covers it)
      or of B3.
    - The PR #46 review: approve with fixes, 9 minor findings, no blocker. One fix wave
      (`b9389b3`) fixed findings 1, 3, 4, 6, 7, 8, and 9: the "invariant broken" `RuntimeError`
      no longer loses the oldest sequence (it goes back to the front of `running` before the
      raise); a test that the second-oldest sequence needing a block evicts the newest, not
      itself; `SchedulerPolicy` frozen; plan rule labels removed from comments; fixture numbers
      stated once; the random-workload test widened; the dead zeroing loop limited to
      `running`. Findings 2 and 5 were deferred by ruling (see the S06 decisions). The scoped
      re-review approved, with 2 cosmetic nits.
    - The PR #47 review: approve with fixes, 8 minor findings, no blocker. One fix wave
      (`94621f8`) fixed findings 1 (the float dtype whitelist), 2 (a test that temperature is
      applied before top-p), 3 (a false MPS comment, now a measurement), 4 (numbers in comments
      that nothing pinned), 5 (negative temperature rejected), 8 (the missing separation
      assertion), and the dead helpers of 7. Finding 6 and the rest of 7 were deferred by
      ruling. The scoped re-review approved, with 3 nits; the two stale comments and a
      sub-claim were fixed in a comment-only follow-up commit.
  - Mutants (each applied alone, seen failing, reverted):
    - A1: 7 mutants, all killed (`last_token_id` always the prompt's last token, `tokens_at`
      without the range check, the empty-prompt check removed, a `bool` accepted as an id,
      `reset_for_recompute` without the table check, `"swap"` accepted, `check_stop`
      overwriting a finished status).
    - A2: 16 mutants, all killed: `>=` for `>` in each of the three admission checks, each
      check removed alone, `P + M` for `P + M - 1`, the chunking-off rule skipped, the
      prompt-only quantity used with preemption on, state changed before the checks (two), the
      duplicate-id check removed, and four `abort` and `free_finished` mutants. "Status set
      before the checks" would have survived at first, because a fresh sequence is already
      WAITING; an assertion that a refused sequence keeps its status kills it.
    - A3: 14 mutants, all killed (victim is the oldest, `waiting.append` in `_preempt`, the
      head skipped, the chunking-off budget clamp, the resident cap counted on scheduled
      sequences, the worst-case reservation removed, the Phase A pre-check removed, Phase B
      after a preemption, the oldest allowed to preempt itself, and more). Two first attempts
      were not real mutants (one kept the `break`s, one was masked by the reservation) and
      were redone.
    - A4, against the property test alone: the reservation, the Phase A pre-check, the
      chunking-off clamp, and Phase B after a preemption are caught (the last only after a
      check that a step that preempted admits nobody was added). Two survive by design:
      "oldest allowed to preempt itself" (unreachable on a valid workload, so
      `test_oldest_cannot_preempt_itself_raises` owns it) and the resident cap (the
      reservation hides it, so `test_max_num_seqs_is_a_resident_cap` owns it). In the PR #46
      fix wave, adding `and is_oldest` to the eviction loop survived every test until
      `test_second_oldest_needing_a_block_evicts_the_newest_not_the_oldest` was written.
    - B1: 16 mutants. 2 survive because they cannot be observed: the greedy test `<= 0.0` for
      `== 0.0` (a validated temperature is never negative), and the upper clamp on the
      temperature inside `sample` (it changed no result even before the max subtraction, and
      it is unreachable now; it stays because the plan named it).
    - B2: 7 mutants. Running the sort, softmax, and cumulative sum on the whole stochastic
      batch and drawing per group changes no token (0 of 400 on MPS and 0 of 400 on CPU,
      `top_p` 0.9, although the MPS cumulative sums differ by up to 2.4e-7), so a white-box
      spy test on `_truncate_sorted` owns it (it asserts the row counts `[2, 2, 1]`, one slice
      per generator group). `manual_seed(abs(seed))` cannot be told apart at `-2**63`
      (`abs(-2**63) == 2**63`); the seeds -1 and -5 catch it.
    - B3 and the PR #47 fix wave: the max subtraction removed fails 2 tests on both devices (4
      failures); the meta finiteness check removed fails all 24 cases; top-k and top-p
      exchanged between two rows passes the old mixed-batch test and fails the new one; the
      dtype check back to `is_floating_point()` fails `[cpu-logits-float64]`; truncating before
      dividing by the temperature fails `test_temperature_is_applied_before_top_p` (the only
      test that does); `release` doing nothing, and `if not params.seed` in the wiring
      example, both fail the wiring test.
  - Scheduler fuzz: the A3 task reviewer ran 110,000 random configurations (preemption and
    chunking on and off, aborts, late arrivals) and the PR #46 reviewer ran 20,000 random
    workloads (block size 1 to 16, pool 1 to 20 blocks, token budget 1 to 512, `max_num_seqs`
    1 to 32, `max_model_len` 5 to 10,000, up to 3 aborts) through `FakeEngine` with
    `check_invariants` on every step: 0 failures in both (no hang, no leaked block, no empty
    schedule with work queued, no `OutOfBlocksError`). The A3 implementer's own run was 4000
    configurations with 307 runs that preempted, also 0 failures. The fix-wave re-review ran
    5,000 random hand-built states, 1,742 of which raised the "invariant broken" error, and
    every one left consistent queues, block counts, and abortable sequences.
  - The in-repo random-workload test (`test_random_workloads_always_complete_without_leaks` in
    `tests/test_scheduler_schedule.py`): block size 1 to 6, pool 3 to 16 blocks, token budget 1
    to 64, `max_model_len` 8 to 200, 400 seeds (100 per combination of preemption and
    chunking). One run: 63 cases skipped (every request was rejected; the test asserts fewer
    than a fifth), 1741 requests accepted, 1129 rejected, 175 preemptions, 129 aborts, about
    0.05 s. A 1000-seed trial (848 ran, 4474 accepted, 2796 rejected, 550 preemptions, 321
    aborts) found no failure. Before the PR #46 widening the test ran 57 of 60 cases.
  - Sampler statistical tolerances (`tests/test_sampler.py`, 40000 rows per case). A tolerance
    is the larger of 10 times the measured deviation and 5 sigma of the binomial at the most
    likely token, rounded up to one digit, and each test asserts that its wrong variant lies at
    least `SEPARATION = 4` tolerances from the right answer. The draws are deterministic on the
    Apple M6 with torch 2.15.0, and B3 re-measured every number below on CPU and MPS (all
    matched the comments). The top-k row covers k = 2 and four keep-everything cases, and the
    top-p row covers p = 0.6 and the full vector:

    | Test (seed) | Worst p, 5 sigma | Measured CPU / MPS | Tolerance CPU / MPS |
    |---|---|---|---|
    | Temperature (6151) | 0.506, 0.0125 | 0.00257 / 0.00135 | 0.03 / 0.02 |
    | Top-k (7283) | 0.668, 0.0118; 0.423, 0.0123 | 0.00176 / 0.00287 | 0.02 / 0.03 |
    | Top-p (3917) | 0.6875, 0.0116; 0.55, 0.0124 | 0.00248 / 0.00175 | 0.03 / 0.02 |
    | Temperature 1e300, top_k 3 (5501) | 1/3, 0.0118 | 0.00172 / 0.00457 | 0.02 / 0.05 |

    - Wrong variants, as distances from the right distribution (and in tolerances, CPU / MPS):
      temperature ignored 0.159 (5.3 / 7.9); top-k cut ignored 0.246 (12.3 / 8.2); no nucleus
      0.1375 (4.6 / 6.9), and a one-token nucleus 0.3125; dividing by the temperature 1.0
      instead of 1e300 gives a largest distance from a third of 0.265 (13.2 / 5.3).
    - The plan asked for a wrong variant at least 10 tolerances away. That is unreachable at
      40000 rows for the fixed logits (0.159 and 0.1375 are the largest separations those
      vectors allow), so the rule became 4 tolerances (see the S06 decisions). B3 corrected two
      comments: the top-k separation factors were swapped between the devices, and the thirds
      numbers were wrong (the right ones are 0.598, 0.269, 0.133, and 0.265).
    - The seeded-stream tests compare whole 12-step streams. The largest probability any
      single token has in the rows B2 used is 0.0935 (the test bound is `COLLISION_BOUND =
      0.1`), so two independent streams agree over 12 steps with probability at most 1e-12.
  - Probes (CPU and MPS, torch 2.15.0, from the plan and its review):
    - Negative seeds: `s` behaves as `s + 2**64`; seeds outside `-2**63` to `2**64-1` raise
      `ValueError` in torch; a `bool` or `float` seed raises `RuntimeError` in torch (our
      `make_generator` raises `ValueError` for all of these, and for `None` and `str`).
    - `torch.multinomial` rejects NaN, infinity, and all-zero rows: `RuntimeError` on CPU,
      `AcceleratorError` on MPS. A CPU generator with MPS probabilities raises
      `RuntimeError`. `argmax` and `max` propagate NaN on both devices.
    - A batched `multinomial` equals row-by-row calls on one generator on CPU, and the plan
      probe found it does not on MPS. For the order test's own scenario (64 columns, 4 rows,
      12 steps) the two are equal on MPS too; that is a measurement, not a torch guarantee.
    - The cumulative sum of one row inside an (8, 151936) batch differs from that row alone by
      up to about 4e-7 on MPS (3.6e-7 for the softmax of sorted scale-1 normal logits against
      batches of 2 to 16 rows; 2.4e-7 for the scale-0.5 rows of the seeded test), and is
      bitwise equal on CPU and at 64 columns. Softmax rows are batch-invariant on both.
    - An exclusive cumulative sum can round to 1.0 for the tail of a row, so `cumulative -
      probs >= 1.0` can drop tokens of probability below about 6e-8; that is why `top_p >=
      1.0` skips the cut.
    - `1e34 / 1e-5` overflows to infinity in float32, which is why scaling subtracts the row
      maximum first.
    - A finite float64 value outside the float32 range becomes infinity after `.float()`, then
      NaN in the softmax, and `multinomial` raises after an earlier group has drawn: this is
      the PR #47 review's repro, and why only float32, float16, and bfloat16 are accepted.
- S07 evidence, from the session ledger, the task, cleanup, and fix-wave reports, the two PR
  reviews, and the comments in the tests (Apple M6, torch 2.15.0, transformers 5.22.2; the
  Linux CI runner runs the tiny-checkpoint tests only).
  - What merged: plan `docs/superpowers/plans/2026-12-05-s07-engine-step-loop.md`; code in
    `nanoserve/engine/{model_runner,sequence,llm_engine}.py` (new), `nanoserve/engine/__init__.py`
    and `nanoserve/__init__.py` (exports); golden ids in `tests/golden/` (four JSON files); the
    tests `tests/test_{engine,engine_pressure,engine_setup,engine_helpers,llm,model_runner,
    output_processor,golden}.py`, `tests/engine_helpers.py`, and additions to
    `tests/test_{sequence,paged_attention,package}.py`. The PR changed 29 files, 8766 lines added
    and 28 removed. Files outside the roadmap row, and why: `nanoserve/scheduler/request.py`
    (`check_stop` takes the EOS list; `mark_stop_string`), `nanoserve/attention/
    paged_attention.py` (`from_context_slots`, S03 to-do 3), `scripts/record_golden.py` (the
    recording must be reproducible), `Makefile` (`test-golden`), `tests/engine_helpers.py` (tiny
    checkpoints with a matching 97-id tokenizer), and the one-line type-hint change in
    `tests/model_helpers.py` (`PagedRunner` keys are `Hashable`).
  - Gates, all run on the Mac: `test_stops_on_any_eos_id` and `test_stop_string_across_deltas`
    (`tests/test_engine.py`), and the golden ids (`tests/test_golden.py`, `make test-golden`).
    Issue #10's three acceptance criteria are those three.
  - Reviews, all Opus at high effort. Tasks 1, 2, 3, 4, 6, 8, and 9 were clean at their first
    review. Tasks 5, 7, and 7b each had one Important finding and one fix round, then a clean
    re-review: Task 5, an MPS tolerance of 1e-5 where the measurement was exactly 0 (it is now
    `torch.equal`); Task 7, the Hugging Face oracle and the chunked-prefill test ran on a tied
    tiny Gemma that repeats one token (R4); Task 7b, no test pinned that healthy rows are
    re-sampled with their own generators after a fault. The whole-branch review (given only the
    diff, issue #10's criteria, and the Review Focus) found 0 Critical, 0 Important, and 9
    Minor, verdict merge. The fix wave (`4b4c863`) fixed minors 1, 2, 3, 5, 6, and 9; the
    scoped re-review found all six addressed. Minors 4, 7, and 8 were deferred (see the S07
    to-dos and rulings). The review's own checks: an 80-workload differential fuzz of batched
    against solo runs (greedy and seeded stochastic requests, stop strings, `ignore_eos`, pools of
    6 to 14 blocks, budgets of 3 to 9, `max_num_seqs` 1 to 5; 0 mismatches), and 12 random
    stop strings of 2 to 5 characters on real Qwen3 text (none leaked).
  - Mutants (each applied alone, seen failing, reverted), by task:
    - Task 1: 5, all killed (first list element only, `== last token`, `ignore_eos` not applied
      to the list, `mark_stop_string` leaving `length`, and overwriting an abort).
    - Task 2: 4, all killed on CPU and MPS (the first `q` slots, reversed sequence order, a slice
      one too wide, and one too narrow).
    - Task 3: 7 on the fixtures, all killed; one variant (the oracle reading row 0) is
      equivalent, because `logits_to_keep=1` leaves one row.
    - Task 4: 11 killed (no hold-back, no flush on `length`, matching in the delta only, matching
      before the flush text is added, stop not beating `length`, first stop instead of leftmost,
      `fail` emitting held text, the stop token decoded, no flush after a match, the shortest
      hold, `record_finish` removed). One survives as an equivalent mutant: holding a suffix
      that equals a whole stop string (`<=` for `<`), because such a suffix is already a match
      and is cut before the hold length is computed.
    - Task 5: 8 killed, plus 3 in the fix round (row offset from sampling lengths only, the
      `num_tokens` check removed, every sequence sampled).
    - Task 6: 12 killed (tokenizer EOS, first EOS id only, `if seed:`, a generator rebuilt per
      call, processor registered before the scheduler, abort without releasing the generator or
      the processor state, `max_model_len` unchecked, no vocabulary check, encode without special
      tokens, the caller's config mutated, the budget constant read at import).
    - Task 7: 7 killed (advance skipped for non-sampling rows, `free_finished` missing, advance
      before execute, tokenizer EOS only, first EOS id only, stop token text emitted, `sample`
      with no rows). The fix round added two sliding-window mutants against the Gemma oracle and
      chunked tests (window `None` on every layer; the window mask using the chunk-local row
      index): both fail the Gemma tests.
    - Task 7b: 13 killed with no survivor (no `free_finished`; no generator release on finish,
      failure, and abort; no processor cleanup on abort; the advance loop not skipping aborted
      rows; healthy rows dropped; token appended before the fault check; `isfinite(x).all(-1)`;
      `if seed:` for the engine and for the request; a failed request left in `_seqs` or not
      aborted in the scheduler). The fix round added two (healthy rows re-sampled with the shared
      generator, or with a misaligned generator list), both killed by
      `test_healthy_rows_are_resampled_with_their_own_generators`.
    - Task 8: 4 killed (finish-order results, text from `decode(output_ids)`, no rollback on a
      failed add, raising before draining; the last survived a first draft of its test).
    - Task 9: 3 killed (one id changed in a golden file; Gemma recorded with a doubled BOS; the
      recorder stopping on the tokenizer EOS only). The third survived its first test, which
      checked only the fresh engine run, so the test now checks the stored case too.
    - Cleanup pass: 15 killed (a wrong printable range, `itemsize` hard-coded, a conditional
      `kv_budget_bytes` field, the abort wrapper removed, generators keyed by seed, four fuzz
      mutants, and six recorder and golden-test mutants).
    - Fix wave: 2 killed (the processor decoding an EOS token; `step` not releasing a finished
      request's generator). The whole-branch review ran its own in a scratch copy: processor
      given only the first EOS id, the tokenizer EOS added to the list, no hold-back, held text
      dropped at finish, and the shared-generator re-sample.
  - The CPU tiny-model fuzz in the repo: `test_step_protocol_no_hang_fuzz` runs 30 seeded cases
    (aborts, one NaN row, a step cap of 400, block accounting after every step); the stop-string
    fuzz `test_stop_string_fuzz_with_stop_ids_and_held_chunks` runs 150 cases. A Task 4
    reviewer's own probe ran 5000 cases against the processor with 0 mismatches.
  - Model runner measurements (max absolute difference over the full vocabulary; 3 identical
    runs):

    | Against | CPU Qwen3 / Gemma | MPS Qwen3 / Gemma | Bound (CPU / MPS) |
    |---|---|---|---|
    | `PagedRunner` (a different block scatter) | 0 / 0 | 0 / 0 | `torch.equal` |
    | Hugging Face (FP32, eager, same device) | 1.8e-6 / 2.4e-6 | 3.1e-6 / 3.2e-6 | 3e-5 / 4e-5 |

    - The MPS file was run 8 times in all (3 measuring runs and 5 more in the fix round): every
      run was bit-equal to `PagedRunner`. The mixed batch is not bit-equal to Hugging Face on
      CPU, unlike the prefill-only cases of S05, so the CPU Hugging Face bound is not 0.
    - In the fix round, a CPU difference of up to 7.2e-7 appeared against `PagedRunner.step`
      for a non-sampling sequence between sampling ones, because `step` projects the chunk's
      row too (a 3-row head against a 2-row head). With the same head rows the difference is
      exactly 0, so that oracle projects the sampling rows only.
  - The HF oracle for the engine (tiny models, CPU FP32, `test_engine_matches_hf_greedy`): the
    smallest gap between the top-1 and top-2 logits along the greedy path over the oracle
    prompts is 0.0283 for Qwen3 and 0.0480 for the untied Gemma, so no rounding can flip a
    token; the three oracle prompts give 8, 7, and 6 distinct tokens (Qwen3) and 9, 7, and 8
    (Gemma) of 12, and the test asserts at least 6. The first gate prompts, on a tied Gemma,
    measured gaps of 0.0192 and 0.0764 and a Gemma that repeats one token: no tied checkpoint
    probed (0 of 600 runs) gave four distinct leading tokens, and the final review saw 0 of 24.
  - Golden ids (Qwen3-0.6B and Gemma 3 1B, CPU FP32 and MPS BF16). Every CPU case matches
    Hugging Face `generate(do_sample=False)` over its whole output, so `hf_match_len` is 24
    for both models (the shortest case is the Gemma chat, 16 ids). Block use in the recording:
    at most 72 blocks for Gemma and 33 for Qwen3 against a pool of 128, so nothing is
    preempted. MPS against CPU: the Gemma ids are identical in all six cases. Qwen3 departs at
    id 5 of `short-1` and at id 9 of `long-chunked` (BF16 against FP32); the review measured the
    FP32 top-1 to top-2 gaps at those two positions as 0.024 and 0.144, near-ties, so the
    departures are rounding and not an engine bug recorded into the MPS files. The other three
    Qwen3 cases are identical on both devices. Recording times (two engine runs plus Hugging
    Face on CPU): Qwen3 2.9 s and 2.4 s, then 4.1 s; Gemma 6.1 s and 4.2 s, then 6.6 s; MPS
    1.7 s and 1.5 s (Qwen3) and 2.2 s and 2.0 s (Gemma). The cleanup pass re-recorded both CPU
    files into a scratch directory with the final recorder (12.3 s and 21.7 s wall) and they
    were key-for-key identical to the committed ones, so the files were not re-recorded.
  - Python cost of the runner (not a measurement of this session's code on a GPU): a Task 5
    reviewer measured 0.41 ms per 2048-token context for rebuilding each sequence's context
    slots in Python every step.
  - Import time: `import nanoserve` takes about 1.35 s since `nanoserve/__init__.py` imports
    the engine (about 0.44 s `transformers`, 0.63 s `torch`; a Task 8 reviewer's measurement).
  - CI on PR #49 (the final state seen): `lint`, `test`, `readme`, and `gitleaks` green, and the
    `ci` and `secrets` runs on `main` after the merge succeeded. Not run in S07: CUDA, and BF16
    or FP16 on the real models outside the golden recordings.
- The repo is public: https://github.com/sourav-dhar/nanoserve. `main` holds the toolchain
  (`pyproject.toml`, `uv.lock`, `Makefile`), CI and gitleaks workflows, issue and PR templates,
  `LICENSE`, `NOTICE`, `SPEC.md`, `FACTS.md`, `STYLE.md`, the design and plans under
  `docs/superpowers/`, the README framework (`scripts/readme_sync.py`, `docs/progress.yml`,
  `docs/assets/hero-{dark,light}.svg`), `nanoserve/config.py`, `nanoserve/utils/`,
  `nanoserve/tokenizer.py`, `nanoserve/kv/`, `nanoserve/attention/`, `scripts/env_report.py`,
  `nanoserve/model/` (`__init__.py`, `loader.py`, `layers.py`, `base.py`, `qwen3.py`,
  `gemma3.py`), `scripts/download_model.py`, `nanoserve/scheduler/{__init__,policy,request,
  scheduler}.py`, `nanoserve/engine/{__init__,sampler,sequence,model_runner,llm_engine}.py`,
  `scripts/record_golden.py`, `tests/golden/` (four JSON files), `tests/tiny_model.py`,
  `tests/model_helpers.py`, `tests/scheduler_helpers.py`, `tests/engine_helpers.py`, and
  `tests/test_{tiny_model,loader,layers,qwen3,gemma3,parity}.py`,
  `tests/test_{scheduler_policy,sequence,scheduler,scheduler_schedule,sampler}.py`, and
  `tests/test_{engine,engine_pressure,engine_setup,engine_helpers,llm,model_runner,
  output_processor,golden}.py`. The real
  weights live in `./models/` (`Qwen__Qwen3-0.6B`, and `google__gemma-3-1b-it` at about 2.04
  GB), which is gitignored; `.env` is gitignored too.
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

Sessions done so far, with their design rows and issues: S06 is rows #7 and #8, so issues #8
(PR #46) and #9 (PR #47); S07 is row #9, so issue #10, merged by PR #49 (squash commit `c05b735`,
issue closed), with its close-out PR #50 (`Refs #10`). S08 is rows #10 and #11, so issues #11 and
#12 (checked with `gh issue view`); S09 is row #12.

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
    inside either object (nested per-layer rope parameters, which Gemma 3 uses; these rules are
    now Qwen3-only, see the S05 rulings). The scaling check runs before the theta read, so yarn without a theta reports the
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

Rulings from the S05 plan (R1 to R13), as they landed in the code:

- R1 the window rule. A query at absolute position `p` attends keys `c` with `p - window < c <=
  p`: the last `window` keys, its own included. This is HF's `sliding_window_overlay` (`kv_idx >
  q_idx - sliding_window`, probed in transformers 5.22.2). Window 1 means itself only; a window at
  least as long as the context equals full causal attention.
- R2 how the window reaches attention. `paged_attention_reference(..., scale, *, sliding_window:
  int | None = None)`: keyword-only and last, so every S03 and S04 caller is unchanged. `None` is
  full causal attention, bit for bit as before. Anything else must be an integer at least 1 (bool,
  float, and str rejected), checked with the other metadata checks before the pool is written.
  The mask forbids `col_pos <= row_pos - window` on top of the causal mask. The reference still
  gathers the whole context and masks. `paged_attention_triton` is not touched (S10).
- R3 which layers slide. `layer_types[i] == "sliding_attention"` uses `config.sliding_window`,
  `"full_attention"` uses `None`. `layer_types` is read when present. When absent,
  `sliding_window_pattern` derives it with HF's rule (layer `i` slides iff `(i + 1) % pattern !=
  0`; checked against HF for several patterns; the real 1B, pattern 6, has full attention at
  layers 5, 11, 17, 23 of 26). Both absent raises (HF would silently assume 6). When both are
  present `layer_types` wins. HF's private `_sliding_window_pattern` key is ignored.
- R4 config fields. `ModelConfig` gained four defaulted fields: `layer_types`, `sliding_window`,
  `rope_local_theta`, `query_pre_attn_scalar`. `load_config` always fills `layer_types` (every
  Qwen3 layer is `full_attention`). For Gemma, `rope_theta` is the global theta. `model_type` for
  the 1B is `gemma3_text`, which is also the registry key.
- R5 per-model config rules. `load_config` dispatches on `model_type`. Qwen3 keeps every S04 rule.
  `gemma3_text` requires `sliding_window`, `query_pre_attn_scalar`, `hidden_activation ==
  "gelu_pytorch_tanh"`, both thetas, and a layer-type source; it rejects `attention_bias`,
  non-null `attn_logit_softcapping` and `final_logit_softcapping`, a truthy
  `use_bidirectional_attention`, non-default rope types, and nested objects in `rope_scaling`
  (added in the fix wave). `tie_word_embeddings` defaults to true for `gemma3_text` (the
  published config omits the key and the checkpoint has 340 tensors and no `lm_head.weight`) and
  to false for Qwen3. A `gemma3` config or any `text_config` raises, naming the supported types
  and a text-only checkpoint such as `google/gemma-3-1b-it`; the message contains "qwen3", so the
  S04 registry test stayed green unedited. `attention_bias` is checked once in `load_config`, so
  a Qwen3 config with both a bad rope and `attention_bias` true now reports `attention_bias`
  first.
- R6 rope locations for Gemma. The global theta may sit at the top level (`rope_theta`, as
  published), in `rope_parameters["full_attention"]["rope_theta"]` (transformers 5), or in
  `rope_scaling["rope_theta"]`; the local theta at the top level (`rope_local_base_freq`) or in
  `rope_parameters["sliding_attention"]["rope_theta"]`. Every location that holds one must agree,
  a missing one raises, and `rope_scaling` with `rope_parameters` both non-empty raises.
- R7 the Gemma layer (checked against `modeling_gemma3.py`). The embedding times `hidden_size **
  0.5`, built as a float32 scalar tensor cast to the weight dtype (HF's order); per layer: input
  norm, q/k/v, QK-Norm, RoPE with the layer type's theta, paged attention with scale
  `query_pre_attn_scalar ** -0.5` and the layer's window, output projection, post-attention norm
  before the residual add, pre-feedforward norm, GELU(tanh) gated MLP, post-feedforward norm
  before the residual add; then the final norm and the tied head. Every Gemma norm is `x_float32
  * rsqrt(mean(x^2) + eps) * (1 + weight_float32)`, cast back last.
- R8 the checkpoint: `google/gemma-3-1b-it` (gated), `model.safetensors` 1,999,811,208 bytes,
  about 2.04 GB for the whole download. `eos_token_id` is `[1, 106]` in `config.json` and
  `generation_config.json`.
- R9 shared base class. The weight-dict check, the tied-head rule, the input and cache checks,
  the properties, and `compute_logits` moved to `nanoserve/model/base.py` as `PagedCausalLM`
  with two hooks (`_expected_shapes()`, `_final_norm(x)`) and a class attribute `name` that
  appears in the error text. `_check_attention_backend` lives in `base.py` now. Each constructor
  validates its own config (the S04 per-model check): Gemma needs `layer_types` of the right
  length with known entries, an integer `sliding_window >= 1` (bool rejected), and
  `rope_local_theta` and `query_pre_attn_scalar` that are positive finite numbers (the last two
  checks came from the PR review); Qwen3 needs every `layer_types` entry `full_attention` (empty
  counts) and `sliding_window` None. `LAYER_TYPES` and `SUPPORTED_MODEL_TYPES` are defined once
  in `loader.py`, and a test pins the registry keys equal to the latter.
- R10 tests. The tiny Gemma checkpoint is written by HF from a seeded init, matrices re-drawn
  from N(0, 0.2^2) and norm weights from `0.25 * N(0, 1)` (Gemma norms are `1 + w`, so they are
  centered on 0; measured norm mean 0.0042, std 0.2515). Dimensions are the S04 `TINY_DIMS` plus
  `sliding_window` 7 (not a multiple of the pool block size 4), `query_pre_attn_scalar` 24, global
  theta 54321.0, local theta 1234.0, and `layer_types` `[sliding, sliding, full, sliding, full]`
  (differs from what pattern 6, 3, or 2 derives). A second, "published" writer format (flat
  thetas, `sliding_window_pattern: 2`, no `layer_types`) exercises R3 and R6.
- R11 tolerances are measured, as in S04 (see the State table).
- R12 oracle device. In `tests/test_gemma3.py` HF runs on the CPU in FP32; in
  `tests/test_parity.py` HF runs on the same device as our model.
- R13 parity layout. `tests/test_parity.py` runs both models through one `MODELS` table. Gemma
  prompts carry BOS (`add_special_tokens=True`), so Gemma's exact one-token case is `[BOS]` alone.
  The window tests are Gemma-only. `hf_last_logits` passes `logits_to_keep=1`, because a 640-token
  call would otherwise build 640 x 262144 FP32 logits.

Decisions made during the S05 session:

- Sourav's instruction (repeated at the start of S05): "use opus effort level high not extra high
  in case of review and recheck". The plan review, every task review, the PR review, and the
  re-reviews ran on Opus at high effort; implementers ran on Sonnet at high effort.
- The checkpoint is `google/gemma-3-1b-it` (gated; the HF account has access). Sourav approved
  the download at the start of S05.
- The S04 to-do "`text_config` nesting" is answered by rejecting the multimodal config: the 1B is
  flat `gemma3_text`, and the larger sizes are multimodal (FACTS.md section 1), so a nested loader
  would be unused code.
- The shared base class (R9) goes beyond the roadmap's file list. It is justified by the S04
  to-do (a per-model check rather than loosening Qwen3's) and by not duplicating the shared code.
  It is its own task and its first commit changes no behavior (every S04 test stayed green).
- Unknown required Gemma keys are required, not defaulted, because HF would silently default the
  thetas, the pattern, `sliding_window` 4096, the scalar 256, and the activation. A default is
  kept only where it equals HF's class default.
- Task 8 also modified `tests/model_helpers.py` (`logits_to_keep=1`), which its Files list
  omitted; ruled fine, because R13 asks for it.
- Qwen CPU first-token tolerances went from 3e-4 to exact 0 (see State). Nothing was loosened.
- The exact-0 CPU assertions are scoped in comments to Apple M6, torch 2.15.0, transformers
  5.22.2. On another machine or version, re-measure per R11; never loosen by guess.
- `LONG_DECODE_TOL` on MPS stays 2e-3 (unrounded measurement 1.030e-4).
- Implementer and review outcomes:
  - Each of Tasks 1 to 8 had its own Opus review. Tasks 1 to 7 were clean. Task 8 had two
    Important findings, fixed in one round and re-reviewed: the window tests called
    `checkpoint()` in the body, so a missing checkpoint was a failed test rather than a setup
    error (now a `gemma_path` fixture), and the exact-0 comments lacked the platform and version
    scope.
  - Task 7's implementer edited two S04 success tests of the download script (their fakes now
    return a directory with a `model.safetensors`), because the new weights check correctly
    rejects a path with none. The reviewer agreed.
  - One cleanup wave over 24 deferred minors (6 commits, `e801766..a12d66c`): the window equal
    to the context now has a prefill case; a GELU-tanh test that calls `geglu_mlp`; tiny-model
    distinctness and norm-centering records; loader dedupe and error labels; independence
    tolerances split by phase; the refusal message softened to cover offline; and
    the thread-count claim checked (true for prefill and first-token cases, false for decode, so
    the comment says so).
  - The whole-branch review and the PR review were one Opus-high review (two passes would cost
    the same twice; as in S04), posted on PR #44 as "Automated review (Claude Opus)": 0 Critical,
    1 Important, 5 Minor, all three acceptance criteria and all five Review Focus items checked.
    All six findings were fixed in one wave (5 commits, `9a1bff0..7839ef6`), re-reviewed by a
    scoped Opus review (all addressed), and summarized in a PR comment. CI was green on `7839ef6`.
    - Important, fixed: the CPU tolerance comments were stale after `logits_to_keep=1` (the CPU
      prefill, published-format, `build_model`, and Qwen3 tiny cases measure exactly 0, now
      `torch.equal`).
    - Minor, no change: `LONG_DECODE_TOL` on MPS (a rounding artifact, see above).
    - Minor, fixed: nested per-layer rope objects in `rope_scaling` loaded silently on the Gemma
      path; a first download while offline (`LocalEntryNotFoundError`) gave a traceback; the
      Gemma constructor accepted a zero, negative, NaN, or inf scalar or local theta; the layer
      types and supported model types were kept in more than one place.
- Why the download script checks for weights: huggingface_hub 2.5.0 `snapshot_download` swallows
  an `HfHubHTTPError` and returns a non-empty `local_dir`, so a refused gated download can look
  like success.
- Parked or skipped on purpose:
  - The base hooks are not `abc.abstractmethod`.
  - The Qwen3 constructor does not check the `layer_types` length (the loader enforces it).
  - The download script does not check `index.json` completeness (a directory with one of two
    shards passes).
  - `WINDOW_TOL` and `LONG_DECODE_TOL` live outside the `MODELS` table.
  - On direct construction the Qwen3 config check runs before the backend check.
  - `load_config` does not use `SUPPORTED_MODEL_TYPES` for acceptance; an unknown `model_type`
    is refused only by the registry in `build_model`.
  - No `inf` row for `rope_local_theta` in the loader tests.
  - Risk 10 (`_is_int` duplication) is still open.
  - The per-task minor lists are in the session ledger (`.superpowers/sdd/`, not committed).

Rulings from the S06 plan (R1 to R14), as they landed in the code. Where the code differs from
the plan, the code wins and the entry says so:

- R1 the admission rule (`Scheduler.check_admissible`, called by `add_sequence` before any state
  changes). With `P` the prompt length and `M = max_tokens`: (a) reject when `P + M` is above
  `policy.max_model_len`; (b) reject when `ceil((P + M - 1) / block_size)` is above the pool's
  block count; (c) with chunked prefill off, reject when the largest single prefill step is above
  `max_num_batched_tokens`, which is `P + M - 1` with preemption on (a recompute prefills
  everything again) and `P` with it off. The checks run in that order, and each message names
  its check ("exceeds max_model_len", "exceeds the KV pool", "exceeds max_num_batched_tokens").
  `RequestTooLargeError` subclasses `ValueError`. **R1 (b) deviates from the wording of issue
  #8, for Sourav to confirm:** the issue says a request is rejected when it "exceeds the whole
  KV pool", and (b) accepts a request that is one token over the pool in `P + M` terms, because
  the last sampled token's KV is never written, so a request that exactly fills the pool runs
  (`test_pool_exact_request_runs_to_completion_alone`). Anything that writes the final token's
  KV (speculative decoding, S18's copy-on-write extra block) must revisit it.
- R2 `SchedulerPolicy` has a required `max_model_len` as its fourth field. This changes the
  constructor's positional order against the reference tree, where `enable_preemption` was
  fourth, so a positional call written against the reference now fails (see the interface
  below). `from_engine_config` raises `ValueError` when `max_model_len` is None. `swap` is
  dropped: `preemption_mode` accepts only `"recompute"`, and `"swap"` raises with "swap
  preemption is not implemented". The plan did not say the policy is frozen; the PR #46 review
  asked for it (a policy changed after construction skips validation and could make `schedule()`
  return nothing while work is queued), so it is `@dataclass(frozen=True)` and the normalized
  sizes are stored with `object.__setattr__`.
- R3 `add_sequence` checks, in order: the sequence is fresh, its `request_id` is not live (in
  `waiting` or `running` whatever its status), and the request is admissible. A rejected call
  changes nothing.
- R4 `Sequence` validates at construction as planned, and a rejected one does not use up a
  `seq_id`. `check_stop(eos_token_id: int | None)` keeps its single-id signature; S07 widens it.
- R5 the scheduler pre-checks `blocks_needed_to_add` against `num_free_blocks` before every
  `allocate_for` and catches nothing.
- R6 queue discipline, as planned: first come first served with the head never skipped, Phase A
  oldest first, the victim is the newest running sequence, a preempted sequence goes to the front
  of `waiting` with its output, `len(running) <= max_num_seqs`, a block table only at admission,
  and no Phase B in a step that preempted. Two details: a running sequence that gets no budget
  stays resident and nobody is evicted for it; and where the plan said the oldest sequence
  preempting itself raises `RuntimeError`, the code puts the oldest back at the front of
  `running` first (PR #46 finding 1), so the engine can still `abort` it.
- R7 preemption off: admission admits the head only when the worst-case block counts of every
  running sequence plus the head fit in the pool, so every admitted sequence can finish. With
  preemption on there is no reservation. In Phase A the branch "preemption off and not enough
  blocks" is unreachable under that reservation; the sequence just waits there.
- R8 chunked prefill off: the whole `num_tokens_to_process` is scheduled or none of it, and the
  head waits (Phase B stops) when it does not fit the budget or the free blocks.
- R9 `abort(request_id) -> bool` works on waiting, running, and preempted sequences and sets
  `FINISHED_ABORTED` with `finish_reason == "abort"`. `free_finished` requires a finished
  sequence, is idempotent, and also removes the sequence from `waiting`. Aborts that land while
  a step is in flight are for S07 and S08 to queue and apply between steps.
- R10 sampler API, as planned. `sample` groups rows by generator object (by `id`), in order of
  first appearance, and each group runs the whole stochastic pipeline on its own slice. A
  stochastic row needs a `torch.Generator` on the logits device type; a greedy row's entry is
  ignored whatever it is.
- R11 validation before any draw. The plan said finiteness costs one extra device sync. The
  code checks more, all before the first generator is used: the logits dtype (float32, float16,
  or bfloat16 only, added in the PR #47 fix wave), shapes, devices, lengths, generator type and
  device, finite `temperatures` and `top_p`, no negative temperature, and a finite maximum on
  every logits row. Reading these back costs `meta.is_greedy.tolist()` plus four `bool(...)`
  reductions per call (the PR #47 text says "up to two device-to-host syncs"; the code does
  more, see the S06 to-dos).
- R12 temperature. A temperature of exactly 0 is greedy (`is_greedy` alone decides). A
  stochastic row divides by the temperature clamped into `[1e-5, float32 max]`, and
  `build_sampling_metadata` clamps a request temperature to the float32 maximum (`torch.tensor`
  would make it infinity). The plan's clamp on the scaled logits was replaced during the session
  by subtracting each row's maximum before dividing (see the S06 decisions), so the code has no
  clamp of the scaled logits.
- R12a top-k then top-p on the renormalized top-k survivors, in the private helper
  `_truncate_sorted(sorted_logits, top_k, top_p) -> Tensor`; `top_p >= 1.0` skips the cut and the
  first entry is never cut.
- R13 `nanoserve/engine/__init__.py` exports `SamplingMetadata`, `build_sampling_metadata`,
  `make_generator`, and `sample`, and nothing else yet.
- R14 ordering: Part A (PR #46) merged before Part B (PR #47) was cut from `main`; each part
  edited `docs/progress.yml` and the README one after the other, so there was no conflict.

Decisions made during the S06 session:

- Sourav's standing instruction held: reviews and rechecks on Opus at high effort, implementers
  on Sonnet at high effort. Sourav approved each merge (PR #46, then PR #47).
- Every `Ruling:` line in the session ledger, with what it costs if it is wrong:
  - The end-to-end half of the oversize gate moved from A2 to A3, because A2's own text had a
    gate that needed `schedule()`, which is A3. It is
    `test_oversize_request_rejected_does_not_hang_the_engine`, and the helpers file
    `tests/scheduler_helpers.py` was created in A3. No cost if wrong.
  - `abort()` returns False for a sequence that is finished but not yet freed, and leaves its
    status and reason alone (a reading of R9, consistent with `check_stop` not overwriting a
    finished status). `test_abort_does_not_overwrite_a_finished_sequence` covers it.
  - The preempt and re-admit waste under memory pressure is not fixed in S06 (A3's observation
    and PR #46 finding 2). With chunked prefill on, Phase B admits a preempted sequence with a
    partial chunk limited by the free blocks, and the next step it can fail to get the rest
    while an older sequence holds the pool and, not being the oldest, evict itself again. It
    terminates, because the oldest always progresses, and the waste is bounded by the oldest's
    remaining tokens. The reviewer's repro: a pool of 4 blocks of 5, a running decode `(5, 12)`
    and a 14-token prompt gave chunks `[10, 10, 10, 5, 5, 14]`, 5 preemptions, and 40 prefill
    tokens computed and discarded. A Phase A clamp would change the liveness-critical algorithm
    with one scoped re-review left, so it was not done. If wrong: S09 TTFT and throughput
    numbers look worse than necessary. See the S09 and S13 to-do.
  - `num_prefill` and `num_decode` keep their names (PR #46 finding 5). They come from the
    reference and from the roadmap's frozen `SchedulerOutput`, and their docstrings state the
    rule: they classify by chunk length, not by phase. If wrong: S07 metrics are mislabeled
    (see the S07 to-do).
  - The statistical tests assert `SEPARATION = 4` tolerances between the right distribution and
    each wrong variant, not the plan's 10, because 10 is unreachable at 40000 rows with the
    fixed logits (see the evidence). What protects the tests is that each tolerance is at least
    5 sigma (sigma is about 0.0025, so about 0.0125) against a true gap of 0.159 for the
    temperature case. If wrong: a subtle 10 percent temperature error could slip past.
  - Overflow handling: the plan's clamp of the scaled logits was replaced by subtracting the row
    maximum before dividing by the temperature. It is the standard form and gives the right
    limit distribution for a huge logit at a tiny temperature, instead of NaN or a wrong tie.
    It was done in B3 with the test changed. No cost if wrong.
  - `_MIN_TEMPERATURE` stays at 1e-5 (PR #47 finding 6): it is the reference's deliberate floor,
    R12 names it, and the comment now says so. A request temperature in (0, 1e-5) is sampled a
    little less greedily than ideal. A smaller floor such as `torch.finfo(torch.float32).tiny`
    is the option.
  - The engine-wiring example test (`EngineGenerators` and `test_engine_wiring_example` in
    `tests/test_sampler.py`) stays (PR #47 finding 7, partly): it documents S07's generator-cache
    contract, including `release` on finish and on abort, which the S07 to-do repeats. Only the
    dead helpers were removed; overlapping tests were not merged. If wrong: about 100 lines of
    duplicate test code.
- Other decisions, not ledger rulings:
  - The top-k then top-p order differs from the reference, which computed top-p on the full
    distribution. Hugging Face and vLLM renormalize over the top-k survivors, so S09 compares
    like with like. For probabilities `[0.4, 0.3, 0.3]` with `top_k=2, top_p=0.5` the code keeps
    one token and the reference kept two.
  - The `SchedulerPolicy` positional-order change (R2) is an interface change for anything
    written against the reference tree; the roadmap's cross-session list names the class, not
    its field order.
  - The sampler rejects a negative temperature and a non-finite temperature or `top_p` in a
    hand-built `SamplingMetadata` (greedy rows too); `build_sampling_metadata` never produces
    one.
  - `tests/test_scheduler.py` (428 lines: admission, queues, abort) and
    `tests/test_scheduler_schedule.py` (853 lines: `schedule()` and the random-workload test)
    were split in A4. Nothing in S06 carries the `parity` marker, and `tests/conftest.py` was
    not touched.

Rulings from the S07 plan (D1 to D12), as they landed in the code:

- D1 `Sequence` stays in `nanoserve/scheduler/request.py`; no fork and no re-export.
  `nanoserve/engine/sequence.py` holds `RequestOutput` and `OutputProcessor`, the same split as
  the reference tree. Reason: one class, one home (S06 to-do 1).
- D2 `AsyncEngine` is S08. The roadmap's cross-session list names it under `nanoserve.engine`,
  but its engine thread is design row #10's "engine loop off the event loop". S07 ships
  `LLMEngine`, `LLM`, and `RequestOutput`; `nanoserve/__init__.py` exports those plus
  `EngineConfig` and `SamplingParams`; `__version__` is untouched. It was flagged for Sourav in
  the plan and in the PR text, and the PR merged under that text.
- D3 `check_stop` takes `int | Collection[int] | None`. An `int` is a one-element set, so the S06
  tests and `FakeEngine` keep working; `str`, `bytes`, `bytearray`, `bool` entries, and
  non-ints raise `ValueError` before any state change. New `mark_stop_string()` finishes as
  `stop` unless the sequence was aborted, so a stop string completing on the last token wins
  over `length`. Reason: the EOS list is the model's, and the engine, not the scheduler, knows
  about stop strings.
- D4 `max_model_len` defaults to the checkpoint's `max_position_embeddings` (40960 for
  Qwen3-0.6B, 32768 for Gemma 3 1B; `FACTS.md` quotes 32,768 for Qwen3, the model card's native
  context). An explicit larger value raises. The engine works on a `dataclasses.replace` copy,
  and `RequestTooLargeError` replaces the reference's `prompt >= max_model_len` check. If wrong:
  Qwen3 accepts prompts past the 32,768 its card promises.
- D5 Pool sizing: an explicit `num_kv_blocks` is kept; otherwise `compute_num_kv_blocks` over
  the free bytes, which are `torch.cuda.mem_get_info()[0]` on CUDA (after the weights are
  loaded) and the named constant `NON_CUDA_KV_BUDGET_BYTES` (2 GiB) on MPS and CPU, where no
  reliable free-memory query exists. The constant is read at call time and logged in
  `engine_ready`; a test pins the sizing's bytes per token to `KVCache.bytes_per_token()`.
  Consequence: on CPU and MPS `gpu_memory_utilization` scales the constant, not the device, so
  a long request can fail with a pool-size `RequestTooLargeError` below `max_model_len`.
- D6 Stop ids are exactly `model_config.eos_token_ids`; the tokenizer's single `eos_token_id` is
  never consulted, and an empty list raises `ValueError` at construction (no silent default).
  `stop_token_ids` and prompt ids at or above `vocab_size` raise in `add_request`. The loader
  merges `generation_config.json` ids first and `config.json`'s after, so a test that wants an
  exact list rewrites both files.
- D7 Stop strings: the order in the `OutputProcessor` interface above. The text of a token that
  ends a request by EOS or `stop_token_ids` is never decoded into the output (this follows
  OpenAI and was reported to match vLLM; not verified here, and S11's text diffs must watch it).
  The search runs only after the detokenizer is flushed, because the detokenizer itself holds
  text back (probe: `add_token(260)` then EOS gives `''`, and `flush()` then gives
  `'caf�'`), so searching earlier would leak the start of a stop string. Deferred to S08
  with a risk entry: the S02 cap on a held window of lone continuation bytes or a literal U+FFFD,
  and a token-id prompt that ends mid-glyph.
- D8 Failure: `_seqs` maps a request id to its live sequence, because `scheduler.abort` returns
  a bool and processor state is keyed by `seq_id`. A non-finite logits row fails only that
  request: on a `ValueError` from `sample`, `bad = ~isfinite(logits.max(-1).values)` (a row with
  some `-inf` entries and a finite maximum is legal, probed on CPU and MPS, where
  `isfinite(x).all(-1)` would wrongly flag it); with no bad row the error propagates as an
  engine bug. Each bad row is aborted, marked `"error"`, has its generator released and its
  `_seqs` entry dropped, and gets a `fail` output; the healthy rows are re-sampled with their own
  generators (a rejected `sample` leaves every generator untouched). Sequences that did not
  sample advance normally, since their KV was written.
- D9 Logging: one `engine_ready` (INFO) and one DEBUG `log_step` per step, Python ints only,
  behind `isEnabledFor`; no phase counts from `num_prefill` and `num_decode`.
- D10 `enable_chunked_prefill` is not exposed (`EngineConfig` has no field); tests exercise
  chunking with a small `max_num_batched_tokens`.
- D11 Real-model golden ids live in `tests/golden/<model>.<device>.<dtype>.json`, recorded by the
  new `scripts/record_golden.py`; they carry the `parity` mark and run with the new
  `make test-golden`. CPU FP32 ids are also checked against Hugging Face greedy as an
  independent oracle, and CI gets the same oracle on the tiny checkpoints instead of checked-in
  numbers.
- D12 Defaults are documented, not changed: `SamplingParams()` is temperature 1.0 and
  `max_tokens` 128, the engine seed is 0, and `LLM` auto-picks MPS and BF16 on the Mac. The
  `LLM` docstring says so. `LLM.generate(text)` encodes with special tokens, so a chat rendered
  to text and passed as `prompt` would double a Gemma BOS; `LLM.chat` uses ids.

Decisions made during the S07 session:

- Sourav's standing instruction held: reviews and rechecks on Opus at high effort, implementers
  on Sonnet at high effort. Sourav approved the merge of PR #49.
- Every `Ruling:` line in the session ledger, with what it costs if it is wrong:
  - R1 The near-miss test in Task 7 uses the stop string `X[-2:] + c`, where `c` is a printable
    character that makes it absent from `X`, run with `ignore_eos` and `max_tokens` equal to
    `len(X)`; it expects the full `X` and reason `length`. The plan's wording was ambiguous. If
    wrong: a test rewrite.
  - R2 Task 6 adds `_free_kv_bytes(device) -> int` (CUDA: `torch.cuda.mem_get_info()[0]`;
    else `NON_CUDA_KV_BUDGET_BYTES` at call time). It makes D5's branch testable; the task text
    mentioned the helper without listing it. No cost if wrong.
  - R3 Task numbering: the plan has a "Task 7b"; where the task-brief script could not extract
    it, the brief was extracted by hand. Tooling only.
  - R4 The gate tests use an untied tiny Gemma. A tied one degenerates to one repeated greedy
    token (0 of 600 probed runs had four distinct tokens), so the gate preconditions cannot
    hold for it. `write_tiny_engine_checkpoint` gained an optional `tie_word_embeddings` (the
    default is unchanged) and `write_gate_checkpoint` passes `False` for Gemma. If wrong: the
    gates exercise the untied Gemma only; the tied one is covered by the other tests.
  - Final review minor 7 was not fixed: `OutputProcessor.fail` emits no held text, by design (a
    failed request returns an error, not text), and the plan's Review Focus 1 wording ("emitted
    when the request ends") applies to stop, EOS, and length only. If wrong: a caller who kept
    the earlier deltas sees a truncated prefix on an error finish.
  - Final review minor 4 was deferred to S08: attaching the finished texts to `EngineError`
    (`EngineError.texts`) changes an exception's shape, an API choice for the server session.
    If wrong: the compute of the healthy requests is wasted when a batch has one error.
- Other decisions, not ledger rulings:
  - `check_stop`'s parameter was renamed from `eos_token_id` to `eos_token_ids` (per D3), so
    the 11 keyword calls in `tests/test_sequence.py` became positional; an out-of-tree keyword
    caller would break, and none exists in the repo.
  - `from_context_slots` also rejects mixed device types (not in the plan): without that check
    `torch.cat` would raise a `RuntimeError` instead of a `ValueError`. It compares device types
    only, to avoid a sync.
  - The EOS ids of the tiny checkpoints are special tokens of the tokenizer, so an EOS token has
    no visible text and "the stop token's text is not emitted" could not fail. The fix wave
    added `eos_special=False` (EOS ids stay ordinary table characters) and the EOS gate uses it.
  - `LLM.generate` and `chat` are atomic on the way in and abort their own requests when
    anything raises on the way out; an error finish drains the others first and then raises
    `EngineError`.
  - The Task 7b implementer died when the machine slept, with uncommitted partial work; the same
    agent was resumed and told to re-verify the partial state before continuing.
  - The golden chat case: Qwen3 gets `/no_think` (the template honors it with an empty think
    block), and the first chat prompt (12 and 8 ids) was lengthened to clear the 12-id bar.
- Honest corrections to what was said during the session:
  - The commit body of `6777b5e` says "each recording 10 to 15 s". The Task 9 recorder timings
    total about 9.4 s for Qwen3 on CPU (two runs and Hugging Face) and about 17 s for Gemma on
    CPU (6.1 s, 4.2 s, and 6.6 s), and the cleanup pass's re-recordings took 12.3 s and 21.7 s
    wall. Gemma's CPU recording is over 15 s.
  - The Task 9 report says "Gemma short-1 matches across devices on the first 70 chars". That
    understates it: every one of the six Gemma cases has identical ids on CPU and MPS (checked
    again for this close-out by comparing the files, and by the final gate run). Only Qwen3's
    `short-1` and `long-chunked` differ across devices.

## Interfaces now frozen for S08 to S10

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
  kv_cache: KVCache, layer: int, meta: AttentionMetadata, scale: float, *, sliding_window: int |
  None = None) -> torch.Tensor`. `query` is `(num_tokens, num_query_heads, head_dim)`; `key` and
  `value` are `(num_tokens, num_kv_heads, head_dim)` in the cache's dtype. It writes this step's
  K/V into the pool, gathers each sequence's context, expands KV heads by `repeat_interleave`,
  and runs a causal softmax in float32. Query row `j` of a sequence sits at absolute position
  `s_len - q_len + j`. The output is `(num_tokens, num_query_heads, head_dim)` in the dtype of
  `query`. (`sliding_window` was added in S05; the first seven arguments are the S03 signature.)
  - Sliding window (S05): `sliding_window` is keyword-only and last. A query at absolute position
    `p` attends keys `c` with `p - window < c <= p` (the last `window` keys, its own included; HF's
    `sliding_window_overlay`). `None` is full causal attention, bit for bit as in S03. Otherwise
    an integer `>= 1` (`ValueError` for 0, negatives, bool, float, str), checked before the pool
    write. The reference still gathers the whole context and masks it. The row position
    `s_len - q_len + j` assumes `context_slots` starts at absolute position 0 (see the S18
    to-do).
  - Validation (`ValueError`, before any write): 3-D tensors; matching `key` and `value` shapes
    and token counts; `head_dim` and `num_kv_heads` equal to the cache's; query heads a multiple of
    KV heads and at least 1; floating-point `query`; K/V dtype equal to the cache dtype; `query`
    and `context_slots` on the pool's device type; `context_slots` int64 and 1-D; integer
    `query_lens` with each at least 1 and at most its context length; a non-empty batch;
    `sum(query_lens)` equal to the token count; `slot_mapping` of shape `(num_tokens,)`; a layer in
    range; `sliding_window` as above.

Model (`nanoserve.model`, exports `Gemma3ForCausalLM`, `ModelConfig`, `Qwen3ForCausalLM`, and
`build_model`; the other names below are imported from their submodules), frozen in S04 and
extended in S05. `nanoserve/model/loader.py`:

- `ModelConfig`, a dataclass: `model_type: str`, `vocab_size: int`, `hidden_size: int`,
  `num_hidden_layers: int`, `num_attention_heads: int`, `num_key_value_heads: int`,
  `head_dim: int`, `intermediate_size: int`, `rms_norm_eps: float`, `rope_theta: float`,
  `max_position_embeddings: int`, `tie_word_embeddings: bool`, then the defaulted fields
  `layer_types: list[str]` (S05; one `full_attention` or `sliding_attention` per layer;
  `load_config` always fills it, all `full_attention` for Qwen3), `sliding_window: int | None`,
  `rope_local_theta: float | None`, `query_pre_attn_scalar: float | None` (all S05; `None` for
  Qwen3), `eos_token_ids: list[int]` (default empty), and `extra: dict[str, Any]` (default empty;
  the whole `config.json`). For Gemma, `rope_theta` is the GLOBAL theta (full attention layers)
  and `rope_local_theta` the sliding-attention one. Property `num_query_groups`
  (`num_attention_heads // num_key_value_heads`). `max_position_embeddings` is the checkpoint's
  own field (40960 in Qwen3-0.6B, 32768 in Gemma 3 1B), not the context length.
- `LAYER_TYPES = ("full_attention", "sliding_attention")` and `SUPPORTED_MODEL_TYPES =
  ("gemma3_text", "qwen3")`: the shared constants (S05). The registry keys are tested equal to
  the second.
- `load_config(path) -> ModelConfig`: reads `<path>/config.json` and `generation_config.json` if
  present, and dispatches on `model_type`. The Qwen3 rules are S04 R1 and R4, unchanged. The
  `gemma3_text` rules are S05 R3, R5, and R6 above: `layer_types` read when present, else derived
  from `sliding_window_pattern`, else it raises; required `sliding_window`,
  `query_pre_attn_scalar`, `hidden_activation == "gelu_pytorch_tanh"`, and both thetas; rejects
  `attention_bias`, non-null softcaps, bidirectional attention, non-default rope types, nested
  objects in `rope_scaling`, and the multimodal `gemma3` / `text_config` shape;
  `tie_word_embeddings` defaults to true. `eos_token_ids` is `[1, 106]` for the 1B.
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

- `rms_norm(x, weight, eps: float) -> Tensor`: Qwen3's op order (S04 R2). Used on the hidden state
  and per head as QK-Norm.
- `rms_norm_gemma(x, weight, eps: float) -> Tensor` (S05): everything in float32,
  `x * rsqrt(mean(x^2) + eps) * (1 + weight)`, cast to `x.dtype` last.
- `build_rope_cache(positions: Tensor, head_dim: int, theta: float, dtype: torch.dtype) ->
  tuple[Tensor, Tensor]`: `cos, sin`, each `(len(positions), head_dim)`, neox layout, computed in
  float32 on the positions' device and then cast. `positions` is a 1-D integer tensor (any
  integer dtype, bool rejected); `head_dim` a positive even integer; `theta` a positive finite
  number; else `ValueError`.
- `apply_rope(q, k, cos, sin) -> tuple[Tensor, Tensor]`: `q` is `(T, num_query_heads, head_dim)`,
  `k` is `(T, num_kv_heads, head_dim)`, `cos` and `sin` are `(T, head_dim)`.
- `swiglu_mlp(x, gate_weight, up_weight, down_weight) -> Tensor`: `down(silu(gate(x)) * up(x))`.
- `geglu_mlp(x, gate_weight, up_weight, down_weight) -> Tensor` (S05): `down(gelu_tanh(gate(x)) *
  up(x))`, the tanh approximation.
- `scaled_embedding(input_ids, weight, scale: float) -> Tensor` (S05): the embedding rows times a
  float32 scalar tensor cast to the weight dtype, HF's order (in BF16 the scale `sqrt(hidden)` is
  rounded first).
- `linear(x, weight) -> Tensor`: `x @ weight.T`, no bias.

`nanoserve/model/base.py` (S05; moved out of `qwen3.py`):

- `_check_attention_backend(attention_backend: str) -> None`: `"triton"` raises
  `NotImplementedError` naming S10; any other string but `"reference"` raises `ValueError`. S10
  relaxes it in this one place; `build_model` and the base constructor both call it.
- `PagedCausalLM(weights, config, device, dtype, attention_backend="reference")`: the shared base.
  The constructor checks the backend, then the weight dict against the config: a missing key, a
  wrong shape, a wrong dtype, or a wrong device type raises `ValueError` listing up to the first
  5 problems, prefixed `invalid <name> weights`; unexpected keys are ignored. The LM head
  follows `tie_word_embeddings` (S04 R3). Attributes `config`, `device`, `dtype`,
  `attention_backend`, `weights` (a shallow copy, minus a dropped tied `lm_head.weight`), and
  `scale` (set by the subclass); properties `num_layers`, `num_kv_heads`, `num_query_heads`,
  `head_dim`. A subclass sets the class attribute `name`, implements `_expected_shapes()` and
  `forward`, and overrides `_final_norm(x)`. `compute_logits(hidden, indices)` is here: the
  rows `indices` (1-D int64 on the model's device, not range-checked), then the final norm,
  then the head (the embedding matrix for a tied model); returns `(len(indices), vocab_size)` in
  the model dtype. The forward-input checks (S04 R7) are here too: they run before anything is
  written, from tensor metadata and Python values only (no device sync); the pool's layer count
  must equal the model's, and so must its KV head count, `head_dim`, dtype, and device type.

`nanoserve/model/qwen3.py`:

- `Qwen3ForCausalLM(weights, config, device, dtype, attention_backend="reference")`, a
  `PagedCausalLM` (`name = "Qwen3"`), `scale = head_dim ** -0.5`. The constructor first checks its
  config: every `layer_types` entry `full_attention` (an empty list counts) and `sliding_window`
  None, else `ValueError` naming the field (S05; this runs before the backend check).
- `forward(input_ids, positions, kv_cache: KVCache, meta: AttentionMetadata, block_tables:
  Tensor | None = None, seq_lens: Tensor | None = None) -> Tensor`: runs every layer over a flat
  batch, writes each token's K and V into the pool at `meta.slot_mapping`, and returns the
  hidden states `(T, hidden_size)` in the model dtype, not final-normed. `input_ids` is 1-D int32
  or int64; `positions` is 1-D of any integer dtype; both have the same non-zero length on the
  model's device type. `block_tables` and `seq_lens` are ignored on the reference backend. `T` is
  `sum(meta.query_lens)`.

`nanoserve/model/gemma3.py` (S05):

- `Gemma3ForCausalLM(weights, config, device, dtype, attention_backend="reference")`, a
  `PagedCausalLM` (`name = "Gemma3"`), registry key `"gemma3_text"`, `scale =
  query_pre_attn_scalar ** -0.5`. The constructor first checks its config fields (S05 R9), then
  the weights. Its `forward` has the same signature as Qwen3's and follows R7: two rope caches
  (global and local theta) built once per forward, and each layer passes `sliding_window=
  config.sliding_window` to attention when its `layer_types` entry is `sliding_attention`, else
  `None`. Its final norm is `rms_norm_gemma`.

`nanoserve/model/__init__.py`:

- `build_model(model: str, model_dir: str = "./models", device: str | None = None, dtype:
  torch.dtype | None = None, attention_backend: str = "reference") -> tuple[PagedCausalLM,
  ModelConfig, str]`: returns the model, its config, and the local checkpoint path. It rejects
  an unsupported attention backend first, before any path is resolved. It then resolves `device`
  and `dtype` through `resolve_device` and `default_dtype`, locates the checkpoint, reads the
  config, and rejects an unknown `model_type` before reading any weight (for a Hub id the files
  may already be downloaded). `_REGISTRY = {"qwen3": Qwen3ForCausalLM, "gemma3_text":
  Gemma3ForCausalLM}`; a new model is one entry there and a new `model/<name>.py`. It reads the
  weights on every call.

`scripts/download_model.py`: `python scripts/download_model.py --model Qwen/Qwen3-0.6B` (also
`--model-dir`). `--model` defaults to `MODEL_ID` and `--model-dir` to `MODEL_DIR` when those are
non-empty, else to the `EngineConfig` defaults. `main(argv) -> int` prints `Downloaded <model> to
<path>`. The token comes from `HF_TOKEN` only and is never printed or written. S05: a refused
download (`GatedRepoError`, `RepositoryNotFoundError`, an `HfHubHTTPError` with status 401 or 403,
`IncompleteSnapshotError`, `LocalEntryNotFoundError`), or a returned directory that holds no
`*.safetensors`, prints instructions to stderr (the Hub refused or could not serve the request;
accept the license; put `HF_TOKEN` in `.env` and run `uv run --env-file .env python
scripts/download_model.py --model <model>`; "HF_TOKEN is set" or "HF_TOKEN is not set", never a
value or length) and exits 1 with nothing on stdout. Other errors (`OSError`, an HTTP 500)
propagate.

Scheduler (`nanoserve.scheduler`, exports `RequestTooLargeError`, `ScheduledSequence`,
`Scheduler`, `SchedulerOutput`, `SchedulerPolicy`, `Sequence`, `SequenceStatus`), frozen in S06.
`nanoserve/scheduler/policy.py`:

- `SchedulerPolicy(max_num_seqs: int, max_num_batched_tokens: int, block_size: int,
  max_model_len: int, enable_preemption: bool = True, preemption_mode: str = "recompute",
  enable_chunked_prefill: bool = True)`, a frozen dataclass. **Interface change:** `max_model_len`
  is a new required fourth field, so a positional call written against the reference tree (where
  `enable_preemption` was fourth) fails. The four sizes must be positive integers (any integer
  type, numpy included, is stored as `int`; `bool`, float, and str raise `ValueError`), the two
  switches must be bools, and `preemption_mode` accepts only `"recompute"` (`"swap"` raises
  `ValueError` with "swap preemption is not implemented", anything else raises too). Every field
  is validated at construction and nothing can change afterwards.
- `SchedulerPolicy.from_engine_config(cfg: EngineConfig) -> SchedulerPolicy`: copies the four
  sizes and `enable_preemption` and `preemption_mode`, and leaves `enable_chunked_prefill` at its
  default (True). `cfg.max_model_len` None raises `ValueError` naming it: the engine resolves it
  from the loaded model first.

`nanoserve/scheduler/request.py`:

- `SequenceStatus`: `WAITING`, `RUNNING`, `PREEMPTED`, `FINISHED_STOPPED`, `FINISHED_LENGTH`,
  `FINISHED_ABORTED`; property `is_finished` (the last three).
- `Sequence(prompt_token_ids: list[int], sampling_params: SamplingParams, request_id: str | None
  = None)`. The prompt must be a non-empty `list` or `tuple` of non-negative integers (`bool`,
  float, str, numpy arrays, and tensors are rejected) and is copied into a list of `int`; ids are
  not checked against a vocabulary size (the engine does that). `sampling_params` must be a
  `SamplingParams`. `request_id` is None (then `req-<seq_id>`) or a non-empty string. Every
  failure is a `ValueError` raised before the sequence takes its `seq_id` from the process-wide
  counter. Attributes: `seq_id`, `request_id`, `prompt_token_ids`, `output_token_ids`,
  `sampling_params`, `status`, `num_computed_tokens`, `block_table`, `timing`, `finish_reason`,
  `num_scheduled_tokens`. Properties: `prompt_len`, `num_output_tokens`, `total_tokens`,
  `num_tokens_to_process` (`total_tokens - num_computed_tokens`), `is_prefill` (more than one
  token to process), `last_token_id`.
  - The invariant: the KV cache holds the positions `[0, num_computed_tokens)`. A step computes
    `[num_computed_tokens, num_computed_tokens + num_scheduled_tokens)`, and when that reaches
    `total_tokens` it samples one token. The same rule covers a fresh prefill, a chunked
    prefill, a decode, and a recompute after preemption.
  - Methods: `all_token_ids()`; `tokens_at(start, end)` (needs `0 <= start <= end <=
    total_tokens`, else `ValueError`, never a wrapped slice); `will_sample_this_step()`;
    `advance_computed()`; `append_output_token(token_id)` (no validation: pass plain ints);
    `check_stop(eos_token_ids: int | Collection[int] | None) -> bool` (S07 widened it from
    `eos_token_id: int | None`; see the S07 interfaces below: a stop token id first, then any EOS
    id unless `ignore_eos`, then `max_tokens`; sets `FINISHED_STOPPED` with reason "stop" or
    `FINISHED_LENGTH` with "length"; on an already finished sequence it changes nothing and
    returns False, so an abort is never overwritten); `mark_stop_string()` (S07: finishes as
    "stop", never over an abort); `reset_for_recompute()` (drops
    `num_computed_tokens` and the table, sets `PREEMPTED`, keeps the output; raises
    `RuntimeError` without changing anything while the table still holds blocks; it does not
    refuse a finished sequence).

`nanoserve/scheduler/scheduler.py`:

- `class RequestTooLargeError(ValueError)`: a request no schedule could ever run.
- `ScheduledSequence(seq: Sequence, num_tokens: int)`, a dataclass: one sequence chosen for this
  step and its query length.
- `SchedulerOutput(scheduled: list[ScheduledSequence] = [], num_preempted: int = 0)`, a
  dataclass, with properties `is_empty`, `num_batched_tokens`, `num_prefill`, and `num_decode`.
  **The last two classify by chunk length, not by phase:** `num_prefill` counts scheduled
  entries with more than one token, `num_decode` those with exactly one, so a one-token prompt's
  prefill, and the last one-token chunk of a chunked prompt, count as decode.
- `Scheduler(policy: SchedulerPolicy, allocator: BlockAllocator, block_size: int)`;
  `block_size` must equal the policy's, else `ValueError`. Attributes `policy`, `allocator`,
  `block_size`, `waiting: deque[Sequence]` (queued and preempted, in priority order), and
  `running: list[Sequence]` (resident, oldest first).
  - `worst_case_blocks(seq: Sequence) -> int`: `ceil((P + M - 1) / block_size)`.
  - `check_admissible(seq: Sequence) -> None`: raises `RequestTooLargeError` when `P + M` is
    above `max_model_len`, when `worst_case_blocks` is above the pool, or, with chunked prefill
    off, when the largest prefill step (`P + M - 1` with preemption on, `P` with it off) is above
    `max_num_batched_tokens`; the message names the request, the quantity, the limit, and the
    check. It changes nothing.
  - `add_sequence(seq: Sequence) -> None`: raises `ValueError` when the sequence is not fresh
    (status WAITING, no output tokens, nothing computed, no block table) or its `request_id` is
    live (in `waiting` or `running`, whatever its status, a finished-but-unfreed sequence
    included), and `RequestTooLargeError` when `check_admissible` fails. Atomic: every check runs
    before the queues, the allocator, or the sequence change. An id is reusable once the
    sequence has been through `free_finished` or `abort`.
  - `abort(request_id: str) -> bool`: a waiting, running, or preempted sequence becomes
    `FINISHED_ABORTED` with `finish_reason == "abort"`, leaves its queue, and returns its blocks;
    returns True. An unknown id returns False, and **so does a sequence that is finished but not
    yet freed** (its status and reason are left alone, and it still needs `free_finished`). Apply
    aborts between steps, never while a step is in flight.
  - `free_finished(seq: Sequence) -> None`: releases the blocks and removes the sequence from both
    queues; `ValueError` for an unfinished one (left alone); idempotent.
  - `has_unfinished() -> bool`, and properties `num_running` and `num_waiting`.
  - `schedule() -> SchedulerOutput`: decides one step. The scheduled sequences come running
    first (oldest first), then newly admitted ones (arrival order); every one gets at least one
    token, the total is at most `max_num_batched_tokens`, and `len(running)` never exceeds
    `max_num_seqs` (a resident sequence that is not scheduled this step keeps its place and its
    blocks). Phase A gives each running sequence its next chunk and, when the free blocks run
    out and preemption is on, evicts the newest running sequence (recompute: its blocks are
    freed, its output is kept, and it goes to the front of `waiting`); evictions are counted in
    `num_preempted`. Phase B admits from the head of `waiting` in order, never skipping the
    head, and is skipped in any step that preempted. It never raises `OutOfBlocksError` (every
    allocation is pre-checked) and nothing in it catches an allocator error. With the engine
    following the step protocol below, a valid pool, and no blocks taken by hand, it returns a
    non-empty output whenever `has_unfinished()` is true, with preemption on or off, chunked
    prefill on or off. It raises `RuntimeError` in two cases: a finished sequence is still in
    `running` (before anything changes; the message names `free_finished`), and the oldest
    running sequence cannot get its blocks even with every other sequence evicted (the pool is
    smaller than admission assumed; the oldest is put back at the front of `running` and the
    newer sequences stay in `waiting`, so `abort` still works). After the call, every running
    sequence's block table already holds `num_computed_tokens + num_scheduled_tokens` tokens, so
    the engine builds the slots of this step from `seq.block_table` without allocating.
  - The step protocol, as `FakeEngine.step` in `tests/scheduler_helpers.py` does it: call
    `schedule()`; for each scheduled entry read `seq.will_sample_this_step()` BEFORE advancing;
    run the forward pass; call `seq.advance_computed()`; when it samples, `append_output_token`
    with a plain `int`, then `check_stop`, and when that returns True call
    `scheduler.free_finished(seq)` right away.

Sampler (`nanoserve.engine`, exports `SamplingMetadata`, `build_sampling_metadata`,
`make_generator`, `sample`), frozen in S06. `nanoserve/engine/sampler.py`:

- `SamplingMetadata(temperatures, top_k, top_p, is_greedy)`, a frozen dataclass of four
  one-dimensional tensors with one entry per logits row, on the logits device:
  `temperatures` float32, `top_k` int64 (zero or below disables the cut), `top_p` float32 (any
  value of at least 1.0 disables the cut), `is_greedy` bool.
- `build_sampling_metadata(params: Sequence[SamplingParams], device: str) -> SamplingMetadata`:
  packs one `SamplingParams` per row, in row order. A temperature too large for float32 is
  clamped to the float32 maximum; `is_greedy` is `SamplingParams.is_greedy`, so only a
  temperature of exactly 0 is greedy, and a temperature too small for float32 (such as 1e-50) is
  stored as 0.0 but stays stochastic.
- `make_generator(seed: int, device: str) -> torch.Generator`: the seed is checked as
  `SamplingParams` checks it (an `int` in `-2**63` to `2**64-1`; `None`, `bool`, float, str, and
  out-of-range values raise `ValueError`), and a negative seed `s` behaves as `s + 2**64`. Seed 0
  is a seed: there is no truthiness test.
- `sample(logits: torch.Tensor, meta: SamplingMetadata, generators: Sequence[torch.Generator |
  None]) -> torch.Tensor`: one token id per logits row, int64, on the logits device (zero rows
  give an empty tensor). `logits` is `(rows, vocab)` float32, float16, or bfloat16; any other
  dtype, float64 included, raises. Everything is validated before any generator is used, so a
  rejected call leaves every generator where it was. Every failure is a `ValueError`, checked in
  this order: logits not 2-D; logits dtype; zero columns; each meta tensor's shape, dtype, and
  full device (in the order temperatures, top_k, top_p, is_greedy); the length of `generators`
  (one entry per row); per non-greedy row, a missing generator, a non-`torch.Generator`, and a
  generator on another device type than the logits; non-finite `temperatures` and `top_p` (any
  row, greedy included); a negative temperature; and any row of the logits whose maximum is not
  finite (a NaN, a +inf, or an all `-inf` row; a row with some `-inf` entries and a finite
  maximum is accepted).
  - Greedy rows take one batched `argmax`, and their generator entries are ignored whatever
    they are (None is fine, and the generator is not advanced).
  - Every other row draws from its generator. Rows that share a generator object are one group,
    groups in order of first appearance, and each group runs the whole pipeline (sort, scale,
    truncate, softmax, one `multinomial` call) on its own slice of rows. A request with its own
    seeded generator is a group of one, so its token depends only on that generator and its own
    logits row, whatever else is in the batch. This is bitwise on CPU and MPS (checked at 151936
    columns too). It starts at the logits the sampler receives; the model's logits are not
    batch-invariant.
  - Scaling: sort descending, subtract each row's maximum, then divide by the temperature
    clamped into `[1e-5, float32 max]` (a temperature below 1e-5 acts as 1e-5). Truncation:
    top-k by rank first (ties never change the count), then top-p on the distribution
    renormalized over the top-k survivors (an entry is removed when the mass before it already
    reaches `top_p`; the first entry is never removed; `top_p >= 1.0` skips the cut).
  - Cost: reading the checks back takes `meta.is_greedy.tolist()` and four `bool(...)`
    reductions per call, so up to five device-to-host reads on a GPU.

Engine (`nanoserve.engine`, frozen in S07; also exports `EngineError`, `EngineGenerators`,
`LLM`, `LLMEngine`, `ModelRunner`, `ModelRunnerOutput`, `OutputProcessor`, and `RequestOutput`
next to the sampler names above). `nanoserve` itself exports `LLM`, `LLMEngine`, `EngineConfig`,
`SamplingParams`, `RequestOutput`, and `__version__` (`AsyncEngine` is S08). The code is in
`nanoserve/engine/{llm_engine,model_runner,sequence}.py`.

`nanoserve/engine/llm_engine.py`:

- `LLMEngine(config: EngineConfig)`. The constructor loads the model with `build_model` (once),
  builds `Tokenizer(model_path)`, and then checks, in this order: the checkpoint names at least
  one EOS id (else `ValueError` naming the path); `max_model_len` (None means the checkpoint's
  `max_position_embeddings`, 40960 for Qwen3-0.6B and 32768 for Gemma 3 1B; a larger explicit
  value raises `ValueError`, after the weights are resident). It sizes the pool: an explicit
  `num_kv_blocks` is kept, otherwise `compute_num_kv_blocks(_free_kv_bytes(device),
  gpu_memory_utilization, bytes_per_token, block_size)`. It wires the allocator, the `KVCache`,
  the scheduler (`SchedulerPolicy.from_engine_config` on the resolved copy), the runner, the
  output processor and the generators, and logs `engine_ready` (INFO) with `model`,
  `num_kv_blocks`, `block_size`, `max_model_len`, `device`, `dtype`, and `kv_budget_bytes` (None
  when `num_kv_blocks` was explicit). The caller's config is never changed.
  - Attributes: `config` (the resolved copy, with `max_model_len` and `num_kv_blocks` filled),
    `logger`, `model`, `model_config`, `model_path`, `tokenizer`, `eos_token_ids` (a tuple,
    exactly `model_config.eos_token_ids`; the tokenizer's own EOS id is never consulted),
    `max_model_len`, `allocator`, `kv_cache`, `scheduler`, `runner`, `output_processor`,
    `generators`. The private `_seqs: dict[str, Sequence]` maps a request id to its live
    scheduler sequence; an entry always means a live sequence, and it is dropped, with the
    generator and the processor state, in the step that finishes the request.
- `add_request(prompt: str | None = None, sampling_params: SamplingParams | None = None,
  request_id: str | None = None, prompt_token_ids: list[int] | None = None) -> Sequence`: exactly
  one of `prompt` and `prompt_token_ids`. `prompt` is encoded with the tokenizer's special
  tokens (a Gemma prompt gets its one BOS). `sampling_params=None` means `SamplingParams()`.
  Atomic: it raises `ValueError` (both or neither prompt, an empty prompt, an id at or above
  `model_config.vocab_size` in the prompt or in `stop_token_ids`, a request id that is still
  queued or running) or `RequestTooLargeError` without changing the scheduler, the allocator,
  the processor, the generators, or `_seqs`. Between steps only.
- `abort_request(request_id: str) -> bool`: True when a live request was found and dropped
  (scheduler blocks, generator, processor state, and the `_seqs` entry); an unknown id returns
  False and changes nothing. Between steps only.
- `has_unfinished() -> bool`.
- `step() -> list[RequestOutput]` (under `torch.inference_mode()`): schedule, run the model,
  sample one token for each sequence that reaches its frontier this step, advance every scheduled
  sequence, then `OutputProcessor.process` per sampled row, in row order. A finished request
  gets `free_finished`, its generator released, and its processor state dropped in the same
  step. An idle engine returns `[]`; a step in which every scheduled sequence is still inside its
  prompt runs the model and returns `[]`. An empty schedule while requests are unfinished raises
  `EngineError`. A logits row with no finite maximum fails only that request (D8): it is aborted,
  `finish_reason` is `"error"`, its output has `token_id=None`, and the healthy rows are sampled
  again with their own generators. Any other exception propagates and the engine is then not
  reusable. With the logger at DEBUG it calls `log_step` with `num_scheduled`,
  `num_batched_tokens`, `num_sampled`, `num_finished`, `num_preempted`, `num_waiting`,
  `num_running`, and `num_free_blocks` (Python ints only, behind `isEnabledFor`).
- `class EngineError(RuntimeError)`: the engine cannot continue from this state (an empty
  schedule with work queued); `LLM` also raises it after an error finish.
- `EngineGenerators(engine_seed: int, device: str)`: `shared` (the engine generator, seeded with
  `engine_seed`; 0 is a seed), property `num_cached`, `for_rows(rows: Sequence[tuple[str,
  SamplingParams]]) -> list[torch.Generator]` (the shared generator for a row whose `seed` is
  None, else one generator per request id, created once and cached), and `release(request_id)`
  (an id with none is fine).
- `NON_CUDA_KV_BUDGET_BYTES = 2 * 1024**3`, read at call time, and `_free_kv_bytes(device: str)
  -> int` (CUDA: `torch.cuda.mem_get_info()[0]`; else the constant).
- `LLM(model: str = "Qwen/Qwen3-0.6B", **engine_kwargs)`: builds `LLMEngine(EngineConfig.from_env(
  model=model, **engine_kwargs))`, kept as `LLM.engine`. `generate(prompts: list[str],
  sampling_params: SamplingParams | list[SamplingParams] | None = None) -> list[str]` returns one
  text per prompt in prompt order; a bare `str` for `prompts` raises `TypeError`, a list of the
  wrong length raises `ValueError` before anything is queued. `chat(messages_list:
  list[list[dict[str, str]]], sampling_params=None) -> list[str]` renders each chat with
  `Tokenizer.apply_chat_template` straight to ids (no second BOS). Both are atomic on the way in
  (a prompt that fails to queue aborts the ones already queued and re-raises), run the engine
  until it is idle (so also requests added through `llm.engine`, whose outputs are dropped), and
  return the concatenated `delta_text`, so a text never holds a stop string or the stop token. If a
  request ends with `"error"`, the others run to completion and then `EngineError` names the
  failed ids (the engine stays usable). Any other exception aborts this call's requests (a
  failing abort is logged, never raised over the original) and propagates; the engine is then
  not guaranteed to be reusable.

`nanoserve/engine/sequence.py`:

- `RequestOutput(request_id: str, seq_id: int, token_id: int | None, delta_text: str, finished:
  bool, finish_reason: str | None, num_output_tokens: int)`, a dataclass. `token_id` is None
  only on an error finish. `delta_text` can be empty (held back) and can carry text of earlier
  tokens. `finish_reason` is `"stop"` (EOS id, `stop_token_ids`, or a stop string), `"length"`,
  `"error"`, or None while running.
- `OutputProcessor(tokenizer: Tokenizer, eos_token_ids: Collection[int])`: `eos_token_ids` must
  be a non-empty `list`, `tuple`, `set`, or `frozenset` of ints (`bool` is not an int), else
  `ValueError`. State per registered sequence, keyed by `seq_id`: its incremental detokenizer and
  the text held back. `num_registered`; `register(seq)` (`ValueError` for a registered
  `seq_id`); `process(seq, token_id) -> RequestOutput` (`KeyError` for an unregistered sequence,
  nothing changed); `fail(seq) -> RequestOutput` (an error output with no token and no text,
  state dropped; the engine sets `finish_reason = "error"` before calling it); `cleanup(seq)`
  (idempotent). **The caller calls `cleanup(seq)` after an output with `finished=True`**, or the
  state stays registered for good.
  - `process` order (D7): append the token and record its timing; `done = seq.check_stop(eos)`;
    a token-level stop (EOS or a stop token id) is not decoded (only the detokenizer is
    flushed), any other token goes through `add_token`, plus `flush()` when `done`; only then
    `pending = held + delta`; the leftmost match over all stop strings emits `pending[:start]`,
    calls `seq.mark_stop_string()` and discards the rest; with no match and not done it holds
    the longest suffix of `pending` that is a proper prefix of a stop string; done without a
    match emits everything. Nothing of a stop string is ever emitted.

`nanoserve/engine/model_runner.py`:

- `ModelRunner(model: PagedCausalLM, kv_cache: KVCache)`, attributes `model`, `kv_cache`,
  `device`; `execute(scheduled: Sequence[ScheduledSequence]) -> ModelRunnerOutput`. It must run
  right after `Scheduler.schedule()` and before anything advances; it never advances a sequence.
  It builds `input_ids`, `positions`, and one context-slot tensor per sequence
  (`block_table.slots_for_range(0, end)`), calls `AttentionMetadata.from_context_slots`, runs
  `model.forward(input_ids, positions, kv_cache, meta)` (no `block_tables` or `seq_lens`) and
  `compute_logits` on the last row of each sequence that samples, under `torch.no_grad()`. It
  raises `ValueError` for an empty batch and for an entry whose `num_tokens` differs from its
  sequence's `num_scheduled_tokens`.
- `ModelRunnerOutput(logits, sampling_seqs, sampling_metadata)`, a dataclass: `logits` is
  `(len(sampling_seqs), vocab)` in the model dtype (zero rows allowed), and `sampling_metadata`
  has one entry per row, in schedule order.

Other S07 changes to frozen interfaces:

- `Sequence.check_stop(eos_token_ids: int | Collection[int] | None) -> bool` (the S06 parameter
  was `eos_token_id: int | None`, so a keyword call `eos_token_id=` breaks; an `int` still
  works). `None`, one int, or a `list`, `tuple`, `set`, or `frozenset` of ints; `str`, `bytes`,
  `bytearray`, `bool` entries, a dict, or anything else raise `ValueError` before the sequence
  is touched. The order is unchanged: a stop token id, then any EOS id unless `ignore_eos`,
  then `max_tokens`. `ignore_eos` turns off the whole list; `stop_token_ids` always apply.
- `Sequence.mark_stop_string() -> None`: finishes as `FINISHED_STOPPED` with `"stop"` (a stop
  string completing on the last allowed token beats `length`); an aborted sequence is left alone.
- `AttentionMetadata.from_context_slots(context_slots: list[torch.Tensor], query_lens: list[int])
  -> AttentionMetadata` (a classmethod in `nanoserve/attention/paged_attention.py`):
  `slot_mapping` is the concatenation of the last `query_lens[i]` entries of `context_slots[i]`,
  int64, on the slots' device. `ValueError` for an empty batch, a length mismatch, a
  `query_lens` entry that is not an int of at least 1 or that exceeds its context, and a context
  that is not a 1-D int64 tensor or sits on another device type. It inspects shapes, dtypes,
  devices, and Python values only (no device sync), so slot values are not checked (risk 9).

Golden ids (`tests/golden/<model with "/" as "__">.<device>.<dtype>.json`: four files,
`Qwen__Qwen3-0.6B` and `google__gemma-3-1b-it`, each on `cpu.float32` and `mps.bfloat16`):

- Keys: `model`, `device`, `dtype`, `torch`, `transformers`, `machine_note`, `max_tokens`,
  `engine` (`block_size` 16, `max_num_batched_tokens` 256, `num_kv_blocks` 128, `seed` 1234),
  `batch` ("all cases submitted together"), `hf_match_len` (an int on CPU, None on MPS), and
  `cases`. A case has `name`, `prompt_text` or `messages` (the chat case), `max_tokens`,
  `prompt_token_ids`, `output_token_ids`, and `finish_reason`. The cases are `short-1`,
  `short-2`, `short-3`, `long-chunked` (278 Qwen3 and 271 Gemma prompt tokens, past the 256
  budget, so chunked), `chat` (ends on an EOS id with `"stop"`: Qwen3 24 ids ending on 151645,
  Gemma 16 ids ending on 106), and, for Gemma only, `past-window` (595 prompt tokens, past the
  512 window). Every other case ends with `"length"` at 24 ids.
- The ids are exact only on the machine and versions recorded in the file (Apple M6, torch
  2.15.0, transformers 5.22.2). `hf_match_len` is the minimum, over the cases that diverge from
  Hugging Face greedy `generate`, of the leading ids they share; a case that matches in full
  does not diverge; with none diverging it is the longest engine output. The test compares that
  many leading ids of every case.
- `scripts/record_golden.py --model <id> --device cpu|mps [--out-dir DIR]`: records one pair.
  It submits all cases to one engine at once, runs it twice with a fresh engine each time, and
  writes nothing unless both runs agree; on CPU it also runs HF `generate` per case and refuses
  to write when a case shares fewer than `MIN_HF_MATCH` (12) ids with HF while either side has
  more. Weights come from `$MODEL_DIR` (default `./models`). Regenerate only on purpose, one
  pair at a time. It exports `case_specs`, `golden_path`, `run_engine`, `hf_greedy_ids`,
  `check_hf_matches`, `checkpoint_path`, and the constants the tests pin.
- `make test-golden` is `uv run pytest -m "parity and not cuda" -rs tests/test_golden.py`
  (needs both real checkpoints). Its CI-safe tests (no weights, no `parity` mark) read the JSON
  only: every case present, stored prompts equal the recorder's specs, the `engine` block equals
  the recorder's constants, and each Gemma prompt starts with exactly one BOS id.

Test helpers (S08 and later sessions may reuse them):

- `tests/tiny_model.py`: `TINY_DIMS` (vocab 97, hidden 48, intermediate 80, 5 layers, 6 query
  heads, 2 KV heads, `head_dim` 16, max positions 256, `rms_norm_eps` 1e-5, `rope_theta` 54321.0;
  an import-time `assert` keeps every dimension distinct); `MATRIX_STD = 0.2`,
  `NORM_JITTER = 0.25`; `CONFIG_EOS_TOKEN_ID = 11`, `GENERATION_EOS_TOKEN_IDS = [11, 13]`;
  `write_tiny_checkpoint(path, *, seed=0, tie_word_embeddings=True, rope_style="theta") ->
  Path`, which writes `config.json`, `generation_config.json`, and `model.safetensors`
  (`rope_style="theta"` is the published format with a top-level theta and `rope_scaling: null`;
  `"parameters"` is what transformers 5 writes); `load_hf_reference(path, device="cpu")`, the HF
  FP32 eager eval-mode oracle; `random_token_ids(n, seed=0)`.
  - S05: `TINY_GEMMA_DIMS` (the `TINY_DIMS` values plus `sliding_window` 7, `query_pre_attn_scalar`
    24, `rope_local_theta` 1234.0, and `layer_types` `[sliding, sliding, full, sliding, full]`,
    with its own import-time distinctness assert); `write_tiny_gemma_checkpoint(path, *, seed=0,
    tie_word_embeddings=True, config_style="parameters" | "published") -> Path` (`"parameters"`
    is what transformers 5 writes; `"published"` is the flat format without `layer_types`, with
    `sliding_window_pattern: 2`; the tensors are identical but HF derives different layer types,
    so do not compare logits across styles); `load_hf_gemma_reference(path, device="cpu")`;
    `GEMMA_CONFIG_EOS_TOKEN_IDS = [1, 9]` and `GEMMA_GENERATION_EOS_TOKEN_IDS = [1, 9, 12]`.
- `tests/model_helpers.py`: `PagedRunner(model, *, num_blocks, block_size=4, seed=0)`, which owns a
  pool, a scrambled allocator, and one block table per sequence id (attributes `model`, `kv`,
  `allocator`, `tables`); `run(work: dict[int, list[int]]) -> Tensor` (hidden states of one flat
  step) and `step(work) -> dict[int, Tensor]` (float32 CPU logits of each sequence's last new
  token); the `slot_mapping` it builds is the last `query_lens[i]` entries of each
  `context_slots[i]`. Also `hf_last_logits(hf, ids) -> Tensor` (HF's float32 CPU logits for the
  last position; since S05 it passes `logits_to_keep=1`, so HF projects one row), `assert_close(
  actual, expected, tol)` (`torch.equal` when `tol == 0`), and `blocks_for(block_size, *totals) ->
  int` (the blocks for those sequence lengths plus 4 spare). The `device` fixture is not shared;
  each test file defines its own.
- `tests/test_gemma3.py`, `tests/test_parity.py`: `test_parity.py` has one `MODELS` table over
  both models (id, tokenizer `add_special_tokens`, prompts, expected lengths, tolerances by device
  and case); the Gemma window tests are 512, 513, and 640 tokens plus a 640-token prefill with 3
  decode steps; Gemma prompts carry BOS. A missing checkpoint is a setup error (`pytest.fail` with
  the path and the command), not a skip.

- `tests/scheduler_helpers.py` (S06; its own module because `conftest.py` stays self-contained):
  `BLOCK_SIZE = 5`; `FIXTURES = {"length": (12, 40), "pool": (7, 200)}` (`(num_blocks,
  max_model_len)`: the length one never binds on the pool, the pool one never binds on the model
  length); `make_scheduler(num_blocks, max_model_len, *, max_num_batched_tokens=64,
  max_num_seqs=3, block_size=BLOCK_SIZE, **policy) -> Scheduler`; `fixture_scheduler(name)`;
  `make_seq(prompt_len=7, max_tokens=4, request_id=None, **sampling) -> Sequence`;
  `place_running(scheduler, seq, num_tokens)` (does by hand what `schedule()` does);
  `snapshot(scheduler)`; `default_sample_token(seq, step)`; `check_invariants(scheduler,
  output=None, *, oldest=None)`, which states what must hold after every `schedule()` call:
  the pool is accounted for, the resident cap holds, a waiting sequence holds no table, and a
  running table holds `num_computed_tokens + num_scheduled_tokens` tokens; with `output` also
  the liveness checks (not empty while work is queued, the oldest is scheduled, each chunk is at
  least one token, the total is within the budget, and with chunked prefill off every scheduled
  sequence samples); `StepRecord`, `Trace`, `FakeEngine(scheduler, *, sample_token=None,
  eos=None, check=True)` with `step()` and `run(max_steps=500)`, and `run_to_completion(
  scheduler, *, sample_token=None, eos=None, max_steps=500, check=True) -> Trace`. `FakeEngine`
  is the step protocol in code (no model, no tensors).
- `tests/test_sampler.py` carries its own `EngineGenerators` copy (`for_rows`, `release`) and
  `test_engine_wiring_example`, the contract S07 built into `nanoserve.engine.EngineGenerators`
  (the engine tests exercise the real one).
- `tests/engine_helpers.py` (S07; its own module because `conftest.py` stays self-contained):
  - Constants: `VOCAB_SIZE` 97, `DEFAULT_SPECIAL_IDS = (9, 11, 12, 13)`, `PRINTABLE_ASCII` (the
    95 printable characters), `TABLE_CHARS` (space to `z`), `PAD_TOKEN`, `EOS_TOKEN`,
    `CHECKPOINT_SEED = 0`, and `POOL_BLOCKS = 40`.
  - `build_engine_tokenizer(path, special_ids=DEFAULT_SPECIAL_IDS) -> Path`: a 97-id tokenizer
    that matches the tiny models and carries `CHAT_TEMPLATE` of `tests/tiny_tokenizer.py`. Ids 0
    (`<|pad|>`, also the unk) and 1 (`<|eos|>`, the tokenizer's own EOS) are always special,
    and so is every id in `special_ids` (named `<|special_N|>`, skipped on decode). Each other id
    is one printable character, taken in order. **With the default specials the table has 91
    characters, ids to `chr(32)` through `chr(122)`: only space to `z`. The last four,
    `{|}~`, get no id and encode to unk id 0 (decoding to `''`), and a newline run encodes to one
    unk id** (so does the template's newline). Use only space to `z` in tests; more special ids
    shrink the table further.
  - `write_tiny_engine_checkpoint(path, *, arch="qwen3" | "gemma3", seed=0, eos_ids=None,
    tie_word_embeddings=None, eos_special=True) -> Path`: the tiny model and its tokenizer.
    `eos_ids` rewrites `eos_token_id` in both `generation_config.json` and `config.json` (the
    loader merges the two, so rewriting one would leave the other's ids in the list) and makes
    those ids special tokens, unless `eos_special=False` (they stay ordinary characters whose
    text is visible; ids that are in `DEFAULT_SPECIAL_IDS` anyway stay special). Default EOS ids:
    Qwen [11, 13], Gemma [1, 9, 12]. **A tied tiny Gemma repeats one token under greedy
    decoding**, so anything that needs varied output passes `tie_word_embeddings=False`.
  - `write_gate_checkpoint(path, arch, **kwargs)`: `CHECKPOINT_SEED` and an untied Gemma (R4).
  - `tiny_config(path, **overrides) -> EngineConfig`: CPU, FP32, `block_size` 3, `max_num_seqs`
    4, `max_num_batched_tokens` 7, seed 1234, `num_kv_blocks` 40. Every tiny-engine request must
    pass an explicit `SamplingParams(max_tokens=M, ...)` with `ceil((P + M - 1) / block_size)`
    at most 40: the default `max_tokens` of 128 is rejected by that pool.
  - `hf_greedy_ids(hf_model, prompt_ids, n)`: `n` greedy ids by full-recompute argmax in FP32 on
    CPU with `logits_to_keep=1` (pair it with `load_hf_reference` or `load_hf_gemma_reference`);
    `greedy(max_tokens, **kwargs)`, `run_all(engine, *, max_steps=200)` (steps until idle and
    fails on the bound), `run_request(engine, prompt_ids, params, request_id="r")`,
    `greedy_run(engine, prompt_ids, n)`, and `assert_drained(engine, pool=POOL_BLOCKS)` (no
    request, no blocks, no processor or generator state left).
  - `tests/model_helpers.py`'s `PagedRunner` keys are `Hashable` now (the engine tests use string
    request ids).

Test-run commands (a command-line `-m` replaces the default `-m 'not parity'`, so each spells out
`not parity` unless it runs parity on purpose):

- Fast gate (CPU, CI): `uv run pytest -m "not mps and not cuda and not parity"` (`make test`);
  at S07, 1662 passed, 1 skipped, 317 deselected in 13.01 s.
- MPS gate: `uv run pytest -m "mps and not parity"` (`make test-mps`); add `-rs` to see skips
  (the one skip since S06 is the float64 sampler case); at S07, 280 passed, 1 skipped, 1699
  deselected in 5.37 s.
- Parity gate: needs BOTH checkpoints in `./models/`. First `uv run python
  scripts/download_model.py --model Qwen/Qwen3-0.6B` (ungated, 1.5 GB), then `uv run --env-file
  .env python scripts/download_model.py --model google/gemma-3-1b-it` (gated, about 2.04 GB;
  needs `HF_TOKEN` in `.env` and the license accepted on huggingface.co). Then
  `uv run pytest -m "parity and not cuda" -rs tests/test_parity.py`, which is
  `make test-parity` (about 36 s at S05, 39 to 41 s at S06, and 37.03 s at S07 on the Apple M6
  and two models, one FP32 copy at a time). `-rs` must show no skips on the Mac.
- Golden gate (S07): needs the same two checkpoints. `uv run pytest -m "parity and not cuda" -rs
  tests/test_golden.py`, which is `make test-golden`: 12 passed, 6 deselected in 32.34 s at S07
  (30 to 35 s in the earlier runs). Run it whenever the engine, the runner, the sampler, the
  scheduler, or a model changes. The golden ids must not change except on purpose, with
  `scripts/record_golden.py`, one model and device pair at a time.
- One test by node id: add the marker the test carries, for example
  `uv run pytest -m "not parity" tests/test_gemma3.py::test_name`, or `-m parity` for a parity
  test.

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
  `dense_oracle(batch, sliding_window=None) -> torch.Tensor`, dense attention that never touches
  the pool (S05: with a window it slices the last `window` keys of each row, independent of the
  mask the reference uses).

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
    the kv, attention, and model packages import helpers across modules as private names. The two
    helpers accept different things (`block_allocator`'s takes any `numbers.Integral`, `config`'s
    takes `int` and numpy integers, bool rejected). Today: `layers.py` imports the one in
    `kv/block_allocator.py`; `loader.py` imports the one in `config.py`; `gemma3.py` imports the
    loader's private `_positive_finite` (new in S05); `base.py` imports `_is_integer_dtype` and
    `_ACCEPTED_INTEGER_DTYPES` from `layers.py`; `model/__init__.py` imports `_ALLOWED_DTYPES`
    from `config.py` and `_check_attention_backend` from `base.py`. Consolidate them (for example
    one public helper in `nanoserve/utils`) when next touching config, and decide then which rule
    wins, since swapping one for the other changes what is accepted.
11. Multi-GPU: attention's `_validate` compares device type, not the full device, so on a
    multi-GPU host a wrong-index device fails after the write. Multi-GPU is a design non-goal;
    this is noted only.
12. The scheduler wastes recompute under memory pressure (S06 ruling, see the decisions): with
    chunked prefill on, a preempted sequence that is not the oldest can be re-admitted with a
    partial chunk and evicted again. It is bounded by the oldest sequence's remaining tokens and
    never hangs. Nothing measures it yet; S09 and S13 decide whether to fix it (see their
    to-dos).
13. The sampler's reproducibility claim stops at its input: a seeded request gets the same token
    from the same logits row whatever else is in the batch, but the model's logits are not
    batch-invariant, so an engine-level seeded run can differ with the batch around it. S07's
    tests and any README claim must say "given the same logits row".
14. The sampler and the S06 scheduler ran on CPU and MPS only. The sampler's tolerance tables
    are keyed `cpu` and `mps` and its `device` fixture has no `cuda` parameter, so S10 has
    nothing to run on the T4 until it adds one (see the S10 to-do).
15. The golden ids and the real-model gates are machine-specific and are not run in CI: the files
    record Apple M6, torch 2.15.0, transformers 5.22.2, and the Linux runner runs only the
    tiny-checkpoint tests (plus the golden tests that read the JSON alone). On another machine
    or a new torch or transformers version, a golden mismatch means look first (a near-tie
    flipped by rounding, as Qwen3's MPS `short-1` and `long-chunked` do against CPU) and
    re-record only on purpose, one pair at a time, with `scripts/record_golden.py`.
16. On CPU and MPS the KV pool comes from the constant `NON_CUDA_KV_BUDGET_BYTES` (2 GiB), a
    chosen number and not a measurement of free memory (S07 decision D5); see the S09 to-do.

New to-dos from S02, by session:

1. Every text comparison (the S04 and S05 parity gates compare logits; text comparisons first
   appear in S07 golden tests and S08 server tests): do not assume streamed text equals
   `decode(output_ids)`.
   - For a Metaspace-style tokenizer the stream equals
     `decode(prompt_tail + output) - decode(prompt_tail)`, and the first output token keeps its
     leading space only if the prompt tail decodes to non-empty text (a tail of only special tokens
     is skipped, so the space is still dropped).
   - That equality holds for byte-level BPE (Qwen3). It does not hold for a ByteFallback decoder
     (Gemma 3): the stream and the one-shot decode can differ on invalid byte runs.
2. S06 (sampler, scheduler): torch takes a seed modulo 2**64, so every negative seed `s` is the
   same seed as `s + 2**64` (for example -1 and 2**64-1); do not special-case only -1.
   `stop_token_ids` entries are bounded 0 to 2**63-1 and are not checked against the vocab size.
   Done in S06 for the seeds: `make_generator` has no truthiness test and no special case
   (`test_seed_zero_is_honored`, `test_negative_seeds_equal_wrapped_seeds`). The
   `stop_token_ids` part was done in S07: `add_request` checks them against the vocabulary size.
3. S07 (engine), done in S07 (see "Earlier to-dos that S07 resolved"):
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
4. S08 (server), still open: a tokenizer without a chat template makes `apply_chat_template` raise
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
   type; a bare `except RuntimeError` would also swallow those two bugs. Done in S06: every
   `allocate_for` in `schedule()` is pre-checked and nothing catches an allocator error.
2. S07 (engine), sizing (done in S07, `LLMEngine.__init__`): take `EngineConfig.num_kv_blocks`
   from `compute_num_kv_blocks`, which never returns below 1 (it raises `ValueError` when not
   even one block fits), or check `>= 1` yourself, because `EngineConfig` validates only at
   construction. This replaces the S02 handoff to-do on this point: the function now handles the
   clamp, and S07 still has to assign its result rather than a hand-computed number.
3. S07 (engine), metadata (done in S07, `from_context_slots` and `ModelRunner`): build
   `AttentionMetadata` so that `slot_mapping` equals the concatenation of the last
   `query_lens[i]` entries of each `context_slots[i]`, with int64 tensors on the model device.
   Nothing checks this, and a mismatch makes attention run over stale or zero K/V without an
   error. Consider a constructor that derives `slot_mapping` from
   `context_slots` and `query_lens` (the PR #40 review suggested
   `AttentionMetadata.from_context_slots`; it is parked as S07 work). `tests/paged_helpers.py`
   already derives it that way.
4. S18 (copy-on-write): `BlockTable.fork` shares blocks without copy-on-write, and
   `blocks_needed_to_add` does not count a shared partial tail. S18 must add the copy block to
   that count and likely a predicate such as `needs_copy_on_write(num_new_tokens)`, and must
   replace the `RuntimeError` in `allocate_for`.

New to-dos from S04, by session:

1. S05 (Gemma 3 1B): done in S05. `ModelConfig` has the Gemma fields; `text_config` nesting is
   answered by rejecting the multimodal config (see the S05 decisions); `rms_norm_gemma`,
   `geglu_mlp`, and `scaled_embedding` exist (`swiglu_mlp` and `linear` were left as they were:
   no `approximate_gelu` argument and no `bias` were needed); `load_config` relaxes the
   per-layer rope, `layer_types`, and sliding-window rules for `gemma3_text` and keeps them for
   `qwen3`; the model-level checks moved to `PagedCausalLM` with each constructor validating its
   own config fields; the gated download and the `eos_token_id` list work (the script and
   `build_model` read `HF_TOKEN` through `hf_token_from_env` and never print it).
2. S07 (engine, model runner), done in S07 (`ModelRunner`, `LLMEngine`):
   - Build `AttentionMetadata` for real (see the S03 to-do 3). `PagedRunner` in
     `tests/model_helpers.py` shows the invariant and is test code only.
   - `ModelConfig.max_position_embeddings` is the checkpoint's field (40960 for Qwen3-0.6B,
     32768 for Gemma 3 1B), not necessarily the context length `FACTS.md` section 1 quotes
     (32,768). Decide `max_model_len` on purpose.
   - Take the stop ids from `model.config.eos_token_ids`, not from the tokenizer's single
     `eos_token_id`; for Qwen3-0.6B that is `[151645, 151643]`, for Gemma 3 1B `[1, 106]`.
   - The default MPS dtype is BF16, and the BF16 smoke test (`test_bf16_forward_runs_on_mps` in
     `tests/test_qwen3.py`) measured a maximum difference of 0.0878 on a logit range of 7.346, a
     fraction of 0.0120 (the bound is 0.2), so S07's golden ids are per device and dtype. Gemma
     in BF16 on MPS was only smoke-tested on the tiny model (0.0432 on a range of 7.285, a
     fraction of 0.0059; the bound is 0.06 of the range, `BF16_FRACTION` in `tests/test_gemma3.py`).
   - `build_model` reads the weights on every call; load once and reuse the model.
   - `forward` ignores `block_tables` and `seq_lens` on the reference backend.
3. S10 (Triton): `attention_backend="triton"` raises `NotImplementedError` naming S10 today, from
   `_check_attention_backend` in `nanoserve/model/base.py`; `build_model` and the constructor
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
     which raises the load peak from about 2.4 GB to about 3.0 GB. (The Gemma checkpoint has no
     such copy.)
   - Unexpected weight keys are ignored, as HF ignores them.
   - The `device` fixture is duplicated in each test file, because importing it from a helper
     module trips ruff F401 and F811.
   - Two `_is_int` helpers with different acceptance rules (see risk 10).
5. Parity is on demand only. The parity tests are deselected by default, need both downloads
   (Qwen3-0.6B 1.5 GB, and the gated Gemma 3 1B about 2.04 GB; see the test-run commands), and are
   not run in CI. No `.github/workflows/parity.yml` nightly exists yet, although design section 6
   describes one. The Makefile target `test-parity` runs the gate locally. A missing checkpoint is
   a setup error with a non-zero exit, not a skip.
6. CI platform: the tiny-model CPU `torch.equal` cases passed on the Linux CI runner as well as
   on the Mac: the layer functions, the BF16 RMSNorm, and the 1-token prefill (S04), plus the
   cases listed under S05 to-do 7. If a later torch or BLAS change breaks one, re-measure it
   (R11) and record the new number in the comment; do not loosen a tolerance without a
   measurement.
7. Tolerances come from one run per device on one machine (S04's fix wave saw two identical MPS
   runs on this Mac; MPS values can vary in the last digit, and the 10 times margin is there for
   that). A different Mac or torch version needs a re-measurement before a failure is read as a
   bug.
8. Not run in S04 or S05: CUDA, and BF16 or FP16 parity on the real models. S10 measures the T4
   (FP16).

New to-dos from S05, by session:

1. S06 (scheduler, sampler): nothing new is required. The window does not change block
   accounting: a sequence still holds every KV block, including those outside the window. S06
   confirmed it: the scheduler's block counts are the plain ones.
2. S07 (engine), done in S07 (the golden tests check one BOS per Gemma prompt):
   - Gemma's tokenizer adds BOS (the chat template and `add_special_tokens=True` both do). Do not
     double BOS when building prompts: the parity tests use BOS because Gemma's attention sink is
     BOS (the 1-token case is `[BOS]` alone).
   - Gemma is the ByteFallback tokenizer case (S02 to-do 1 and S02 to-do 3): the stream and the
     one-shot decode can differ.
   - Gemma 3 1B's `max_position_embeddings` is 32768 (see S04 to-do 2).
   - `build_model` returns `tuple[PagedCausalLM, ModelConfig, str]`; the model objects expose the
     same `forward` and `compute_logits`, so the runner needs no per-model branch except stop ids
     and the tokenizer.
3. S10 (Triton): `paged_attention_triton` must accept `sliding_window` with the same rule (`p -
   window < c <= p`, keyword-only, `None` for full causal) and Gemma's `query_pre_attn_scalar`
   scale arrives as `scale`; the Triton path and CUDA were not run in S05 (no CUDA). The tiny
   Gemma checkpoint, the dense oracle with `sliding_window`, and the window boundary tests in
   `tests/test_paged_attention.py` are the harness to reuse.
4. S18 (prefix caching or any block-freeing): the window mask uses the row position `s_len -
   q_len + j`, which assumes `context_slots` starts at absolute position 0. Freeing blocks
   outside the window, or trimming a prefix, needs a position offset in the attention metadata.
5. A later optimisation, not done: slice K/V to the last `window + q_len - 1` keys, and free the
   blocks outside the window on local layers. The reference gathers and masks everything.
6. Library facts to keep in mind: HF 5.22.2 ignores `attn_logit_softcapping` in its attention
   call (the engine rejects both softcaps, and the error says "not implemented", not that HF
   applies it); transformers 5 writes `layer_types`, nested `rope_parameters`, and a private
   `_sliding_window_pattern`, while the published `google/gemma-3-1b-it` config is flat with
   `sliding_window_pattern: 6`, `rope_theta` 1000000, `rope_local_base_freq` 10000,
   `sliding_window` 512, `query_pre_attn_scalar` 256 (equal to `head_dim`), no
   `tie_word_embeddings` key, vocab 262144, 340 tensors, BF16 weights.
7. The exact-0 CPU parity assertions are machine-specific (Apple M6, torch 2.15.0, transformers
   5.22.2). The Linux CI `test` job also passes the tiny-model exact-0 cases:
   `PREFILL_TOL[("cpu", n)]`, `PUBLISHED_TOL["cpu"]`, `BUILD_MODEL_TOL`, and
   `ALL_FULL_VS_HF_TOL` in `tests/test_gemma3.py`, and `PREFILL_TOL[("cpu", 1 | 5 | 17)]`,
   `EQUAL_HEAD_TOL`, and `BUILD_MODEL_TOL` in `tests/test_qwen3.py`. The real-model parity cases
   do not run in CI. On another machine or a new torch or transformers version, a CPU failure
   means re-measure and record a labelled bound (R11), never loosen by guess.
8. The parity gate loads two models (2 to 4 GB in FP32 each, one at a time), so it needs the RAM
   and about 39 to 41 s on the Apple M6 (36 s at S05).
9. Parked minors from S05 (see the S05 decisions for the list): abstract base hooks, the Qwen3
   `layer_types` length check, an `index.json` check in the download script, `WINDOW_TOL` and
   `LONG_DECODE_TOL` outside the `MODELS` table, the `load_config` use of
   `SUPPORTED_MODEL_TYPES`, and an `inf` row for `rope_local_theta`.

New to-dos from S06, by session:

1. S07 (engine), the sizes and the lengths (done in S07, D4 and D5; the policy still always
   has chunked prefill on, D10):
   - Resolve `max_model_len` before `SchedulerPolicy.from_engine_config(cfg)`: it raises
     `ValueError` when `cfg.max_model_len` is None. Decide it on purpose (see S04 to-do 2:
     `ModelConfig.max_position_embeddings` is the checkpoint's field, not necessarily the
     context length). `enable_chunked_prefill` is not an `EngineConfig` field, so the policy
     built from a config always has it on; decide whether to expose it.
   - Drop the reference engine's own `prompt >= max_model_len` check. `add_sequence` raises
     `RequestTooLargeError` (a `ValueError`) for a request that can never run, and that
     replaces it.
   - `Sequence` lives in `nanoserve/scheduler/request.py` and the roadmap's cross-session list
     names it under `nanoserve.scheduler`, while the S07 row lists `engine/sequence.py`. Decide in
     the S07 plan (a re-export is the cheap option); do not fork the class.
2. S07 (engine), stopping (done in S07, D3, D6, and D7):
   - Widen `Sequence.check_stop` to the EOS list. Today it takes `eos_token_id: int | None`; the
     engine has `model.config.eos_token_ids` (`[151645, 151643]` for Qwen3-0.6B, `[1, 106]` for
     Gemma 3 1B). `test_stops_on_any_eos_id` is the gate. The sampler and the scheduler do not
     look at the EOS list at all.
   - Call `scheduler.free_finished(seq)` for every finished sequence right after `check_stop`
     returns True. A finished sequence left in `running` makes the next `schedule()` raise
     `RuntimeError`.
   - Read `seq.will_sample_this_step()` before `advance_computed()` (it is computed from the
     scheduled range); `FakeEngine.step` in `tests/scheduler_helpers.py` is the step protocol
     in code.
   - `Sequence.append_output_token` does not validate. Pass plain ints (`.item()` or
     `.tolist()` on the sampler's tensor), not tensors or numpy integers.
   - `Sequence.reset_for_recompute` does not refuse a finished sequence; only the scheduler's
     preemption calls it, so the engine should not.
   - Do not read `SchedulerOutput.num_prefill` and `num_decode` as phase counts: they classify
     by chunk length (a one-token prompt's prefill, and the last one-token chunk of a chunked
     prompt, count as decode). Count phases from the sequences if a metric needs them.
3. S07 (engine), aborts (done in S07, `LLMEngine.abort_request`): `Scheduler.abort(request_id)`
   returns a bool and must be applied between steps, never while a step is in flight (queue
   aborts from the server and apply them at the top of the loop). It returns False for a
   sequence that is finished but not yet freed; such a sequence needs `free_finished`. Release
   the request's generator on abort too (below).
4. S07 (engine), the sampler wiring (done in S07, `EngineGenerators` and D8; the contract was
   `EngineGenerators` and `test_engine_wiring_example` in `tests/test_sampler.py`):
   - Build the engine generator with `make_generator(config.seed, device)`, with no truthiness
     test on the seed (0 is a seed), and share it among the unseeded rows.
   - A request with `params.seed is not None` gets its own generator, created once with
     `make_generator(params.seed, device)` and cached for the request's life, never rebuilt per
     step (that would repeat the first draw). Release it when the request finishes AND when it
     is aborted: request ids are reusable once `free_finished` or `abort` has run, so a stale
     cache entry would hand a new request with the same id the old one's stream.
   - Every sampling row carries a generator unless it is greedy (`sample` raises `ValueError`
     for a non-greedy row with `None`); a greedy row may carry `None`.
   - Pass `compute_logits` output straight in (float32, float16, or bfloat16 are accepted; any
     other dtype raises), with one logits row per scheduled sequence that samples, in the same
     order as the `SamplingParams` given to `build_sampling_metadata`.
   - `sample` raises `ValueError` on a non-finite logits row (no random numbers are consumed).
     Convert it into an engine error: it means the model step produced NaN or infinity, and the
     engine should fail that step or its requests, not return a token.
   - Any seeded-reproducibility test at engine level must say "given the same logits row" (risk
     13), and golden ids stay per device and dtype (S04 to-do 2).
5. S08 (server), still open: map `RequestTooLargeError` (a `ValueError`) to HTTP 400 with the other
   validation errors; its message names the request, the quantity, the limit, and which of the
   three checks fired.
6. S09 and S13 (bench, profile): measure the preempt and re-admit waste (risk 12) before
   changing it. Count preemptions (`SchedulerOutput.num_preempted`) and the prefill tokens
   computed and then discarded on the bench workloads; the reviewer's repro wasted 40 prefill
   tokens over 5 preemptions on a pool of 4 blocks. The options are a Phase A clamp that
   shrinks a non-oldest sequence's chunk to the free blocks, or a small free-block watermark in
   Phase B; either changes the liveness-critical algorithm, so re-run the fuzz and the
   random-workload test. S09 also compares sampling against vLLM: top-k is applied before top-p
   here, as in Hugging Face and vLLM.
7. S13 (profile): the sampler reads the checks back with `meta.is_greedy.tolist()` and four
   `bool(...)` reductions per call (up to five device-to-host reads on a GPU), builds one index
   tensor per generator group, and runs one pipeline and one `multinomial` per group, so its
   cost grows with the number of distinct generators in a step. Fold the finiteness checks into
   one reduction if the profile shows it.
8. S10 (CUDA): the sampler tests run on CPU and MPS only. Add a `cuda` parameter to the `device`
   fixture of `tests/test_sampler.py` (the tolerance tables `TEMP_TOL`, `TOPK_TOL`, `TOPP_TOL`,
   and `THIRDS_TOL` are keyed `cpu` and `mps`, so a `cuda` key is needed, measured per R11), and
   check that the FP16 logits path and a CUDA generator behave as on MPS.
9. S18 (prefix caching, speculative decoding, copy-on-write):
   - Admission rule (b) uses `P + M - 1` tokens because the last sampled token's KV is never
     written (`Scheduler.worst_case_blocks`, `check_admissible`). Anything that writes that
     token's KV (speculative decoding, S18's copy-on-write extra block) must revisit it.
   - Phase B's inline arithmetic `_ceil_div(chunk, block_size) > num_free_blocks`, and the
     fresh `BlockTable` it creates, assume a sequence with no resident blocks. Prefix or shared
     blocks change it (there is a comment in `schedule()`); `blocks_needed_to_add` also still
     does not count a shared partial tail (S03 to-do 4).
10. Cleanup, any session that touches these files:
    - The random-workload test's tokens come from `default_sample_token`, which uses
      `seq.seq_id`, and `seq_id` comes from a process-wide counter. Stop hits and preemption
      counts (about 170 to 180 over 400 seeds) therefore vary with test order, and a failing
      seed may not reproduce when run alone. Use a per-case index instead. The aggregate
      assertions are not at risk.
    - `tests/test_scheduler_schedule.py` is 853 lines and `tests/test_sampler.py` is 1067 lines
      for 246 lines of sampler code (PR #47 finding 7). Split the first (the random-workload
      test could have its own file) and merge the overlapping sampler tests when next touched.
    - The upper bound of the temperature clamp in `sample` (`_FP32_MAX`) is unreachable now and
      can go; `_MIN_TEMPERATURE` could become `torch.finfo(torch.float32).tiny` (PR #47
      finding 6, deferred by ruling).
    - `SchedulerPolicy` accepts a `max_num_batched_tokens` below `block_size`, which
      `EngineConfig` rejects; the policy docstring does not say so.
    - Two cosmetic nits from the PR #46 re-review: a 112-character test comment, and one
      assertion repeated per parametrized field in `test_policy_is_immutable`.
    - The per-task minor lists are in the session ledger (`.superpowers/sdd/`, not committed).

Earlier to-dos that S06 resolved: S02 to-do 2 (the seed part), S03 to-do 1 (`OutOfBlocksError`
handling), the S06 items of the earlier Next-session list (oversize requests are rejected at
admission by `RequestTooLargeError`, `test_oversize_request_rejected`; there is no swap
preemption mode, and `preemption_mode="swap"` raises in both `EngineConfig` and
`SchedulerPolicy`), and S05 to-do 1 (nothing was needed).

New to-dos from S07, by session:

1. S08 (server and `AsyncEngine`):
   - Build `AsyncEngine` (S07 decision D2): the engine thread, the queue of adds and aborts that
     is applied between steps (never during one), and `test_disconnect_frees_blocks`. An abort
     must also drop the request's generator and processor state, which `abort_request` does.
   - Map the `ValueError`s of `add_request` and `RequestTooLargeError` to HTTP 400 (S06 to-do 5;
     the interface list above names every case), and the chat-template `ValueError` too.
   - `chat_template_kwargs` and `enable_thinking`: `LLM.chat` applies the template without
     `enable_thinking`, so on Qwen3 the answer can start with visible `<think>` text and run out
     of `max_tokens` before any answer (the final review's finding 5; only the docstring says so
     now). The golden chat case avoids it with `/no_think`.
   - `EngineError.texts` (final review minor 4, deferred by ruling): `LLM.generate` raises
     `EngineError` after the other requests finish, and the finished texts are lost, so in a
     batch of 100 prompts one non-finite row costs 99 texts. Attach the per-prompt texts (None
     for a failed prompt) when S08 settles the exception's shape. The server streams per request
     and does not lose them.
   - `EngineError` is also what `step()` raises for an empty schedule with work queued (a
     scheduler bug, after which the engine is not reusable), while an error finish leaves the
     engine usable. The server should tell the two apart; a split into two types is the option.
   - A token that ends a request (EOS or a stop token id) is not decoded into the text (D7). This
     was reported to match OpenAI and vLLM and is not verified here: S11's text diffs must watch
     it.
   - Stop strings are searched over a whole released detokenizer chunk and the leftmost start
     wins, so around incomplete UTF-8 a stop string that starts early beats one that starts later
     but ends first (the `OutputProcessor` docstring says so). `fail()` emits no held text (see
     the S07 rulings), so a request that ends with `"error"` shows none of its held near-miss.
   - Both S02 detokenizer items were left alone on purpose: the cap on a held window of lone
     continuation bytes or a literal U+FFFD (a stream of such tokens stalls and costs quadratic
     time, and a stop string inside a held run cannot match before the flush), and a token-id
     prompt that ends mid-glyph (reachable from `add_request(prompt_token_ids=...)` and from a
     `/v1/completions` that accepts ids).
   - `import nanoserve` now takes about 1.35 s (about 0.44 s of it `transformers` and about 0.63
     s `torch`, a Task 8 reviewer's measurement), because `nanoserve/__init__.py` imports the
     engine. A lazy module `__getattr__` is the option if the server or the CLI start-up cares.
   - `LLM.generate` steps the engine until it is idle, so it also runs requests added through
     `llm.engine` and drops their outputs (the docstring says so). The server should not share
     one engine with an `LLM.generate` caller.
   - `enable_chunked_prefill` is not exposed (D10), and the engine seed defaults to 0, so
     `SamplingParams()` samples at temperature 1.0 and repeats per process (D12).
2. S09 (bench):
   - `log_step` (DEBUG) carries `num_scheduled`, `num_batched_tokens`, `num_sampled`,
     `num_finished`, `num_preempted`, `num_waiting`, `num_running`, and `num_free_blocks`, all
     Python ints; it has no phase counts (S06 to-do 2). Count preemptions from `num_preempted`
     and measure the S06 re-admit waste (risk 12) before changing it.
   - On CPU and MPS the KV pool is sized from the constant `NON_CUDA_KV_BUDGET_BYTES` (2 GiB),
     scaled by `gpu_memory_utilization`: a chosen number, not a measurement of free memory. A
     benchmark row must record `num_kv_blocks` (the `engine_ready` log has it, with
     `kv_budget_bytes`), and a long request can fail with a pool-size `RequestTooLargeError`
     below `max_model_len`.
   - The runner rebuilds each running sequence's whole context slot list in Python every step
     (see S13).
3. S10 (CUDA, Triton):
   - The CUDA branch of `_free_kv_bytes` (`torch.cuda.mem_get_info()[0]`) is tested only with a
     monkeypatch (`tests/test_engine_setup.py`); nothing ran on a GPU. Check it on the T4, along
     with the engine and sampler paths on CUDA (the sampler tests have no `cuda` parameter, S06
     to-do 8).
   - `ModelRunner` passes no `block_tables` and no `seq_lens` to `model.forward`, because the
     reference backend ignores them; the Triton kernel needs them, so S10 adds them to the
     runner (S04 to-do 3).
   - `hf_greedy_ids` (in `scripts/record_golden.py` and in `tests/engine_helpers.py`) and every
     gate run on CPU FP32 only. The golden files cover CPU FP32 and MPS BF16; the T4 would be
     FP16 (S02 to-do 6) and needs its own recording or its own rule. Nothing decides it yet.
   - `nanoserve.engine` and the tests were run on the Mac only: CUDA was not run in S07.
4. S13 (profile):
   - Python cost of the runner: it rebuilds each sequence's whole context slot list every step
     (`block_table.slots_for_range(0, end)`), 0.41 ms per 2048-token context in a Task 5
     reviewer's measurement (about 26 ms per step at 64 such contexts, an extrapolation, not a
     measurement). Cache the slots per sequence or build them with tensor ops.
   - `sample` already reads back its checks per call (S06 to-do 7) and `step` adds a
     `.tolist()` of the sampled ids; the final review counted the syncs in `sampler._validate`.
5. S18 (prefix caching):
   - The runner builds `context_slots` from position 0 (`slots_for_range(0, end)`), the same
     assumption as S05 to-do 4. A sequence that shares or skips a prefix, or a block freed
     outside the window, needs a position offset in the metadata and a change in the runner.
6. Deferred minors from the S07 reviews (the per-task lists are in the session ledger under
   `.superpowers/sdd/`, not committed). Final review minors 7 and 8:
   - Minor 7, by ruling not fixed: a held near-miss (for example `"ST"` of the stop `"STOP"`) is
     not emitted when a request ends with an error, because `fail()` returns an error and no
     text. The plan's Review Focus 1 wording ("emitted when the request ends") holds for stop,
     EOS, and length only. A caller sees a truncated prefix if it kept the earlier deltas.
   - Minor 8: the `REJECTED` table in `tests/test_engine_setup.py` has no case where prompt plus
     `max_tokens` exceeds `max_model_len` with a pool large enough (the scheduler tests cover
     that path); `test_gemma_prompts_have_one_bos` and the CI-safe
     `test_gemma_golden_prompts_start_with_one_bos_id` overlap;
     `test_step_logs_python_ints_at_debug` and `test_log_step_does_not_sync` both check that the
     DEBUG payload is plain ints.
   - From the re-review (optional): `test_tight_pool_preempts_and_finishes_without_leaks` reads
     the private `engine.generators._per_request` (recording `num_cached` inside the spy would
     avoid it); the `write_tiny_engine_checkpoint` docstring omits that ids 0 and 1 are always
     special; the `LLM` docstring's dtype sentence could say "CPU is always FP32".
   - From the task reviews, never fixed: `Sequence.check_stop` rebuilds its EOS set on every call
     and accepts negative EOS ids (Task 1); `from_context_slots` does not compare the full device
     (a CUDA index mismatch), raises `AttributeError` for a non-tensor entry, and has docstring
     wording left (Task 2); the MPS order test's exact-0 rests on a mixed-step measurement by
     analogy (Task 5); the Qwen3 HF-oracle prompt `r2` sits at exactly 6 distinct tokens, the
     asserted minimum (Task 7); `_is_int` is imported from `nanoserve/config.py` by
     `engine/sequence.py` (risk 10).

Earlier to-dos that S07 resolved: S02 to-do 2 (the `stop_token_ids` part: ids at or above the
vocabulary size raise in `add_request`, D6), S02 to-do 3 (`log_step` guarded by `isEnabledFor`,
`finished=True` or `flush()` on every finish path, text built from the deltas; the held-window cap
and the mid-glyph prompt stay open, above), S03 to-do 2 (`compute_num_kv_blocks` in the
constructor, D5), S03 to-do 3 (`AttentionMetadata.from_context_slots`, used by `ModelRunner`),
S04 to-do 2 (`ModelRunner`; the stop ids come from `model_config.eos_token_ids`; `max_model_len`
is decided, D4; the model is loaded once), S05 to-do 2 (Gemma's BOS is not doubled and golden
tests check it; the Gemma stream is built from deltas), and S06 to-dos 1 to 4 (the sizes and
lengths, stopping, aborts, and the sampler wiring: `LLMEngine` and `EngineGenerators`). S06 to-do
5 and the S02 to-do 4 move to S08 (above).

## Next session

S08: OpenAI-compatible server, examples, smoke, and the first demo (design rows #10 and #11, so
issues #11 "[S08] Server" and #12 "[S08] Examples + smoke"; both numbers were checked with `gh
issue view`). The roadmap row lists two issues, and S02, S03, and S06 each shipped two issues as
two PRs, so expect the server first (`Closes #11`) and examples with the smoke script second
(`Closes #12`), then a close-out PR (`Refs #11, #12`); the S08 plan decides the split. Branches
are `feat/11-<slug>` and `feat/12-<slug>`. The row's files are `nanoserve/server/*` (issue #11
names `server/api.py` and `server/protocol.py`), `examples/*`, `scripts/smoke.sh`,
`tests/test_server.py`, and `docs/media/tapes/stream.tape`. The row's gates: the engine loop runs
off the asyncio event loop; `test_disconnect_frees_blocks`; `stream_options.include_usage`
returns exact token counts; the smoke script passes on MPS and, with the tiny model, on CPU in CI;
a demo GIF is in the README. Issue #11 also asks for `tests/test_server.py` to cover stream,
non-stream, chat, disconnect, and abort, for list prompts to yield one choice per prompt, for
`lifespan` instead of `on_event`, and for an oversize request to be rejected with HTTP 400 (not
500, not a hang). Compute: the Mac (MPS). First read this file, the S08 row of the roadmap
(`docs/superpowers/plans/2026-12-04-nanoserve-roadmap.md`), design section 7 rows #10 and #11,
issues #11 and #12, the S07 to-dos below, the S07 plan's decisions D2, D7, and D8
(`docs/superpowers/plans/2026-12-05-s07-engine-step-loop.md`), and the code of
`nanoserve/engine/llm_engine.py` and `nanoserve/engine/sequence.py`. Then write the S08 plan with
`superpowers:writing-plans`.

Starting facts from S07 (all verified in the merged code):

- `LLMEngine` is single-threaded: `add_request` and `abort_request` are for use between `step()`
  calls only. `AsyncEngine` does not exist (S07 decision D2). S08 builds it: an engine thread
  that owns the `LLMEngine`, a queue of adds and aborts applied at the top of each loop
  iteration, and a way to hand each `RequestOutput` to the event loop.
- `step()` returns one `RequestOutput` per sequence that sampled in that step. A response text
  is the concatenation of the `delta_text` values, so the stream and the non-stream paths agree.
  `token_id` is None only on an error finish. Usage counts come from `num_output_tokens` and the
  prompt length. An error finish (`finish_reason == "error"`) fails that request only; the engine
  stays usable.
- `EngineError` from `step()` means the scheduler scheduled nothing with work queued: the engine
  is not reusable after it.
- `add_request` raises `ValueError` (both or neither of `prompt` and `prompt_token_ids`, an empty
  prompt, an id at or above the vocabulary size in the prompt or in `stop_token_ids`, a request id
  that is still queued or running) or `RequestTooLargeError` (a `ValueError`), atomically. All of
  these are HTTP 400 material (S06 to-do 5).
- For chat, pass the ids of `Tokenizer.apply_chat_template(messages)` as `prompt_token_ids`:
  rendering to text and passing `prompt` doubles Gemma's BOS. A tokenizer without a chat template
  raises transformers' `ValueError` (S02 to-do 4).
- `SamplingParams()` defaults are temperature 1.0 and `max_tokens` 128, and the engine seed is 0.
  Choose the server's defaults on purpose.
- A seeded request gets its own generator, created once and released on finish, abort, and error;
  seed 0 is a seed. The model's logits are not batch-invariant (risk 13), so a server-level
  "same seed, same text" claim must say "given the same logits row".
- Linux CI runs the tiny-checkpoint tests only. `tests/engine_helpers.py`
  (`write_tiny_engine_checkpoint`, `tiny_config`) is the CPU-tiny model for the CI smoke; its
  tokenizer encodes only the characters space to `z` (see the interfaces).
- Commands: `make check`, `make test-mps`, and `make test-golden` (about 32 s) whenever the
  engine, the runner, the sampler, or the scheduler changes; golden ids must not change.

To-dos for S08 from the earlier sessions:

- The S07 to-dos for S08, S09, and S10 above (item 1 of "New to-dos from S07" is S08's list).
- S06 to-do 5 (map `RequestTooLargeError` to HTTP 400), S02 to-do 4 (the chat-template
  `ValueError` is a 400), and the S02 detokenizer items that S07 deferred (the cap on held
  U+FFFD windows, and a token-id prompt that ends mid-glyph).
- R1 (b) of the S06 plan is still flagged for Sourav (see the S06 decisions): it was merged
  under the PR text that flagged it.
- S11 to-do 8 and the other later-session items stay where they are.

Standing rules for the session:

- Reviewers and rechecks run on Opus at high effort, not extra-high (Sourav's instruction since
  S04, held through S07; it overrides the roadmap and `~/.claude/CLAUDE.md`). Implementers run on
  Sonnet at high effort. Reading (PR comments and the like) runs on Sonnet at high effort.
- Every pytest command spells out `not parity` (a command-line `-m` replaces the default). The
  real-model gates are run by name: `make test-parity` and `make test-golden`, after both
  checkpoints are downloaded.
- Each PR updates `docs/progress.yml` first, then runs `uv run python scripts/readme_sync.py`,
  then commits (a stale README fails the `readme` check).
- Ask Sourav before every merge.
- `tests/conftest.py` stays self-contained (`tests/test_conftest_markers.py` copies it into a
  `pytester` run); shared test helpers go in their own module, as `tests/engine_helpers.py`
  does.
- The model objects call `paged_attention_reference(query, key, value, kv_cache, layer, meta,
  scale, sliding_window=...)` with `key` and `value` shaped `(tokens, num_kv_heads, head_dim)`.
  Gemma passes `config.sliding_window` on its sliding layers and `None` on the full ones; Qwen3
  never passes it.
