# Handoff

State as of 2026-12-04, S01 in progress on branch `ci/1-bootstrap`.

## State

- S01 Tasks 1 to 5 are done. PR #34 is open; CI is green; it awaits review and merge. Branch
  protection and close-out are pending.
- The repo is public: https://github.com/sourav-dhar/nanoserve. Only `main` (LICENSE and README)
  is pushed so far; the bootstrap work lives on `ci/1-bootstrap`.
- Task 5 created 33 issues (#1 to #33) in four milestones: v0.1-baseline 18, v0.2-fast 8,
  v0.3-production 1, v1.0-companion 6. Labels, squash-only merge settings, and topics are set.
  Branch protection is not on yet; it is applied after the first green CI so that the check names
  `lint`, `test`, `readme`, and `gitleaks` exist.
- Code and docs on the branch: toolchain (`pyproject.toml`, `uv.lock`, `Makefile`), CI and
  gitleaks workflows, issue and PR templates, `LICENSE`, `SPEC.md`, `FACTS.md`, `STYLE.md`, the
  design and plans under `docs/superpowers/`, and the README framework (`scripts/readme_sync.py`,
  `docs/progress.yml`, `docs/assets/hero-{dark,light}.svg`).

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

- The commit trailer is `Co-Authored-By: Claude <noreply@anthropic.com>`. Sourav chose the generic
  trailer, and local history was rewritten once (message only) before the first push. The roadmap
  text that says `Claude Opus 5.5` is superseded.
- Sourav confirmed design section 13 (v1.0-companion) after the S01 plan was written, so there are
  four milestones.
- Branch protection is applied after the first green CI (see State).
- gitleaks runs as a pinned CLI over the full history with `.gitleaks.toml` (default rules plus
  Kaggle and Modal tokens); `GITLEAKS_VERSION` and `GITLEAKS_SHA256` are bumped together by hand.
  `make secrets` runs the same scan locally.
- `requirements.txt` (listed in design section 7 #0 and SPEC Part A) is replaced by
  `pyproject.toml` plus `uv.lock`.
- Hero files are `hero-dark.svg` and `hero-light.svg` (the roadmap's single `hero.svg` is
  superseded). Triton and vLLM badges carry no logo because simple-icons has no slug for them.
- The README results section shows only "measure with the harness" rows until S09 extends
  `render_results` in `scripts/readme_sync.py`.

## Known risks

1. Linux CI installs CPU torch (`uv.lock` resolves `+cpu` there). GPU hosts (Kaggle T4, Modal)
   would also receive CPU-only torch from the lock, and tests marked `cuda` would skip silently.
   S10 and S11 must add a GPU extra or conflicts group, or install the host's CUDA torch, and
   should consider an environment flag that turns a cuda skip into a failure.
2. `vllm` is no longer in the lock (it had pinned torch 2.14 and numpy 2.3 on Linux while macOS
   resolved newer ones). Linux and macOS now resolve the same torch (2.15.0, `+cpu` on Linux),
   numpy, transformers, and fastapi. S11 must install the pinned vLLM inside its own Modal image,
   or as an extra behind `[tool.uv] conflicts` with its own CUDA torch index.
3. A command-line `-m` replaces the `-m 'not parity'` in pytest `addopts`, so every command must
   spell out `not parity` itself (the Makefile targets and CI do).
4. Issue-body polish is deferred to each session's plan: #20 lacks the GPU logit-tolerance gate;
   #25 lacks "golden ids unchanged"; the S10 `scripts/kaggle_run.py` has no issue line; #6 should
   mention `ModelConfig.eos_token_ids`; #17 and #18 both mention the v0.1.0 tag; #26 should cite
   design section 12 (not section 3) for the compute policy.
5. Every commit on the PR branch (not only `f89be9b`) carries the same non-noreply author
   identity. Commits already pushed stay reachable after a squash merge and branch deletion, so
   they cannot be fully scrubbed. If this is to change, change the local git author email before
   any further push. Pending Sourav's decision.
6. `scripts/readme_sync.py` now validates its inputs (exit 2 with a one-line message; exit 1 means
   only a stale README), escapes pipes, rejects `<!--` in source values, and reads and writes
   utf-8. Badge colors must be quoted six-hex strings; an unquoted number is rejected.

## Close-out order (in the closing PR)

1. Set S01 to `status: done` (with `prs: [34]`) in `docs/progress.yml`.
2. THEN run `uv run python scripts/readme_sync.py`.
3. THEN commit. Running the sync before the status edit leaves the README stale and CI red.

## Next session

S02: config, utils, env report, tokenizer, streaming (design section 7 #1 and #2 = issues #2 and
#3). Read this file, the S02 row of the roadmap, and the design sections it cites; write the S02
plan first; cut branches from `main` once the S01 PR has merged.
