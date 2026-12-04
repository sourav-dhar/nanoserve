# Handoff

State as of 2026-12-04, S01 in progress on branch `ci/1-bootstrap`.

## State

- S01 Tasks 1 to 5 are done. Task 6 is pending: open PR #34, wait for the first green CI, run the
  independent review, merge, apply branch protection, and close out.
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
- gitleaks runs as a pinned CLI over the full history; `GITLEAKS_VERSION` is bumped by hand.
- Hero files are `hero-dark.svg` and `hero-light.svg` (the roadmap's single `hero.svg` is
  superseded). Triton and vLLM badges carry no logo because simple-icons has no slug for them.
- The README results section shows only "measure with the harness" rows until S09 extends
  `render_results` in `scripts/readme_sync.py`.

## Known risks

1. Linux CI installs CPU torch (`uv.lock` resolves `+cpu` there). GPU hosts (Kaggle T4, Modal)
   would also receive CPU-only torch from the lock, and tests marked `cuda` would skip silently.
   S10 and S11 must add a GPU extra or conflicts group, or install the host's CUDA torch, and
   should consider an environment flag that turns a cuda skip into a failure.
2. The `bench` extra (`vllm>=0.10`, Linux only) holds back the resolved versions of
   transformers, fastapi, torch, and numpy in the lock. Torch also differs by platform: 2.14.0+cpu
   on Linux and 2.15.0 on macOS.
3. A command-line `-m` replaces the `-m 'not parity'` in pytest `addopts`, so every command must
   spell out `not parity` itself (the Makefile targets and CI do).
4. Issue-body polish is deferred to each session's plan: #20 lacks the GPU logit-tolerance gate;
   #25 lacks "golden ids unchanged"; the S10 `scripts/kaggle_run.py` has no issue line; #6 should
   mention `ModelConfig.eos_token_ids`; #17 and #18 both mention the v0.1.0 tag; #26 should cite
   design section 12 (not section 3) for the compute policy.
5. The first public commit `f89be9b` carries the author's personal git email. Pending Sourav's
   decision.
6. Robustness items in the hand-rolled README generator are deferred: broken inputs exit 1 rather
   than 2, badge colors are not validated, pipes are not escaped in table cells, and file reads do
   not set an explicit utf-8 encoding.

## Close-out order (in the closing PR)

1. Set S01 to `status: done` (with `prs: [34]`) in `docs/progress.yml`.
2. THEN run `uv run python scripts/readme_sync.py`.
3. THEN commit. Running the sync before the status edit leaves the README stale and CI red.

## Next session

S02: config, utils, env report, tokenizer, streaming (design section 7 #1 and #2 = issues #2 and
#3). Read this file, the S02 row of the roadmap, and the design sections it cites; write the S02
plan first; cut branches from `main` once the S01 PR has merged.
