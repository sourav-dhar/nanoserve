# Handoff

State as of 2026-12-04, end of S01 work on branch `ci/1-bootstrap`.

## What is done

S01 Tasks 1 to 4 are committed on `ci/1-bootstrap`:

- Toolchain: `pyproject.toml` (Python 3.12, uv, ruff, pytest with `--strict-markers`), `uv.lock`,
  package skeleton, `Makefile`.
- CI: `.github/workflows/ci.yml` (lint, test, readme check) and a gitleaks workflow, plus issue
  and PR templates.
- Documents: `LICENSE`, `SPEC.md`, `FACTS.md`, `STYLE.md`, and the design and plans under
  `docs/superpowers/`.
- README framework: `scripts/readme_sync.py` generates the `progress`, `results`, and `stack`
  sections of `README.md` from `docs/progress.yml` and `bench/results/*.json`. Two hero SVGs
  (`docs/assets/hero-dark.svg`, `docs/assets/hero-light.svg`) use SMIL animation only.

Nothing is merged to `main` yet, and no remote exists.

## Still pending in S01

- Task 5: create the GitHub repo `sourav-dhar/nanoserve`, labels, milestones, and the issue
  backlog (needs Sourav's go-ahead).
- Task 6: push the branch, open the PR, turn on branch protection, review, merge, and close out.
  The real PR number goes into `docs/progress.yml` (`prs: []` for S01 until then; issue and PR
  numbers share one number space), then `uv run python scripts/readme_sync.py` and mark S01 `done`.

## Open issues

None exist on GitHub yet (see Task 5).

## Decisions

- Hero files are `hero-dark.svg` and `hero-light.svg` (the roadmap's single `hero.svg` is
  superseded). Triton and vLLM badges carry no logo because simple-icons has no slug for them.
- The README results section shows only "measure with the harness" rows until S09 extends
  `render_results` in `scripts/readme_sync.py`.
- Commits end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. The roadmap text
  says `Claude Opus 5.5`; this is pending Sourav's confirmation.
- gitleaks runs as a pinned CLI over the full history. `GITLEAKS_VERSION` in the workflow is
  bumped by hand.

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

## Next session

S02: config, utils, env report, tokenizer, streaming (design issues #1 and #2). Read this file,
the S02 row of the roadmap, and the design sections it cites; write the S02 plan first; cut
branches from `main` once S01's PR has merged.
