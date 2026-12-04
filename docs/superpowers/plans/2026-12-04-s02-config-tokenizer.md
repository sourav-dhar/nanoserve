# S02 Config, Utils, Tokenizer, Streaming Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port and fix `nanoserve/config.py`, `nanoserve/utils/*`, `scripts/env_report.py` (issue #2) and `nanoserve/tokenizer.py` with its incremental detokenizer (issue #3), so that later sessions import a device-aware config, debug-level step logging, and a streaming detokenizer that never loses held-back text.

**Architecture:** Two branches and two PRs, in order: Part A `feat/2-config-utils` (`Closes #2`), then Part B `feat/3-tokenizer-streaming` (`Closes #3`), cut from `main` after Part A merges. Each unit is read from the reference tree, rewritten with the fixes below, and test-driven. Tokenizer tests use a tiny tokenizer built locally with the `tokenizers` library, so CI needs no weights, no network, and no HF token.

**Tech Stack:** Python 3.12 (uv), torch 2.15.0, transformers 5.22.2, tokenizers 0.23.3, pytest 9.2.0, ruff (versions from `uv.lock`).

**Spec:** `docs/superpowers/specs/2026-12-04-nanoserve-design.md` §7 rows #1 and #2, §10, §12; roadmap `docs/superpowers/plans/2026-12-04-nanoserve-roadmap.md` row S02, Review Focus item 5, Cross-session interfaces; issues #2 and #3 (their acceptance criteria are binding).

## Global Constraints

The roadmap's Global Constraints all apply. In addition, for S02:

- Python 3.12 via uv only: every command is `uv run ...` or a `make` target; never the system Python.
- A command-line `-m` replaces the `-m 'not parity'` in pytest `addopts`, so every pytest command spells out `not parity`: fast gate `uv run pytest -m "not mps and not cuda and not parity"` (`make test`), MPS gate `uv run pytest -m "mps and not parity"` (`make test-mps`).
- Commits end with the trailer `Co-Authored-By: Claude <noreply@anthropic.com>`; PR bodies end with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.
- Reference tree `/Users/sourav/Workspace/capstone-mini-inference-engine-main` is read-only. Read each reference unit, then write the new file; never paste it unreviewed.
- `.env` in the repo is gitignored and holds real tokens. Never `cat`, `echo`, print, or log a value; check existence only (`test -n "$HF_TOKEN" && echo set`). Tests build token-shaped strings at runtime by concatenation, as `tests/test_repo_hygiene.py::_fake_tokens` does, so gitleaks stays green.
- Tests need no network, weights, or HF token. Tests that need MPS are `@pytest.mark.mps` and pass `device="mps"` explicitly; they never fall back to CPU.
- No module under `nanoserve/` imports `triton`, `flash_attn`, `flashinfer`, or `vllm` at module load, and importing `nanoserve` never initializes CUDA.
- Do not add fixtures or imports to `tests/conftest.py`: `tests/test_conftest_markers.py` replays its text inside `pytester`, so it must stay self-contained. Shared test helpers go in `tests/tiny_tokenizer.py`.
- Out of scope (later sessions): `nanoserve/__init__.py` exports (S07), stop-string matching and holdback (S07, roadmap Review Focus 4), `ModelConfig.eos_token_ids` and the EOS set (S04/S07), the `swap` scheduler path (S06).
- `FACTS.md` §0 governs docstrings, script output, and PR text: no number that is neither measured nor pinned in `FACTS.md`. Prose follows `STYLE.md`.
- Run `uv run ruff format . && uv run ruff check .` before every commit. The code blocks in this plan are not pre-formatted, and `make lint` runs `ruff format --check`.
- Monkeypatched seams (`torch.cuda.is_available`, `torch.backends.mps.is_available`, `shutil.which`, `nanoserve.config._*`, `nanoserve.utils.timing.now`) must be called through their module at call time. `from shutil import which` would bypass the patch.
- Subagents: implementers on Sonnet at high effort; reviewers on Opus at extra-high effort.

## Review Focus

1. **Running on a Mac with no CUDA** (roadmap item 5). Device auto-selects `mps`, the dtype is BF16 where MPS supports it, else FP32, and no CUDA- or Triton-only import fails at module load. Task 1 owns `test_device_autoselect`, `test_import_without_triton`, and `test_mps_smoke_with_explicit_device`.
2. **A stream that finishes while text is held back.** For example, `max_tokens` cuts the output after the token `caf\xc3` (half of `é`). The finishing call must return the held text (`caf` plus U+FFFD), and the concatenated deltas must equal a one-shot decode. Task 7 owns `test_flush_on_finish_returns_held_back_text` and `test_finished_flag_flushes_in_the_same_call`.
3. **An explicit device that is not available.** `device="cuda"` on the Mac must raise a `ValueError` that names `cuda`. The reference silently switched to CPU and FP32. Task 1 owns `test_explicit_unavailable_device_raises`; Task 2 owns `test_from_env_overrides_are_validated`.
4. **A CUDA GPU without native BF16 (Kaggle T4, sm75).** In torch 2.15, `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True`, so it returns True on a T4. The default dtype must check native support and pick FP32. Task 1 owns `test_default_dtype_cuda_without_native_bf16_is_fp32`.
5. **Invalid config or sampling values.** Examples: `block_size=0`, `gpu_memory_utilization=1.5`, `top_p=0`, `temperature=nan`, `top_k=0`, an empty stop string, `stop="\n"` passed as a bare string (it would become one stop per character), and bad values that reach the config through `from_env` overrides (the reference applied them with `setattr`, after validation had run). Each must raise `ValueError` at construction. Task 2 owns `test_engine_config_rejects_invalid` and `test_sampling_params_reject_invalid`.

## Rulings (decided in this plan)

- **R1 dtype fallback.** On CUDA, the default is BF16 only when the GPU supports it natively (`torch.cuda.is_bf16_supported(including_emulation=False)`, which needs sm80 or newer). Otherwise the default is FP32, as design §7 #1 says ("else FP32"). FP16 is never chosen silently. Its narrow range changes the numerics, so the caller opts in: S10's Kaggle T4 tests pass `dtype=torch.float16`, which matches design §3 ("Tests run in FP16"). On MPS, BF16 is used when a probe BF16 matmul succeeds, else FP32. On CPU, the default is FP32.
- **R2 devices.** `resolve_device` accepts `None`, `"auto"`, `"cuda"`, `"mps"`, and `"cpu"`. An explicitly requested device that is not available raises `ValueError`. Unknown strings, including `"cuda:0"`, raise `ValueError` (multi-GPU is a non-goal).
- **R3** `preemption_mode="swap"` is rejected when the config is built. Design §7 #7 says to drop it or raise `NotImplementedError`, so S06 implements recompute only.
- **R4** `attention_backend="triton"` requires the resolved device to be `cuda`. This is checked when the config is built, without importing triton.
- **R5** The per-step log goes through a new `log_step()` helper, which logs at DEBUG. `log_json` skips the JSON serialization when its level is disabled. S07's step loop must call `log_step`.
- **R6 detokenizer.** `add_token(token_id, finished=False)`: when `finished=True`, the same call also flushes, so flush-on-finish is part of the API and S07 does not have to remember it. The last 5 prompt tokens seed the decode window; the reference accepted `prompt_token_ids` but never used them, so a decoder that drops a leading space dropped it from the first output word. Every decode passes `clean_up_tokenization_spaces=False`, so streamed text equals one-shot text.
- **R7 `env_report`.** Credentials are reported as `set` or `not set`, never by value or length. The bandwidth table keeps only the three `FACTS.md` §3 rows; the reference also had L4, L40S, and A10G figures that are not in `FACTS.md`, and matched any A100, including the 80GB parts. `vllm` is detected with `importlib.metadata`, never imported. `nvidia-smi` and `sysctl` run without a shell and print nothing to stderr.
- **R8** `tokenizers` is added to the `dev` extra, because the tests import it directly (it is already in `uv.lock` through transformers).
- **R9** Part B is cut from `main` after the Part A PR merges. Both PRs edit the S02 entry in `docs/progress.yml` and the README, and branch protection is strict.
- **R10** `EngineConfig.from_env` also reads `NANOSERVE_DEVICE`. It joins `NANOSERVE_ATTENTION_BACKEND` in `.env.example`.

---

## Per-PR gates (run at the end of each part; `<N>` = issue, `<P>` = PR number)

- [ ] **G1 Local gates.** `make check`. Expected: ruff clean, pytest ends `passed` with no failures, `readme_sync --check` exits 0 silently. Then `make test-mps` (that is, `uv run pytest -m "mps and not parity"`; add `-rs` to show skip reasons). Expected: all MPS tests `passed`, none skipped (a skip means MPS was not used). If `gitleaks` is on PATH: `make secrets`, which must report no leaks. `git status --short` must not list `.env`.
- [ ] **G2 Open the PR.** `git push -u origin <branch>`, then `gh pr create --base main --title "<title>" --body-file <scratchpad>/pr-body.md`. Keep the body file in the scratchpad, never in the repo. The body follows `.github/pull_request_template.md`: `Closes #<N>`, what changed (bullets, including the rulings that apply), how it was tested (commands and their pass lines), Devices CPU and MPS ticked, README ticked. The last line is `🤖 Generated with [Claude Code](https://claude.com/claude-code)`. Note `<P>`.
- [ ] **G3 Progress and README.** Edit `docs/progress.yml` as the part says, run `uv run python scripts/readme_sync.py` (prints `README.md updated`), then `make readme-check`, then commit `docs/progress.yml README.md` with `docs: track S02 progress (#<P>)` and the trailer, and push.
- [ ] **G4 Independent review.** A fresh reviewer (Opus, extra-high effort) gets only `gh pr diff <P>`, the issue's acceptance criteria, and this plan's Review Focus, not the author's conclusions. Post its findings with `gh pr comment <P> --body-file <scratchpad>/review.md`; the body starts with the heading `## Automated review (Claude Opus)`. Fix each finding in a new commit (with the trailer) or answer it on the PR. `gh pr checks <P> --watch`: `lint`, `test`, `readme`, and `gitleaks` all pass.
- [ ] **G5 Merge.** Ask Sourav to merge. Do not merge yourself. After the merge: `git switch main && git pull --ff-only`.

---

## Part A: issue #2, branch `feat/2-config-utils`

This plan is the branch's first commit.

### Task 1: Device and dtype resolution, import safety

**Files:**
- Create: `nanoserve/config.py` (device and dtype functions only; dataclasses in Task 2)
- Test: `tests/test_config.py`, `tests/test_imports.py`

**Interfaces:**
- Consumes: nothing (reference: `nanoserve/config.py` `__post_init__`, whose silent cuda→cpu fallback is removed).
- Produces:
  - `DEVICES: tuple[str, ...] = ("cuda", "mps", "cpu")`, in auto-select priority order.
  - `resolve_device(preferred: str | None) -> str` returns `"cuda" | "mps" | "cpu"`. `None` or `"auto"` returns the first available device in `DEVICES`. An explicit device that is not available raises `ValueError("device 'cuda' was requested but is not available")`. Any other string raises `ValueError("unknown device '<x>'; expected one of auto, cuda, mps, cpu")`.
  - `default_dtype(device: str) -> torch.dtype`: `cuda` gives `bfloat16` if `_cuda_has_native_bf16()` else `float32`; `mps` gives `bfloat16` if `_mps_supports_bf16()` else `float32`; `cpu` gives `float32`; anything else raises `ValueError`.
  - Seams that tests monkeypatch: `_cuda_has_native_bf16() -> bool` returns `torch.cuda.is_bf16_supported(including_emulation=False)`. `_mps_supports_bf16() -> bool` is wrapped in `functools.cache` and runs a 2×2 BF16 matmul on `mps` inside `try`; it returns False on `RuntimeError` or `TypeError`. `default_dtype` must call both through the module globals, so the monkeypatches take effect.

- [ ] **Step 1: Write the failing tests in `tests/test_config.py`**

```python
import pytest
import torch

from nanoserve import config
from nanoserve.config import default_dtype, resolve_device


def _devices(monkeypatch, *, cuda: bool, mps: bool) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_device_autoselect(monkeypatch, cuda, mps, expected):
    _devices(monkeypatch, cuda=cuda, mps=mps)
    assert resolve_device(None) == expected
    assert resolve_device("auto") == expected


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_explicit_unavailable_device_raises(monkeypatch, device):
    _devices(monkeypatch, cuda=False, mps=False)
    with pytest.raises(ValueError, match=f"'{device}' was requested but is not available"):
        resolve_device(device)


def test_explicit_cpu_is_kept_when_accelerators_exist(monkeypatch):
    _devices(monkeypatch, cuda=True, mps=True)
    assert resolve_device("cpu") == "cpu"


@pytest.mark.parametrize("bad", ["gpu", "CUDA", "cuda:0", ""])
def test_unknown_device_raises(bad):
    with pytest.raises(ValueError, match="expected one of auto, cuda, mps, cpu"):
        resolve_device(bad)


def test_default_dtype_cuda_without_native_bf16_is_fp32(monkeypatch):
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: False)  # T4, sm75
    assert default_dtype("cuda") is torch.float32
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: True)  # A100, sm80
    assert default_dtype("cuda") is torch.bfloat16


def test_default_dtype_mps_follows_bf16_support(monkeypatch):
    monkeypatch.setattr(config, "_mps_supports_bf16", lambda: True)
    assert default_dtype("mps") is torch.bfloat16
    monkeypatch.setattr(config, "_mps_supports_bf16", lambda: False)
    assert default_dtype("mps") is torch.float32


def test_default_dtype_cpu_and_unknown():
    assert default_dtype("cpu") is torch.float32
    with pytest.raises(ValueError, match="auto"):
        default_dtype("auto")


@pytest.mark.mps
def test_mps_smoke_with_explicit_device():
    device = resolve_device("mps")
    dtype = default_dtype(device)
    assert device == "mps"
    assert dtype is torch.bfloat16  # BF16 matmul on MPS was verified on the M6 while planning
    x = torch.randn(8, 8, device=device, dtype=dtype)
    assert torch.isfinite(x @ x).all().item()
```

- [ ] **Step 2: Write the failing test `tests/test_imports.py`**

The test imports every module under `nanoserve/`, discovered with `pkgutil.walk_packages`, so later sessions' modules are covered without editing it. The imports run in a fresh interpreter with the GPU-only packages made unimportable.

```python
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLOCKED = ("triton", "flash_attn", "flashinfer", "vllm")
SCRIPT = """
import importlib, pkgutil, sys
for name in {blocked!r}:
    sys.modules[name] = None  # any `import <name>` now raises ImportError
import torch
import nanoserve
for info in pkgutil.walk_packages(nanoserve.__path__, "nanoserve."):
    importlib.import_module(info.name)
assert not torch.cuda.is_initialized(), "importing nanoserve initialized CUDA"
"""


def test_import_without_triton():
    proc = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(blocked=BLOCKED)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
```

- [ ] **Step 3: Run the tests to verify they fail**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_config.py tests/test_imports.py -v`
Expected: `ModuleNotFoundError: No module named 'nanoserve.config'` at collection, and pytest stops with `1 error during collection`. (`tests/test_imports.py` on its own already passes, because there is nothing to import yet. It stays as a guard.)

- [ ] **Step 4: Implement `DEVICES`, `resolve_device`, `default_dtype`, `_cuda_has_native_bf16`, `_mps_supports_bf16` in `nanoserve/config.py`**

Write a module docstring in the `STYLE.md` voice that states R1 and R2. `resolve_device` checks `torch.cuda.is_available()` before `torch.backends.mps.is_available()`.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_config.py tests/test_imports.py -v`
Expected: all pass. The mps test is deselected here.
Run: `uv run pytest -m "mps and not parity" tests/test_config.py -v -rs`
Expected: `test_mps_smoke_with_explicit_device PASSED`, not skipped.

- [ ] **Step 6: Commit**

```bash
git add nanoserve/config.py tests/test_config.py tests/test_imports.py
git commit -m "feat: resolve device (cuda, mps, cpu) and default dtype per device" -m "Co-Authored-By: Claude <noreply@anthropic.com>"
```

### Task 2: `EngineConfig` and `SamplingParams` with validation

**Files:**
- Modify: `nanoserve/config.py`, `.env.example` (add `NANOSERVE_DEVICE=auto` and `NANOSERVE_ATTENTION_BACKEND=reference` after `NANOSERVE_GPU_MEMORY_UTILIZATION`)
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: `resolve_device`, `default_dtype` (Task 1).
- Produces (frozen for S03 to S09; the field names match the reference):
  - `@dataclass class EngineConfig` with fields `model: str = "Qwen/Qwen3-0.6B"`, `model_dir: str = "./models"`, `dtype: torch.dtype | None = None`, `device: str = "auto"`, `seed: int = 0`, `block_size: int = 16`, `max_num_seqs: int = 128`, `max_num_batched_tokens: int = 8192`, `max_model_len: int | None = None`, `gpu_memory_utilization: float = 0.90`, `num_kv_blocks: int | None = None`, `enable_preemption: bool = True`, `preemption_mode: str = "recompute"`, `attention_backend: str = "reference"`. After `__post_init__`, `device` is always `"cuda" | "mps" | "cpu"` and `dtype` is always one of `float32`, `float16`, `bfloat16`. An explicit `dtype` is kept as given.
  - Validation in `__post_init__`; each failure raises `ValueError` naming the field. The rules: `block_size >= 1`; `max_num_seqs >= 1`; `max_num_batched_tokens >= block_size`; `max_model_len` is None or `>= 1`; `0 < gpu_memory_utilization <= 1`; `num_kv_blocks` is None or `>= 1`; `preemption_mode == "recompute"` (`"swap"` gives "swap preemption is not implemented"); `attention_backend in ("reference", "triton")`, and `"triton"` needs `device == "cuda"`; `dtype` is in the three allowed dtypes.
  - `EngineConfig.from_env(**overrides) -> EngineConfig` reads `MODEL_ID`, `MODEL_DIR`, `NANOSERVE_DEVICE`, `NANOSERVE_BLOCK_SIZE`, `NANOSERVE_MAX_NUM_SEQS`, `NANOSERVE_MAX_NUM_BATCHED_TOKENS`, `NANOSERVE_GPU_MEMORY_UTILIZATION`, and `NANOSERVE_ATTENTION_BACKEND`; an unset or empty variable means the default. It merges `{**env_values, **overrides}` and constructs once, so validation sees the final values and an unknown key raises `TypeError`. A non-numeric value raises `ValueError` naming the variable.
  - `@dataclass class SamplingParams` with fields `max_tokens: int = 128`, `temperature: float = 1.0`, `top_k: int = -1`, `top_p: float = 1.0`, `stop: list[str] = field(default_factory=list)`, `stop_token_ids: list[int] = field(default_factory=list)`, `ignore_eos: bool = False`, `seed: int | None = None`, and the property `is_greedy -> bool` (`temperature == 0.0`). The rules: `max_tokens >= 1`; `temperature` finite and `>= 0`; `top_k == -1` or `>= 1`; `0 < top_p <= 1`; `stop` is a `list` of non-empty `str`; `stop_token_ids` holds ints `>= 0`. S07 consumes `stop`; S02 adds no matching logic.

- [ ] **Step 1: Write the failing tests (append to `tests/test_config.py`; merge the new imports into the top import block, because ruff's E402 rejects mid-file imports)**

```python
import math

from nanoserve.config import EngineConfig, SamplingParams

ENV_VARS = (
    "MODEL_ID", "MODEL_DIR", "NANOSERVE_DEVICE", "NANOSERVE_BLOCK_SIZE",
    "NANOSERVE_MAX_NUM_SEQS", "NANOSERVE_MAX_NUM_BATCHED_TOKENS",
    "NANOSERVE_GPU_MEMORY_UTILIZATION", "NANOSERVE_ATTENTION_BACKEND",
)


@pytest.fixture
def cpu_only(monkeypatch):
    _devices(monkeypatch, cuda=False, mps=False)
    for name in ENV_VARS:  # a developer's shell must not leak into these tests
        monkeypatch.delenv(name, raising=False)


def test_engine_config_resolves_auto_on_a_mac(monkeypatch):
    _devices(monkeypatch, cuda=False, mps=True)
    monkeypatch.setattr(config, "_mps_supports_bf16", lambda: True)
    cfg = EngineConfig()
    assert (cfg.device, cfg.dtype) == ("mps", torch.bfloat16)


def test_engine_config_t4_defaults_to_fp32(monkeypatch):
    _devices(monkeypatch, cuda=True, mps=False)
    monkeypatch.setattr(config, "_cuda_has_native_bf16", lambda: False)
    cfg = EngineConfig()
    assert (cfg.device, cfg.dtype) == ("cuda", torch.float32)


def test_engine_config_keeps_explicit_dtype(cpu_only):
    assert EngineConfig(dtype=torch.bfloat16).dtype is torch.bfloat16
    assert EngineConfig(dtype=torch.float16).device == "cpu"


def test_engine_config_unavailable_device_raises(cpu_only):
    with pytest.raises(ValueError, match="'cuda'"):
        EngineConfig(device="cuda")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"block_size": 0}, "block_size"),
        ({"max_num_seqs": 0}, "max_num_seqs"),
        ({"block_size": 32, "max_num_batched_tokens": 16}, "max_num_batched_tokens"),
        ({"max_model_len": 0}, "max_model_len"),
        ({"gpu_memory_utilization": 0.0}, "gpu_memory_utilization"),
        ({"gpu_memory_utilization": 1.5}, "gpu_memory_utilization"),
        ({"num_kv_blocks": 0}, "num_kv_blocks"),
        ({"preemption_mode": "swap"}, "swap"),
        ({"attention_backend": "flash"}, "attention_backend"),
        ({"attention_backend": "triton"}, "triton"),  # resolved device is cpu
        ({"dtype": torch.float64}, "dtype"),
    ],
)
def test_engine_config_rejects_invalid(cpu_only, kwargs, match):
    with pytest.raises(ValueError, match=match):
        EngineConfig(**kwargs)


def test_from_env_reads_variables(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_BLOCK_SIZE", "32")
    monkeypatch.setenv("NANOSERVE_DEVICE", "cpu")
    monkeypatch.setenv("NANOSERVE_GPU_MEMORY_UTILIZATION", "0.5")
    cfg = EngineConfig.from_env(max_num_seqs=4)
    assert (cfg.block_size, cfg.device, cfg.gpu_memory_utilization, cfg.max_num_seqs) == (
        32, "cpu", 0.5, 4,
    )


def test_from_env_overrides_are_validated(cpu_only):
    with pytest.raises(ValueError, match="block_size"):
        EngineConfig.from_env(block_size=0)
    with pytest.raises(ValueError, match="'cuda'"):
        EngineConfig.from_env(device="cuda")
    with pytest.raises(TypeError):
        EngineConfig.from_env(no_such_field=1)


def test_from_env_bad_number_names_the_variable(cpu_only, monkeypatch):
    monkeypatch.setenv("NANOSERVE_MAX_NUM_SEQS", "many")
    with pytest.raises(ValueError, match="NANOSERVE_MAX_NUM_SEQS"):
        EngineConfig.from_env()


def test_sampling_params_greedy():
    assert SamplingParams().is_greedy is False
    assert SamplingParams(temperature=0.0).is_greedy is True


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_tokens": 0}, "max_tokens"),
        ({"temperature": -0.1}, "temperature"),
        ({"temperature": math.nan}, "temperature"),
        ({"top_p": 0.0}, "top_p"),
        ({"top_p": 1.01}, "top_p"),
        ({"top_k": 0}, "top_k"),
        ({"top_k": -2}, "top_k"),
        ({"stop": "\n"}, "stop"),  # a bare string would become per-character stops
        ({"stop": [""]}, "stop"),
        ({"stop_token_ids": [-1]}, "stop_token_ids"),
    ],
)
def test_sampling_params_reject_invalid(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SamplingParams(**kwargs)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_config.py -v`
Expected: collection error `ImportError: cannot import name 'EngineConfig'`.

- [ ] **Step 3: Implement `EngineConfig`, `EngineConfig.from_env`, `SamplingParams` in `nanoserve/config.py`, and add the two `.env.example` lines**

Keep the reference docstrings' content (the three serving budgets, the `num_kv_blocks` note), with Vizuara phrasing removed, in the `STYLE.md` voice. `__post_init__` resolves the device first, then the dtype, then validates.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_config.py tests/test_repo_hygiene.py -v`
Expected: all pass (`test_env_example_has_no_secrets` still passes with the new `.env.example` lines).

- [ ] **Step 5: Commit**

```bash
git add nanoserve/config.py tests/test_config.py .env.example
git commit -m "feat: add EngineConfig and SamplingParams with validation" -m "Co-Authored-By: Claude <noreply@anthropic.com>"
```

### Task 3: Logging and timing utils

**Files:**
- Create: `nanoserve/utils/__init__.py`, `nanoserve/utils/logging.py`, `nanoserve/utils/timing.py`
- Test: `tests/test_utils.py`

**Interfaces:**
- Consumes: nothing (reference: `nanoserve/utils/{__init__,logging,timing}.py`).
- Produces:
  - `get_logger(name: str = "nanoserve") -> logging.Logger`: idempotent, one stderr handler, `propagate=False`, level from `NANOSERVE_LOG_LEVEL` (default `INFO`). An unknown level raises `ValueError` naming `NANOSERVE_LOG_LEVEL`.
  - `log_json(logger: logging.Logger, event: str, *, level: int = logging.INFO, **fields: Any) -> None` returns before serializing when `not logger.isEnabledFor(level)`. The message is `f"{event} {json.dumps(fields, default=str)}"`.
  - `log_step(logger: logging.Logger, **fields: Any) -> None`, which is `log_json(logger, "step", level=logging.DEBUG, **fields)`. S07's step loop uses this.
  - `ENV_STAMP_KEYS: tuple[str, ...] = ("python", "platform", "nanoserve", "torch", "transformers", "vllm", "cuda_available", "mps_available", "cuda", "gpu_name", "gpu_memory_gb", "gpu_capability", "nvidia_driver", "chip")`.
  - `env_stamp() -> dict[str, Any]` always returns exactly `ENV_STAMP_KEYS`, with `None` for anything unknown. Package versions come from `importlib.metadata.version`, so `vllm` is never imported. CUDA fields are filled only when `torch.cuda.is_available()`. `nvidia_driver` comes from `nvidia-smi --query-gpu=driver_version --format=csv,noheader`. `chip` comes from `sysctl -n machdep.cpu.brand_string` on Darwin only. Both commands go through a private `_run(cmd: list[str]) -> str | None`, which returns None when `shutil.which(cmd[0])` is None, on a non-zero exit, or after a 5 s timeout, and always uses `capture_output=True` with no shell. The stamp never contains an environment variable's value.
  - `now() -> float` (`time.monotonic()`), `RequestTiming` (fields `arrival`, `first_token`, `token_times`, `finish`; methods `record_token(t=None)`, `record_finish(t=None)`; properties `ttft`, `itls`, `num_output_tokens`, `latency`), and `StepTimer` (a context manager with `.elapsed`). These are ported unchanged from the reference.
  - `nanoserve.utils.__all__ = ["ENV_STAMP_KEYS", "RequestTiming", "StepTimer", "env_stamp", "get_logger", "log_json", "log_step", "now"]`.

- [ ] **Step 1: Write the failing tests in `tests/test_utils.py`**

```python
import logging
import shutil
import sys

import pytest
import torch

from nanoserve.utils import (
    ENV_STAMP_KEYS, RequestTiming, StepTimer, env_stamp, get_logger, log_json, log_step, timing,
)


@pytest.fixture
def captured(caplog):
    # get_logger sets propagate=False, so caplog's root handler sees nothing unless attached.
    logger = get_logger("nanoserve.test.utils")
    logger.addHandler(caplog.handler)
    yield logger, caplog
    logger.removeHandler(caplog.handler)


def test_step_log_is_debug_not_info(captured):
    logger, caplog = captured
    logger.setLevel(logging.INFO)
    log_step(logger, step_ms=1.5)
    assert caplog.records == []
    logger.setLevel(logging.DEBUG)
    log_step(logger, step_ms=1.5)
    [record] = caplog.records
    assert record.levelno == logging.DEBUG
    assert record.getMessage() == 'step {"step_ms": 1.5}'


def test_log_json_skips_serialization_when_level_disabled(captured):
    logger, _ = captured
    logger.setLevel(logging.INFO)
    calls = []

    class Probe:
        def __str__(self):
            calls.append(1)
            return "probe"

    log_json(logger, "x", level=logging.DEBUG, value=Probe())
    assert calls == []
    log_json(logger, "x", value=Probe())
    assert calls == [1]


def test_get_logger_rejects_unknown_level(monkeypatch):
    monkeypatch.setenv("NANOSERVE_LOG_LEVEL", "LOUD")
    with pytest.raises(ValueError, match="NANOSERVE_LOG_LEVEL"):
        get_logger("nanoserve.test.badlevel")


def test_env_stamp_without_cuda_is_quiet(monkeypatch, capfd):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    stamp = env_stamp()
    assert tuple(stamp) == ENV_STAMP_KEYS
    assert stamp["cuda_available"] is False
    assert stamp["gpu_name"] is None and stamp["nvidia_driver"] is None
    assert capfd.readouterr().err == ""  # the reference's os.popen printed "not found" here


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple chip name comes from sysctl")
def test_env_stamp_names_the_chip():
    assert env_stamp()["chip"].startswith("Apple")


def test_request_timing_metrics():
    t = RequestTiming(arrival=0.5)
    for x in (1.0, 1.5, 2.25):
        t.record_token(x)
    t.record_finish(3.0)
    assert (t.ttft, t.itls, t.num_output_tokens, t.latency) == (0.5, [0.5, 0.75], 3, 2.5)


def test_request_timing_before_first_token():
    t = RequestTiming(arrival=0.0)
    assert (t.ttft, t.itls, t.latency) == (None, [], None)


def test_step_timer_records_elapsed_even_when_body_raises(monkeypatch):
    ticks = iter([10.0, 10.25])
    monkeypatch.setattr(timing, "now", lambda: next(ticks))
    timer = StepTimer()
    with pytest.raises(RuntimeError), timer:
        raise RuntimeError("step failed")
    assert timer.elapsed == 0.25
```

`StepTimer` must call `now` through the module global, so the monkeypatch applies. `nanoserve.utils` must expose the `timing` submodule, which happens automatically once `nanoserve/utils/__init__.py` imports from it.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_utils.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'nanoserve.utils'`.

- [ ] **Step 3: Implement `nanoserve/utils/logging.py`, `nanoserve/utils/timing.py`, `nanoserve/utils/__init__.py`**

Follow the Interfaces block. Rewrite the docstrings in the `STYLE.md` voice; the env-stamp docstring cites `FACTS.md` §6 ("A result without its environment stamp is not reported").

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_utils.py tests/test_imports.py -v`
Expected: all pass. `test_env_stamp_names_the_chip` passes on the Mac and is skipped on Linux CI.

- [ ] **Step 5: Commit**

```bash
git add nanoserve/utils tests/test_utils.py
git commit -m "feat: add logging (debug-level step log, env stamp) and timing utils" -m "Co-Authored-By: Claude <noreply@anthropic.com>"
```

### Task 4: `scripts/env_report.py`

**Files:**
- Create: `scripts/env_report.py`
- Test: `tests/test_env_report.py`

**Interfaces:**
- Consumes: `env_stamp() -> dict[str, Any]` (Task 3).
- Produces:
  - `PINNED_BANDWIDTH_GBPS: dict[str, int] = {"A100-SXM4-40GB": 1555, "H100 80GB HBM3": 3350, "RTX 4090": 1008}`. These are the `FACTS.md` §3 rows only, keyed by the whole device name that `torch.cuda.get_device_name()` reports, minus its `NVIDIA ` and `GeForce ` prefix. S11 confirms the A100 string on Modal.
  - `match_bandwidth(gpu_name: str | None) -> int | None`: case-insensitive match of the whole pinned device name (minus the `NVIDIA ` and `GeForce ` prefix); MIG slices, laptop parts, `RTX 4090 D` and other sibling SKUs return None, and so does anything else.
  - `roofline(weight_gb: float, bandwidth_gbps: float, bandwidth_source: str) -> dict[str, float | str]` returns the keys `weight_gb`, `bandwidth_gbps`, `bandwidth_source` (the argument, copied through), `per_token_floor_ms` (rounded to 4 places), `single_stream_ceiling_tok_s` (rounded to 1 place), and `note = "arithmetic from the bandwidth named in bandwidth_source, not a measurement"`. Either input that is not finite or is `<= 0` raises `ValueError`.
  - `CREDENTIAL_VARS: tuple[str, ...] = ("HF_TOKEN", "KAGGLE_API_TOKEN")`.
  - `credential_status(names: Iterable[str] = CREDENTIAL_VARS) -> dict[str, str]` maps each name to `"set"` or `"not set"` and never includes a value or length.
  - `main(argv: list[str] | None = None) -> int` takes `--weight-gb` and `--bandwidth-gbps`. It prints `# Environment stamp (attach this to every measured number)` and the JSON, then `# Credentials (presence only; values are never printed)` and the JSON, then either `# Single-stream decode roofline` with the JSON, or a line starting `Roofline skipped.`. It returns 0. The script ends with `if __name__ == "__main__": raise SystemExit(main())`.

- [ ] **Step 1: Write the failing tests in `tests/test_env_report.py`**

```python
import pathlib
import shutil
import subprocess
import sys

import pytest
import torch

from scripts import env_report

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("NVIDIA A100-SXM4-40GB", 1555),
        ("NVIDIA A100-SXM4-80GB", None),  # not pinned in FACTS.md §3
        ("NVIDIA H100 80GB HBM3", 3350),
        ("NVIDIA H100 PCIe", None),
        ("NVIDIA GeForce RTX 4090", 1008),
        ("Tesla T4", None),
        (None, None),
    ],
)
def test_bandwidth_only_for_facts_pinned_gpus(name, expected):
    assert env_report.match_bandwidth(name) == expected


def test_roofline_matches_facts_arithmetic():
    r = env_report.roofline(1.2, 1555)  # FACTS.md §4: Qwen3-0.6B BF16 on A100
    assert (r["per_token_floor_ms"], r["single_stream_ceiling_tok_s"]) == (0.7717, 1295.8)
    assert r["note"] == "arithmetic from pinned specs, not a measurement"


@pytest.mark.parametrize(("weight", "bandwidth"), [(0, 1555), (1.2, 0), (-1.0, 1555)])
def test_roofline_rejects_non_positive_inputs(weight, bandwidth):
    with pytest.raises(ValueError):
        env_report.roofline(weight, bandwidth)


def test_env_report_never_prints_secret_values(monkeypatch, capfd):
    fake = "hf" + "_" + "Q9zX3LmP7vB2nR8tYc4WdK6hJ1sF5g"  # built at runtime, never a real token
    monkeypatch.setenv("HF_TOKEN", fake)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    assert env_report.main([]) == 0
    out, err = capfd.readouterr()
    assert fake not in out + err
    assert '"HF_TOKEN": "set"' in out
    assert '"KAGGLE_API_TOKEN": "not set"' in out


def test_env_report_runs_without_cuda(monkeypatch, capfd):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert env_report.main([]) == 0
    out, err = capfd.readouterr()
    assert "Roofline skipped." in out
    assert err == ""


def test_env_report_runs_as_a_script():
    proc = subprocess.run(
        [sys.executable, "scripts/env_report.py", "--weight-gb", "1.2", "--bandwidth-gbps", "1555"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"per_token_floor_ms": 0.7717' in proc.stdout
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_env_report.py -v`
Expected: collection error `ImportError: cannot import name 'env_report' from 'scripts'`.

- [ ] **Step 3: Implement `scripts/env_report.py`**

Follow the Interfaces block. The module docstring keeps the reference's two jobs and the usage lines, and it states that GPUs not pinned in `FACTS.md` §3 (including the Kaggle T4) need `--bandwidth-gbps` from their datasheet.

- [ ] **Step 4: Run the tests and the script on the Mac**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_env_report.py -v`
Expected: all pass.
Run: `uv run python scripts/env_report.py`
Expected: exit 0; `"cuda_available": false`, `"mps_available": true`, and `"chip": "Apple …"`; the line `Roofline skipped.`; nothing on stderr; no secret value anywhere in the output.

- [ ] **Step 5: Commit**

```bash
git add scripts/env_report.py tests/test_env_report.py
git commit -m "feat: add env_report with FACTS-pinned roofline and credential presence check" -m "Co-Authored-By: Claude <noreply@anthropic.com>"
```

### Task 5: PR for issue #2

- [ ] Run Per-PR gates G1 to G5 with `<N>` = 2 and branch `feat/2-config-utils`. Title: `feat: config, utils, and env report (S02, #2)`. In G3, set S02 to `status: in_progress` and `prs: [<P>]`.

---

## Part B: issue #3, branch `feat/3-tokenizer-streaming`

Start after the Part A PR merges: `git switch main && git pull --ff-only && git switch -c feat/3-tokenizer-streaming`.

### Task 6: Tiny offline tokenizer and the `Tokenizer` wrapper

**Files:**
- Create: `tests/tiny_tokenizer.py`, `nanoserve/tokenizer.py` (`Tokenizer` only; the detokenizer comes in Task 7)
- Modify: `pyproject.toml` (add `"tokenizers>=0.22"` to the `dev` extra), `uv.lock` (`uv lock`; only the `dev` extra's metadata changes, with no version bumps: check `git diff uv.lock`)
- Test: `tests/test_tokenizer.py`

**Interfaces:**
- Consumes: nothing from Part A (reference: `nanoserve/tokenizer.py` `Tokenizer`).
- Produces:
  - `tests/tiny_tokenizer.py` (S07 and S08 may reuse it for CPU tests in CI):
    - `CHAT_TEMPLATE = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"`.
    - `build_tiny_tokenizer(path: pathlib.Path) -> pathlib.Path` writes a byte-level BPE tokenizer with `PreTrainedTokenizerFast(tokenizer_object=..., eos_token="<|eos|>", pad_token="<|pad|>", clean_up_tokenization_spaces=False)`, sets `chat_template = CHAT_TEMPLATE`, calls `.save_pretrained(path)`, and returns `path`. The vocab is `<|pad|>` 0, `<|eos|>` 1, the 256 sorted `tokenizers.pre_tokenizers.ByteLevel.alphabet()` symbols at 2 to 257, then `ca` 258, `caf` 259, and `cafÃ` 260. The merges are `("c", "a")`, `("ca", "f")`, and `("caf", "Ã")`. It uses the `ByteLevel(add_prefix_space=False)` pre-tokenizer and the `ByteLevel` decoder. With this vocab, `"café"` encodes to `[260, 104]`: token 260 is the bytes `caf\xc3`, which ends in the middle of `é`, and 104 is `\xa9`. These ids were verified during planning.
    - `build_metaspace_tokenizer() -> PreTrainedTokenizerBase` builds an in-memory `PreTrainedTokenizerFast` over a `WordLevel` vocab `{"<pad>": 0, "<eos>": 1, "▁hello": 2, "▁world": 3}` (unk `<pad>`), with the `Metaspace(replacement="▁", prepend_scheme="always")` pre-tokenizer and decoder. Its decoder drops the first token's leading space: `decode([3]) == "world"` and `decode([2, 3]) == "hello world"` (verified during planning).
  - `nanoserve.tokenizer.Tokenizer`:
    - `__init__(self, model_id_or_path: str, trust_remote_code: bool = False) -> None` uses `AutoTokenizer.from_pretrained`. In transformers 5 it returns `TokenizersBackend`, so the code types it as `PreTrainedTokenizerBase`.
    - Attributes: `hf: PreTrainedTokenizerBase`, `eos_token_id: int | None`, and `pad_token_id: int | None` (the tokenizer's pad id, falling back to the EOS id only when the pad id `is None`; the reference's `or` turned pad id 0 into EOS).
    - `encode(self, text: str, add_special_tokens: bool = True) -> list[int]`.
    - `apply_chat_template(self, messages: list[dict[str, str]], add_generation_prompt: bool = True) -> list[int]` passes `tokenize=True, return_dict=False`. Without `return_dict=False`, transformers 5.22 returns a `BatchEncoding`, which breaks the reference's `list[int]` contract.
    - `decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str` passes `clean_up_tokenization_spaces=False`.
    - S07 still uses `ModelConfig.eos_token_ids` (S04) for stopping. `Tokenizer.eos_token_id` stays a single id.

- [ ] **Step 1: Write `tests/tiny_tokenizer.py`, then the failing tests in `tests/test_tokenizer.py`**

```python
import pytest

from nanoserve.tokenizer import Tokenizer
from tests.tiny_tokenizer import build_tiny_tokenizer


@pytest.fixture
def tok(tmp_path) -> Tokenizer:
    return Tokenizer(str(build_tiny_tokenizer(tmp_path)))


def test_special_token_ids(tok):
    assert tok.eos_token_id == 1
    assert tok.pad_token_id == 0  # the reference's `pad or eos` returned 1 here


def test_encode_decode_roundtrip(tok):
    text = "A€B café, naïve"
    assert tok.decode(tok.encode(text, add_special_tokens=False)) == text
    assert tok.encode("café", add_special_tokens=False) == [260, 104]


def test_decode_skips_special_tokens(tok):
    assert tok.decode([*tok.encode("hi", add_special_tokens=False), tok.eos_token_id]) == "hi"


def test_apply_chat_template_returns_token_ids(tok):
    ids = tok.apply_chat_template([{"role": "user", "content": "hi"}])
    assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
    assert ids == tok.encode("<|user|>hi\n<|assistant|>", add_special_tokens=False)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_tokenizer.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'nanoserve.tokenizer'`.

- [ ] **Step 3: Implement `Tokenizer` in `nanoserve/tokenizer.py`; add `tokenizers` to the `dev` extra and run `uv lock`**

The module docstring explains why streaming needs an incremental detokenizer: a BPE token boundary is not a character boundary. The module imports `transformers` only, with no torch device work.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_tokenizer.py tests/test_imports.py -v`
Expected: all pass (`test_import_without_triton` now also imports `nanoserve.tokenizer`).
Run: `uv sync --locked --extra dev`
Expected: exit 0 (the lock is consistent, as CI requires).

- [ ] **Step 5: Commit**

```bash
git add tests/tiny_tokenizer.py tests/test_tokenizer.py nanoserve/tokenizer.py pyproject.toml uv.lock
git commit -m "feat: add Tokenizer wrapper and an offline tiny test tokenizer" -m "Co-Authored-By: Claude <noreply@anthropic.com>"
```

### Task 7: `IncrementalDetokenizer` with flush on finish

**Files:**
- Modify: `nanoserve/tokenizer.py`
- Test: `tests/test_streaming.py`

**Interfaces:**
- Consumes: `Tokenizer` (Task 6); `build_tiny_tokenizer` and `build_metaspace_tokenizer` (Task 6).
- Produces (S07's `OutputProcessor` relies on this):
  - `PROMPT_CONTEXT_TOKENS: int = 5`.
  - `IncrementalDetokenizer(hf_tokenizer: PreTrainedTokenizerBase, prompt_token_ids: list[int])`.
    - `add_token(self, token_id: int, finished: bool = False) -> str` returns the newly stable text. When `finished=True`, it also returns everything still held back, so the call is the flush.
    - `flush(self) -> str` returns the held-back text. That text can end in U+FFFD when a glyph never completed. The call marks the detokenizer finished; a second call returns `""`.
    - `finished: bool` (property). `add_token` after finishing raises `RuntimeError("detokenizer already finished")`.
  - `Tokenizer.new_detokenizer(self, prompt_token_ids: list[int]) -> IncrementalDetokenizer`.
  - The contract for S07: the token that ends a sequence by EOS, a stop token id, or `max_tokens` is passed with `finished=True`. S07 decides this from token ids before detokenizing. Any other finish path calls `flush()`. S07's stop-string holdback wraps these deltas, consumes the validated `SamplingParams.stop`, and must release its own holdback on finish too. S02 adds no stop-string code.

Algorithm (the reference's two-offset scheme, plus the prompt-context seed and the finish flag):

```text
init:      ids = prompt_token_ids[-PROMPT_CONTEXT_TOKENS:]; prefix = 0; read = len(ids)
add_token: ids.append(t)
           prefix_text = decode(ids[prefix:read]); new_text = decode(ids[prefix:])
           if len(new_text) > len(prefix_text) and not new_text.endswith("�"):
               delta = new_text[len(prefix_text):]; prefix, read = read, len(ids)
           else: delta = ""                        # partial glyph: hold back
           return delta + (flush() if finished else "")
flush:     same two decodes; held = new_text[len(prefix_text):] if longer else ""
           read = len(ids); mark finished; return held   (a second call returns "")
decode(x) = hf.decode(x, skip_special_tokens=True, clean_up_tokenization_spaces=False)
```

- [ ] **Step 1: Write the failing tests in `tests/test_streaming.py`**

Port the reference's three tests (`test_ascii_stream_equals_full_decode`, `test_multibyte_glyph_is_held_until_complete`, `test_long_output_beyond_any_window`) with its `_FakeByteTokenizer`, changing `decode(self, ids, **kwargs)` so it accepts the new keyword. Drop the reference's `pytest.importorskip("transformers")`: transformers is a core dependency, and a skip would hide a failure. Then add:

```python
import pytest

from nanoserve.tokenizer import IncrementalDetokenizer, Tokenizer
from tests.tiny_tokenizer import build_metaspace_tokenizer, build_tiny_tokenizer


def _fake(byte_seq: list[int]) -> "_FakeByteTokenizer":  # token id i -> byte_seq[i]
    return _FakeByteTokenizer(dict(enumerate(byte_seq)))


def _stream(detok: IncrementalDetokenizer, ids: list[int]) -> str:
    """Feed ids in order; the last one finishes the stream."""
    return "".join(detok.add_token(t, finished=(n == len(ids) - 1)) for n, t in enumerate(ids))


@pytest.fixture
def tiny(tmp_path) -> Tokenizer:
    return Tokenizer(str(build_tiny_tokenizer(tmp_path)))


def test_multibyte_deltas_hold_then_release():
    detok = IncrementalDetokenizer(_fake([0x41, 0xE2, 0x82, 0xAC, 0x42]), prompt_token_ids=[])
    assert [detok.add_token(i) for i in range(5)] == ["A", "", "", "€", "B"]


def test_flush_on_finish_returns_held_back_text():
    # 'A', then two of the three bytes of '€': the stream ends mid-glyph (a max_tokens cut).
    detok = IncrementalDetokenizer(_fake([0x41, 0xE2, 0x82]), prompt_token_ids=[])
    assert [detok.add_token(i) for i in range(3)] == ["A", "", ""]
    assert detok.flush() == "�"
    assert detok.flush() == ""
    assert detok.finished is True


def test_finished_flag_flushes_in_the_same_call(tiny):
    caf_partial, _ = tiny.encode("café", add_special_tokens=False)  # 'caf' + half of 'é'
    assert tiny.new_detokenizer([]).add_token(caf_partial) == ""
    done = tiny.new_detokenizer([])
    assert done.add_token(caf_partial, finished=True) == "caf�" == tiny.decode([caf_partial])


def test_add_token_after_finish_raises():
    detok = IncrementalDetokenizer(_fake([0x41, 0x42]), prompt_token_ids=[])
    detok.add_token(0, finished=True)
    with pytest.raises(RuntimeError, match="already finished"):
        detok.add_token(1)


def test_hf_stream_equals_one_shot_decode(tiny):
    prompt = tiny.apply_chat_template([{"role": "user", "content": "hi"}])
    out = tiny.encode("A€B café, naïve", add_special_tokens=False) + [tiny.eos_token_id]
    assert _stream(tiny.new_detokenizer(prompt), out) == tiny.decode(out) == "A€B café, naïve"


def test_first_output_token_keeps_its_leading_space():
    hf = build_metaspace_tokenizer()
    detok = IncrementalDetokenizer(hf, prompt_token_ids=[2])  # prompt "hello"
    assert _stream(detok, [3]) == " world"  # the reference emitted "world"
    assert hf.decode([2, 3])[len(hf.decode([2])) :] == " world"
```

Change the ported `_roundtrip` helper so it finishes the stream on its last token: `streamed = _stream(detok, list(range(len(byte_seq))))`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_streaming.py -v`
Expected: collection error `ImportError: cannot import name 'IncrementalDetokenizer'`.

- [ ] **Step 3: Implement `PROMPT_CONTEXT_TOKENS`, `IncrementalDetokenizer`, and `Tokenizer.new_detokenizer` in `nanoserve/tokenizer.py`**

Follow the algorithm above. The class docstring explains the two offsets, the U+FFFD holdback, why the prompt tail seeds the window, and that the finishing call (or `flush()`) is the only way held text reaches the client.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest -m "not mps and not cuda and not parity" tests/test_streaming.py tests/test_tokenizer.py -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add nanoserve/tokenizer.py tests/test_streaming.py
git commit -m "feat: add incremental detokenizer that flushes held-back text on finish" -m "Co-Authored-By: Claude <noreply@anthropic.com>"
```

### Task 8: PR for issue #3

- [ ] Run Per-PR gates G1 to G5 with `<N>` = 3 and branch `feat/3-tokenizer-streaming`. Title: `feat: tokenizer and incremental detokenizer (S02, #3)`. In G3, keep S02 `status: in_progress` and set `prs: [<Part A PR>, <P>]`.

---

### Task 9: S02 close-out (run by the controller, not by an implementer subagent)

- [ ] After both PRs merge, run `git switch main && git pull --ff-only && git switch -c docs/3-s02-handoff`.
- [ ] Rewrite `docs/HANDOFF.md`. Cover what merged (PR numbers and squash commits), the issues closed (#2, #3), rulings R1 to R10, and the interfaces now frozen for S03 to S09 (this plan's Interfaces blocks). Carry over the known risks and to-dos, plus these new ones: S10 passes `dtype=torch.float16` explicitly on T4; S11 confirms the A100 device-name string used by `match_bandwidth`; S07 must call `log_step` and must pass `finished=True` or call `flush()` on every finish path. Next session: S03 (issues #4 and #5).
- [ ] Set S02 to `status: done` with `prs: [<A>, <B>, <this PR>]` in `docs/progress.yml`, run `uv run python scripts/readme_sync.py`, run `make check`, then commit `docs: close out S02` with the trailer.
- [ ] Run G2 (body `Refs #2, #3`, not `Closes`), G4, and G5 for this PR.
- [ ] Save these non-obvious facts as a memory note and add them to the `MEMORY.md` index: torch 2.15 `is_bf16_supported()` counts emulation (use `including_emulation=False`); transformers 5 `apply_chat_template(tokenize=True)` returns a `BatchEncoding` unless `return_dict=False`; `tests/conftest.py` is replayed by `pytester`, so it must stay self-contained.
