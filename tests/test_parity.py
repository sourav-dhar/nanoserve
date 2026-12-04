"""First-token and greedy-decode logit parity against Hugging Face on the real Qwen3-0.6B and
Gemma 3 1B (``google/gemma-3-1b-it``), plus the Gemma sliding-window boundary at real size.

These tests need the real weights (1.5 GB and 2.0 GB), so they carry the ``parity`` marker and the
default runs deselect them (they are neither run nor skipped): ``make test-parity`` runs them. A
missing checkpoint is a setup ERROR with a non-zero exit (R9), reporting the path looked at and
the command that downloads it. HF runs in float32 with eager attention on the SAME device as our
model (R14, R12): the gate is "first-token logits match HF in FP32 on MPS and on CPU". Our model is
freed before HF loads, so only one float32 copy (2.4 GB Qwen3, 4 GB Gemma) lives on the device at
a time.

One ``MODELS`` table drives both models (R13). Gemma prompts carry its BOS
(``add_special_tokens=True``), because BOS is the attention sink; so "Hello" is 2 tokens there and
Gemma's exact one-token case is the ``[BOS]`` prompt alone. The window tests are Gemma-only.

Every tolerance was measured (R11): the observed maximum absolute difference is in the comment
next to it, and the tolerance is the smallest round number (one significant digit) at least ten
times larger. For scale, the Qwen3 logits over the full vocabulary on CPU have a standard
deviation of 3.0 and a range of 31.5 ("The capital of France is"), 2.0 and 18.5 ("Hello"), and
3.0 and 34.0 (the paragraph).
"""

import functools
import gc
import os
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoserve.model import build_model
from tests.model_helpers import PagedRunner, blocks_for, hf_last_logits

pytestmark = pytest.mark.parity

BLOCK = 16
TOP_K = 5
REPO_ROOT = Path(__file__).resolve().parent.parent

PARAGRAPH = (
    "The history of computing stretches back long before the electronic computer. "
    "Early devices such as the abacus and the astrolabe helped people count and navigate, "
    "and in the nineteenth century Charles Babbage designed a mechanical engine that could "
    "be programmed with punched cards. Over the following century engineers replaced gears "
    "with relays, then vacuum tubes, then transistors, and each change made machines"
)

# Measured maximum absolute difference of the full-vocabulary logits against HF (float32, eager,
# same device) over the three prompts of each model, with ``hf_last_logits`` asking HF for the
# last position only (``logits_to_keep=1``), as "france / single-token / paragraph":
#   Qwen3 ("The capital of France is" 5 tokens, "Hello" 1 token, the 75-token paragraph):
#     CPU 0 / 0 / 0; MPS 1.1e-5 / 0 / 3.1e-5.
#   Gemma 3 1B (BOS first: 6 tokens, the ``[BOS]`` prompt alone 1 token, the paragraph 76
#     tokens): CPU 0 / 0 / 0; MPS 9.5e-6 / 0 / 2.9e-5.
# Qwen3's CPU numbers were 2.8e-5 / 0 / 2.4e-5 in S04, when HF computed the logits of every
# position; with ``logits_to_keep=1`` HF's head is the same one-row matmul as ours and the CPU
# result is bit-identical (the same on 1, 2 and 8 threads), so those are asserted with
# ``torch.equal`` now. The one-token prompt is bit-identical on both devices (a one-token softmax
# is exact).
# The CPU numbers, including every exact 0, were measured on this Mac (Apple M6; torch 2.15.0,
# transformers 5.22.2) with OMP_NUM_THREADS 1, 2 and 8 for the six first-token cases and the
# per-step maxima of both greedy-decode runs: the same on all three. On another machine or
# torch/transformers version a nonzero difference means re-measure and record it per R11; do not
# loosen a tolerance by guess.
MODELS = {
    "qwen3": {
        "id": "Qwen/Qwen3-0.6B",
        "add_special_tokens": False,
        "prompts": {
            "france": "The capital of France is",
            "single-token": "Hello",
            "paragraph": PARAGRAPH,
        },
        "lengths": {"france": 5, "single-token": 1},
        "first_token_tol": {
            ("cpu", "france"): 0,
            ("cpu", "single-token"): 0,
            ("cpu", "paragraph"): 0,
            ("mps", "france"): 2e-4,
            ("mps", "single-token"): 0,
            ("mps", "paragraph"): 4e-4,
        },
        # Measured over the prefill and the five decode steps of "The capital of France is"
        # (sequences of 5 to 10 tokens): CPU 4.5e-5 (at step 4; the six steps range 0, the
        # prefill, to 4.5e-5); MPS 4.6e-5 (at step 5; the six steps range 7.6e-6 to 4.6e-5).
        "decode_tol": {"cpu": 5e-4, "mps": 5e-4},
    },
    "gemma3": {
        "id": "google/gemma-3-1b-it",
        "add_special_tokens": True,
        "prompts": {
            "france": "The capital of France is",
            "single-token": "",  # BOS alone
            "paragraph": PARAGRAPH,
        },
        "lengths": {"france": 6, "single-token": 1},
        "first_token_tol": {
            ("cpu", "france"): 0,
            ("cpu", "single-token"): 0,
            ("cpu", "paragraph"): 0,
            ("mps", "france"): 1e-4,
            ("mps", "single-token"): 0,
            ("mps", "paragraph"): 3e-4,
        },
        # Measured over the prefill and the five decode steps of "The capital of France is"
        # (BOS first, sequences of 6 to 11 tokens): CPU 7.4e-5 (at step 3; the six steps range 0,
        # the prefill, to 7.4e-5); MPS 4.4e-5 (at step 4; the six steps range 9.5e-6 to 4.4e-5).
        "decode_tol": {"cpu": 8e-4, "mps": 5e-4},
    },
}
GATED_HINTS = {
    "gemma3": (
        " Gemma is gated: accept the license on https://huggingface.co/google/gemma-3-1b-it "
        "and put HF_TOKEN in .env first."
    ),
}

GEMMA_WINDOW = 512


@pytest.fixture(params=["cpu", pytest.param("mps", marks=pytest.mark.mps)])
def device(request):
    return request.param


@pytest.fixture(params=list(MODELS))
def model_name(request) -> str:
    return request.param


def checkpoint(name: str) -> str:
    """The checkpoint directory (R13): under ``$MODEL_DIR`` when set and non-empty, else
    ``<repo>/models``. A missing checkpoint fails the test as a setup error."""
    model_id = MODELS[name]["id"]
    model_dir = os.environ.get("MODEL_DIR") or str(REPO_ROOT / "models")
    path = os.path.join(model_dir, model_id.replace("/", "__"))
    if not os.path.isfile(os.path.join(path, "model.safetensors")):
        gated = name in GATED_HINTS
        command = "uv run --env-file .env python" if gated else "uv run python"
        pytest.fail(
            f"the real {model_id} weights are missing: expected {path}/model.safetensors. "
            f"Download them with: {command} scripts/download_model.py --model {model_id} "
            f"--model-dir {model_dir}." + GATED_HINTS.get(name, ""),
            pytrace=False,
        )
    return path


@pytest.fixture
def model_path(model_name) -> str:
    return checkpoint(model_name)


@pytest.fixture
def gemma_path() -> str:
    """Gemma's checkpoint for the Gemma-only window tests; a missing one is a setup ERROR."""
    return checkpoint("gemma3")


@functools.cache
def load_tokenizer(path: str):
    return AutoTokenizer.from_pretrained(path)


def prompt_ids(name: str, tokenizer, prompt: str) -> list[int]:
    return tokenizer(prompt, add_special_tokens=MODELS[name]["add_special_tokens"])["input_ids"]


def free(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


def load_hf(path: str, device: str):
    hf = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager"
    )
    return hf.eval().to(device)


def max_abs_diff(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (actual - expected).abs().max().item()


def assert_logits_match(
    actual: torch.Tensor, expected: torch.Tensor, tol: float, what: str
) -> None:
    """``torch.equal`` when the measured difference is 0, else a bound on the max abs difference."""
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.float32
    if tol == 0:
        assert torch.equal(actual, expected), (
            f"{what}: max abs diff {max_abs_diff(actual, expected)}"
        )
    else:
        diff = max_abs_diff(actual, expected)
        assert diff <= tol, f"{what}: max abs diff {diff} exceeds tolerance {tol}"
        assert torch.allclose(actual, expected, rtol=0, atol=tol), what
    assert actual.argmax() == expected.argmax(), f"{what}: argmax differs"
    # Guards the case where the tolerance is later loosened: a loose allclose alone would let
    # the ranking drift.
    # Every one of our top-5 ids is in HF's top-5, or within tol of HF's fifth-highest logit
    # (a rank-5/6 near-tie inside float32 noise must not flip the test).
    hf_top = expected.topk(TOP_K)
    fifth = hf_top.values[-1].item()
    for token in actual.topk(TOP_K).indices.tolist():
        assert token in hf_top.indices.tolist() or expected[token].item() >= fifth - tol, (
            f"{what}: token {token} is in our top {TOP_K} but not in HF's "
            f"(HF logit {expected[token].item()}, HF fifth {fifth})"
        )


@pytest.mark.parametrize("prompt", ["france", "single-token", "paragraph"])
def test_first_token_logits_match_hf(prompt, model_name, device, model_path):
    spec = MODELS[model_name]
    ids = prompt_ids(model_name, load_tokenizer(model_path), spec["prompts"][prompt])
    if prompt == "paragraph":
        assert len(ids) >= 40
    if model_name == "gemma3":
        assert ids[0] == load_tokenizer(model_path).bos_token_id
    if prompt in spec["lengths"]:
        assert len(ids) == spec["lengths"][prompt]
    model, _, _ = build_model(model_path, device=device, dtype=torch.float32)
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, len(ids)), block_size=BLOCK, seed=1)
    ours = runner.step({0: ids})[0]
    del runner, model
    free(device)
    hf = load_hf(model_path, device)
    expected = hf_last_logits(hf, ids)
    del hf  # before the asserts: a failing test must not keep a second FP32 copy alive
    free(device)
    assert_logits_match(
        ours, expected, spec["first_token_tol"][device, prompt], f"{model_name}/{device}/{prompt}"
    )


def test_greedy_decode_steps_match_hf(model_name, device, model_path):
    """Prefill, then 5 single-token decode steps that feed our own argmax; HF sees the whole
    sequence."""
    spec = MODELS[model_name]
    ids = prompt_ids(model_name, load_tokenizer(model_path), spec["prompts"]["france"])
    steps = 5
    model, _, _ = build_model(model_path, device=device, dtype=torch.float32)
    runner = PagedRunner(
        model, num_blocks=blocks_for(BLOCK, len(ids) + steps), block_size=BLOCK, seed=2
    )
    sequence = list(ids)
    ours = []
    work = list(ids)
    for _ in range(steps + 1):
        logits = runner.step({0: work})[0]
        ours.append(logits)
        work = [int(logits.argmax())]
        sequence.append(work[0])
    del runner, model
    free(device)
    hf = load_hf(model_path, device)
    expected = [hf_last_logits(hf, sequence[: len(ids) + step]) for step in range(len(ours))]
    del hf  # before the asserts: a failing test must not keep a second FP32 copy alive
    free(device)
    for step, (logits, want) in enumerate(zip(ours, expected)):
        assert_logits_match(
            logits, want, spec["decode_tol"][device], f"{model_name}/{device}/step {step}"
        )


# The Gemma window tests (real model, window 512). The prompt is BOS, then the paragraph's ids
# repeated, cut to the exact length. At 512 tokens the newest query (position 511) attends keys 0
# to 511, so the window drops nothing; at 513 tokens the newest query (position 512) attends keys
# 1 to 512 and drops key 0, BOS, the attention sink, so 513 is the first length where the window
# matters and a window of 511 or 513 gives different logits from there on. 640 is a context well
# past the window.
# Measured maximum absolute difference against HF (float32, eager, same device) at 512 / 513 / 640
# tokens: CPU 0 / 0 / 0 (bit-identical); MPS 1.2e-4 / 4.7e-5 / 3.3e-5.
# The CPU exact 0 of these three prefills was measured on this Mac (Apple M6; torch 2.15.0,
# transformers 5.22.2) with OMP_NUM_THREADS 1, 2 and 8: bit-identical on each. (The decode steps
# below are not exact on CPU; their numbers were the same on the three thread counts too.) On
# another machine or torch/transformers version a nonzero difference means re-measure and record
# it per R11; do not loosen a tolerance by guess.
WINDOW_TOL = {
    ("cpu", 512): 0,
    ("cpu", 513): 0,
    ("cpu", 640): 0,
    ("mps", 512): 2e-3,
    ("mps", 513): 5e-4,
    ("mps", 640): 4e-4,
}
# Measured over the 640-token prefill and the 3 decode steps (contexts 640 to 643), unrounded:
# CPU 5.34e-5 (at step 1; the four steps range 0, the prefill, to 5.34e-5); MPS 1.030e-4 (at
# step 1; the four steps range 3.3e-5 to 1.030e-4; Apple M6, torch 2.15.0, transformers 5.22.2).
# 1.030e-4 is above 1.0e-4, so ten times it is above 1e-3 and the smallest one-digit number at
# least that is 2e-3 (the PR review's "1.0e-4, so 1e-3" used the rounded value).
LONG_DECODE_TOL = {"cpu": 6e-4, "mps": 2e-3}
# The attention scale is not covered by a mutant on the real model: the 1B's
# ``query_pre_attn_scalar`` equals ``head_dim`` (both 256), so ``scalar ** -0.5`` and
# ``head_dim ** -0.5`` are the same number. The tiny checkpoint (tests/test_gemma3.py) uses a
# scalar that differs from ``head_dim`` and owns that case.


def window_prompt(path: str, length: int) -> list[int]:
    tokenizer = load_tokenizer(path)
    body = tokenizer(PARAGRAPH, add_special_tokens=False)["input_ids"]
    ids = [tokenizer.bos_token_id] + (body * (length // len(body) + 1))[: length - 1]
    assert len(ids) == length and ids[0] == tokenizer.bos_token_id
    return ids


@pytest.mark.parametrize("length", [GEMMA_WINDOW, GEMMA_WINDOW + 1, 640])
def test_window_boundary_prefill_matches_hf(length, device, gemma_path):
    ids = window_prompt(gemma_path, length)
    model, _, _ = build_model(gemma_path, device=device, dtype=torch.float32)
    assert model.config.sliding_window == GEMMA_WINDOW
    runner = PagedRunner(model, num_blocks=blocks_for(BLOCK, length), block_size=BLOCK, seed=3)
    ours = runner.step({0: ids})[0]
    del runner, model
    free(device)
    hf = load_hf(gemma_path, device)
    expected = hf_last_logits(hf, ids)
    del hf  # before the asserts: a failing test must not keep a second FP32 copy alive
    free(device)
    assert_logits_match(
        ours, expected, WINDOW_TOL[device, length], f"gemma3/{device}/{length} tokens"
    )


def test_long_prompt_decode_matches_hf(device, gemma_path):
    """A 640-token prefill, then 3 single-token decode steps that feed our own argmax: every
    step's context (640 to 643 tokens) is longer than the window."""
    ids = window_prompt(gemma_path, 640)
    steps = 3
    model, _, _ = build_model(gemma_path, device=device, dtype=torch.float32)
    runner = PagedRunner(
        model, num_blocks=blocks_for(BLOCK, len(ids) + steps), block_size=BLOCK, seed=4
    )
    sequence = list(ids)
    ours = []
    work = list(ids)
    for _ in range(steps + 1):
        logits = runner.step({0: work})[0]
        ours.append(logits)
        work = [int(logits.argmax())]
        sequence.append(work[0])
    del runner, model
    free(device)
    hf = load_hf(gemma_path, device)
    expected = [hf_last_logits(hf, sequence[: len(ids) + step]) for step in range(len(ours))]
    del hf  # before the asserts: a failing test must not keep a second FP32 copy alive
    free(device)
    for step, (logits, want) in enumerate(zip(ours, expected)):
        assert_logits_match(logits, want, LONG_DECODE_TOL[device], f"gemma3/{device}/step {step}")
