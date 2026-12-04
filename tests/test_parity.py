"""First-token and greedy-decode logit parity against Hugging Face on the real Qwen3-0.6B.

These tests need the real weights (1.5 GB), so they carry the ``parity`` marker and the default
runs deselect them (they are neither run nor skipped): ``make test-parity`` runs them. A missing
checkpoint is a setup ERROR with a non-zero exit (R9), reporting the path looked at and the
command that downloads it. HF runs in float32 with eager attention on the SAME
device as our model (R14): the gate is "first-token logits match HF in FP32 on MPS and on CPU".
Our model is freed before HF loads, so only one 2.4 GB float32 copy lives on the device at a time.

Every tolerance was measured (R11): the observed maximum absolute difference is in the comment
next to it, and the tolerance is the smallest round number (one significant digit) at least ten
times larger. For scale, the logits over the full vocabulary on CPU have a standard deviation
of 3.0 and a range of 31.5 ("The capital of France is"), 2.0 and 18.5 ("Hello"), and 3.0 and
34.0 (the paragraph).
"""

import gc
import math
import os
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoserve.model import build_model
from tests.model_helpers import PagedRunner, hf_last_logits

pytestmark = pytest.mark.parity

MODEL = "Qwen/Qwen3-0.6B"
BLOCK = 16
TOP_K = 5
REPO_ROOT = Path(__file__).resolve().parent.parent

PROMPTS = {
    "france": "The capital of France is",
    "single-token": "Hello",
    "paragraph": (
        "The history of computing stretches back long before the electronic computer. "
        "Early devices such as the abacus and the astrolabe helped people count and navigate, "
        "and in the nineteenth century Charles Babbage designed a mechanical engine that could "
        "be programmed with punched cards. Over the following century engineers replaced gears "
        "with relays, then vacuum tubes, then transistors, and each change made machines"
    ),
}


@pytest.fixture(params=["cpu", pytest.param("mps", marks=pytest.mark.mps)])
def device(request):
    return request.param


@pytest.fixture(scope="module")
def model_path() -> str:
    """The checkpoint directory (R13): ``$MODEL_DIR`` when set and non-empty, else ``<repo>/models``."""
    model_dir = os.environ.get("MODEL_DIR") or str(REPO_ROOT / "models")
    path = os.path.join(model_dir, MODEL.replace("/", "__"))
    if not os.path.isfile(os.path.join(path, "model.safetensors")):
        pytest.fail(
            f"the real {MODEL} weights are missing: expected {path}/model.safetensors. "
            f"Download them with: uv run python scripts/download_model.py --model {MODEL}"
            f" --model-dir {model_dir}",
            pytrace=False,
        )
    return path


@pytest.fixture(scope="module")
def tokenizer(model_path):
    return AutoTokenizer.from_pretrained(model_path)


def prompt_ids(tokenizer, name: str) -> list[int]:
    return tokenizer(PROMPTS[name], add_special_tokens=False)["input_ids"]


def free(device: str) -> None:
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


def load_hf(path: str, device: str):
    hf = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager"
    )
    return hf.eval().to(device)


def blocks_for(total: int) -> int:
    return math.ceil(total / BLOCK) + 4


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
    # Guards the case where the tolerance is later loosened: a loose allclose alone would let the ranking drift.
    # Every one of our top-5 ids is in HF's top-5, or within tol of HF's fifth-highest logit
    # (a rank-5/6 near-tie inside float32 noise must not flip the test).
    hf_top = expected.topk(TOP_K)
    fifth = hf_top.values[-1].item()
    for token in actual.topk(TOP_K).indices.tolist():
        assert token in hf_top.indices.tolist() or expected[token].item() >= fifth - tol, (
            f"{what}: token {token} is in our top {TOP_K} but not in HF's "
            f"(HF logit {expected[token].item()}, HF fifth {fifth})"
        )


# Measured maximum absolute difference of the full-vocabulary logits against HF (float32, eager,
# same device), on the prompts "The capital of France is" (5 tokens), "Hello" (1 token) and the
# 75-token paragraph: CPU 2.8e-5 / 0 / 2.4e-5; MPS 1.2e-5 / 0 / 3.3e-5. The one-token prompt is
# bit-identical on both devices (a one-token softmax is exact), so it is asserted with
# ``torch.equal``.
FIRST_TOKEN_TOL = {
    ("cpu", "france"): 3e-4,
    ("cpu", "single-token"): 0,
    ("cpu", "paragraph"): 3e-4,
    ("mps", "france"): 2e-4,
    ("mps", "single-token"): 0,
    ("mps", "paragraph"): 4e-4,
}


@pytest.mark.parametrize("name", PROMPTS)
def test_first_token_logits_match_hf(name, device, model_path, tokenizer):
    ids = prompt_ids(tokenizer, name)
    if name == "paragraph":
        assert len(ids) >= 40
    if name == "single-token":
        assert len(ids) == 1
    model, _, _ = build_model(model_path, device=device, dtype=torch.float32)
    runner = PagedRunner(model, num_blocks=blocks_for(len(ids)), block_size=BLOCK, seed=1)
    ours = runner.step({0: ids})[0]
    del runner, model
    free(device)
    hf = load_hf(model_path, device)
    expected = hf_last_logits(hf, ids)
    del hf  # before the asserts: a failing test must not keep a second 2.4 GB copy alive
    free(device)
    assert_logits_match(ours, expected, FIRST_TOKEN_TOL[device, name], f"{device}/{name}")


# Measured maximum absolute difference against HF over the prefill and the five decode steps of
# "The capital of France is" (sequences of 5 to 10 tokens): CPU 4.7e-5 (at step 4; the six steps
# range 2.8e-5 to 4.7e-5); MPS 4.8e-5 (at step 5; the six steps range 8.5e-6 to 4.8e-5).
DECODE_TOL = {"cpu": 5e-4, "mps": 5e-4}


def test_greedy_decode_steps_match_hf(device, model_path, tokenizer):
    """Prefill, then 5 single-token decode steps that feed our own argmax; HF sees the whole sequence."""
    ids = prompt_ids(tokenizer, "france")
    steps = 5
    model, _, _ = build_model(model_path, device=device, dtype=torch.float32)
    runner = PagedRunner(model, num_blocks=blocks_for(len(ids) + steps), block_size=BLOCK, seed=2)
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
    del hf  # before the asserts: a failing test must not keep a second 2.4 GB copy alive
    free(device)
    for step, (logits, want) in enumerate(zip(ours, expected)):
        assert_logits_match(logits, want, DECODE_TOL[device], f"{device}/step {step}")
