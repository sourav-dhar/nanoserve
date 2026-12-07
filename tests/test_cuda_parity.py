"""The real Qwen3-0.6B and Gemma 3 1B on the Kaggle T4, in the dtype of ``T4_DTYPE`` (D13).

Two checks per model, both measured and bounded:

* ``test_first_token_logits_vs_hf_fp16_cuda`` (D13a): our first-token logits against Hugging Face
  transformers in the same dtype with eager attention on the same device. The maximum absolute
  difference is recorded as ``measure_hf_fp16_<model>`` and bounded by ``HF_FP16_TOL``.
* ``test_teacher_forced_triton_vs_reference_fp16`` (D13b): one prompt is prefilled with each
  backend, then the reference's own greedy ids are fed one step at a time to both. Every step's
  logits are compared (``measure_teacher_<model>``, bounded by ``TEACHER_TOL``), the greedy argmax
  must agree at every step where the reference's top-two gap exceeds the bound, and the
  ``_launch`` counter shows the kernel ran on the triton side and not on the reference side.
  Gemma's prompt is longer than its 512-token window, so the real window is crossed.

They need the real weights in ``./models`` and a CUDA device, so they carry ``cuda`` and
``parity``; a missing checkpoint is a setup error with the download command.

The tolerances are in measurement form: ``float("inf")`` bounds nothing, so the CUDA run only
records the measurements. The next commit replaces each value by the smallest one-digit number at
least 10 times the measured maximum (S04 R11), with the measurement and the platform in the
comment.
"""

import pytest
from transformers import AutoModelForCausalLM

from nanoserve.model import build_model
from nanoserve.model.loader import load_config
from nanoserve.tokenizer import Tokenizer
from scripts.record_golden import GEMMA_WINDOW, WINDOW_NOTES, numbered_notes
from tests.golden_helpers import GEMMA, QWEN, T4_DTYPE, checkpoint
from tests.model_helpers import PagedRunner, blocks_for, hf_last_logits
from tests.t4_helpers import (
    all_finite,
    count_launches,
    finite_max,
    free_cuda,
    teacher_forced_run,
    top_two_gap,
)

pytestmark = [pytest.mark.cuda, pytest.mark.parity]

MODELS = [pytest.param(QWEN, id="qwen3"), pytest.param(GEMMA, id="gemma3")]
TAG = {QWEN: "qwen3", GEMMA: "gemma3"}
BLOCK = 16
TEACHER_STEPS = 16
FIRST_TOKEN_NOTES = 6  # about a hundred tokens

# D13a: the largest |ours - HF| over the full-vocabulary first-token logits of the prompt above.
# Measurement commit, replaced in the next commit.
HF_FP16_TOL = {QWEN: float("inf"), GEMMA: float("inf")}

# D13b: the largest |triton - reference| over the logits of the 17 steps (the prefill and 16
# teacher-forced decode steps). Measurement commit, replaced in the next commit.
TEACHER_TOL = {QWEN: float("inf"), GEMMA: float("inf")}


def first_token_ids(model: str) -> list[int]:
    return Tokenizer(checkpoint(model)).encode(numbered_notes(FIRST_TOKEN_NOTES))


def teacher_prompt(model: str) -> list[int]:
    """The ~600-token notes prompt of the golden past-window case: past Gemma's window."""
    ids = Tokenizer(checkpoint(model)).encode(numbered_notes(WINDOW_NOTES[GEMMA]))
    if model == GEMMA:
        assert len(ids) > GEMMA_WINDOW
    return ids


@pytest.mark.parametrize("model", MODELS)
def test_first_token_logits_vs_hf_fp16_cuda(model, record_property):
    path = checkpoint(model)
    dtype = T4_DTYPE[model]
    ids = first_token_ids(model)
    ours_model, _, _ = build_model(path, device="cuda", dtype=dtype)
    runner = PagedRunner(
        ours_model, num_blocks=blocks_for(BLOCK, len(ids)), block_size=BLOCK, seed=1
    )
    ours = runner.step({0: ids})[0]
    del runner, ours_model
    free_cuda()  # only one copy of the weights lives on the device at a time

    hf = (
        AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="eager")
        .eval()
        .to("cuda")
    )
    expected = hf_last_logits(hf, ids)
    del hf  # before the asserts: a failing test must not keep the weights alive
    free_cuda()

    assert ours.shape == expected.shape
    assert all_finite(ours) and all_finite(expected), "a non-finite logit (FP16 overflow?)"
    difference = finite_max([(ours - expected).abs().max().item()])
    tag = TAG[model]
    record_property(f"measure_hf_fp16_{tag}", difference)
    record_property(f"measure_hf_fp16_argmax_equal_{tag}", int(ours.argmax() == expected.argmax()))
    record_property(f"measure_hf_fp16_top_two_gap_{tag}", top_two_gap(expected))
    assert difference <= HF_FP16_TOL[model], f"{model}: max abs diff {difference}"
    if top_two_gap(expected) > HF_FP16_TOL[model]:
        assert ours.argmax() == expected.argmax()


@pytest.mark.parametrize("model", MODELS)
def test_teacher_forced_triton_vs_reference_fp16(model, monkeypatch, record_property):
    path = checkpoint(model)
    dtype = T4_DTYPE[model]
    prompt = teacher_prompt(model)
    launches = count_launches(monkeypatch)

    ref_rows, choices = teacher_forced_run(path, "reference", dtype, prompt, TEACHER_STEPS)
    assert len(launches) == 0, "the reference backend launched the kernel"
    forced = choices[:TEACHER_STEPS]
    tri_rows, _ = teacher_forced_run(path, "triton", dtype, prompt, TEACHER_STEPS, forced=forced)
    num_layers = load_config(path).num_hidden_layers
    # the prefill step runs the reference; each of the 16 decode steps launches once per layer
    assert len(launches) == TEACHER_STEPS * num_layers

    assert len(ref_rows) == len(tri_rows) == TEACHER_STEPS + 1
    for step, (ref, tri) in enumerate(zip(ref_rows, tri_rows, strict=True)):
        assert all_finite(ref), f"step {step}: non-finite reference logits"
        assert all_finite(tri), f"step {step}: non-finite triton logits"
    differences = [(t - r).abs().max().item() for r, t in zip(ref_rows, tri_rows, strict=True)]
    difference = finite_max(differences)
    tag = TAG[model]
    flips = [
        step
        for step, (r, t) in enumerate(zip(ref_rows, tri_rows, strict=True))
        if int(r.argmax()) != int(t.argmax())
    ]
    gaps = [top_two_gap(r) for r in ref_rows]
    record_property(f"measure_teacher_{tag}", difference)
    record_property(f"measure_teacher_prefill_{tag}", differences[0])
    record_property(f"measure_teacher_argmax_flips_{tag}", len(flips))
    record_property(f"measure_teacher_min_top_two_gap_{tag}", min(gaps))
    record_property(f"measure_teacher_prompt_tokens_{tag}", len(prompt))

    assert difference <= TEACHER_TOL[model], f"{model}: per-step max abs diffs {differences}"
    for step in flips:
        assert gaps[step] <= TEACHER_TOL[model], (
            f"{model}: step {step} greedy ids differ although the reference's top-two gap "
            f"{gaps[step]} exceeds the bound {TEACHER_TOL[model]}"
        )
