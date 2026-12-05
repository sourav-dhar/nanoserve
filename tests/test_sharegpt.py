"""The seeded ShareGPT sample: vLLM's filters and order, a pinned file, a hash of the result."""

import hashlib
import json
import pathlib
import random

import pytest

from bench.workloads import sharegpt
from bench.workloads.sharegpt import (
    SHAREGPT_FILE,
    SHAREGPT_REPO,
    SHAREGPT_REVISION,
    WorkItem,
    download_sharegpt,
    sample_sharegpt,
    tokenizer_encoder,
    workload_meta,
    workload_sha256,
)
from tests.engine_helpers import build_engine_tokenizer

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "sharegpt_fixture.json"
"""Hand-written entries in the ShareGPT shape: 17 ``normal_*`` entries that pass the filters under
both test encoders, two ``keep_*`` boundary entries (long, so only the word-count encoder keeps
them), and five ``drop_*`` entries that each break one filter."""
WORDS = str.split
"""The test encoder: one token per word."""
NORMAL = 17
EXTRA = 3
"""``multi_3turn``, ``multi_4turn`` (a last turn that differs from turn 1 in length) and
``gptfirst`` (turn 0 is from ``gpt``): kept by vLLM, which looks at turns 0 and 1 only."""
KEEP_WORDS = 2
KEPT = NORMAL + EXTRA + KEEP_WORDS
"""Entries that survive under the word-count encoder."""
SHORT = NORMAL + EXTRA
SEED = 7


def fixture_entries() -> list[dict]:
    return json.loads(FIXTURE.read_text())


def ids_of(items: list[WorkItem]) -> list[str]:
    """Map sampled items back to the fixture ids through their prompts."""
    by_prompt = {
        e["conversations"][0]["value"]: e["id"] for e in fixture_entries() if "conversations" in e
    }
    return [by_prompt[item.prompt] for item in items]


def sample(num: int, *, seed: int = SEED, encode=WORDS) -> list[WorkItem]:
    return sample_sharegpt(
        FIXTURE, num_requests=num, seed=seed, encode=encode, expected_sha256=None
    )


def vllm_reference_ids(seed: int) -> list[str]:
    """vLLM v0.34.0 ``ShareGPTDataset`` written out longhand (global ``random``, words as tokens)."""
    data = [e for e in fixture_entries() if "conversations" in e and len(e["conversations"]) >= 2]
    state = random.getstate()
    try:
        random.seed(seed)
        random.shuffle(data)
    finally:
        random.setstate(state)
    kept = []
    for entry in data:
        prompt, completion = entry["conversations"][0]["value"], entry["conversations"][1]["value"]
        prompt_len, output_len = len(prompt.split()), len(completion.split())
        if prompt_len < 4 or output_len < 4 or prompt_len > 1024 or prompt_len + output_len > 2048:
            continue
        kept.append(entry["id"])
    return kept


def test_sample_is_seeded_and_deterministic():
    state = random.getstate()
    try:
        first = sample(NORMAL)
        random.seed(123)  # the global generator must not matter
        second = sample(NORMAL)
        other = sample(NORMAL, seed=SEED + 1)
    finally:
        random.setstate(state)
    assert first == second
    assert workload_sha256(first) == workload_sha256(second)
    assert [i.prompt for i in first] != [i.prompt for i in other]
    assert workload_sha256(first) != workload_sha256(other)
    assert ids_of(first) != sorted(ids_of(first))  # shuffled, not file order


def test_sample_leaves_global_random_untouched():
    state = random.getstate()
    try:
        random.seed(99)
        before = random.getstate()
        sample(NORMAL)
        assert random.getstate() == before
    finally:
        random.setstate(state)


def test_filters_follow_vllm():
    items = sample(KEPT)
    got = set(ids_of(items))
    assert not {i for i in got if i.startswith("drop_")}
    # The boundary cases are kept: prompt of exactly 1024, total of exactly 2048, 4-word prompt.
    assert {"keep_prompt_1024_words", "keep_total_2048_words", "normal_16"} <= got
    assert len(items) == KEPT
    with pytest.raises(ValueError):
        sample(KEPT + 1)  # nothing else survives


def test_max_tokens_is_reference_reply_length():
    by_id = {e["id"]: e for e in fixture_entries()}
    items = sample(KEPT)
    for entry_id, item in zip(ids_of(items), items, strict=True):
        conversation = by_id[entry_id]["conversations"]
        assert item.prompt == conversation[0]["value"]
        assert item.prompt_len == len(conversation[0]["value"].split())
        # The reply is turn 1, not turn 0 (which is the prompt).
        assert item.max_tokens == len(conversation[1]["value"].split())


def test_only_turns_zero_and_one_are_used():
    """vLLM reads turns 0 and 1 of any entry with at least two turns, whoever speaks first."""
    by_id = {e["id"]: e for e in fixture_entries() if "conversations" in e}
    assert len(by_id["multi_3turn"]["conversations"]) == 3
    assert len(by_id["multi_4turn"]["conversations"]) == 4
    assert by_id["gptfirst"]["conversations"][0]["from"] == "gpt"
    for seed in (0, SEED):
        reference = vllm_reference_ids(seed)
        assert {"multi_3turn", "multi_4turn", "gptfirst"} <= set(reference)
        items = dict(zip(ids_of(sample(KEPT, seed=seed)), sample(KEPT, seed=seed), strict=True))
        assert list(items) == reference
    for entry_id in ("multi_3turn", "multi_4turn"):
        turns = by_id[entry_id]["conversations"]
        # The last turn is deliberately not the same length as turn 1, so reading it would show.
        assert len(turns[-1]["value"].split()) != len(turns[1]["value"].split())
        assert items[entry_id].max_tokens == len(turns[1]["value"].split())
    assert items["gptfirst"].prompt == by_id["gptfirst"]["conversations"][0]["value"]
    assert "drop_no_conversations" not in items


def test_takes_the_first_n_of_the_shuffle():
    assert ids_of(sample(5)) == vllm_reference_ids(SEED)[:5]


@pytest.mark.parametrize("num_requests", [0, -1])
def test_num_requests_below_one_raises(num_requests):
    with pytest.raises(ValueError, match="num_requests"):
        sample(num_requests)


def test_too_few_entries_raises():
    with pytest.raises(ValueError, match="fewer than"):
        sample(KEPT + 1)


def test_sha256_mismatch_raises():
    with pytest.raises(ValueError, match="sha256"):
        sample_sharegpt(FIXTURE, num_requests=3, seed=SEED, encode=WORDS, expected_sha256="0" * 64)
    right = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert (
        len(
            sample_sharegpt(FIXTURE, num_requests=3, seed=SEED, encode=WORDS, expected_sha256=right)
        )
        == 3
    )


def test_default_expected_hash_is_the_pinned_one():
    # The fixture is not the pinned file, so the default check must refuse it.
    with pytest.raises(ValueError, match="sha256"):
        sample_sharegpt(FIXTURE, num_requests=3, seed=SEED, encode=WORDS)


def test_workload_hash_changes_with_any_prompt():
    items = sample(6)
    base = workload_sha256(items)
    assert base == workload_sha256(list(items))
    for k in range(len(items)):
        changed = list(items)
        changed[k] = WorkItem(items[k].prompt + "x", items[k].prompt_len, items[k].max_tokens)
        assert workload_sha256(changed) != base
        longer = list(items)
        longer[k] = WorkItem(items[k].prompt, items[k].prompt_len, items[k].max_tokens + 1)
        assert workload_sha256(longer) != base
    assert workload_sha256(items[::-1]) != base  # order matters


def test_workload_hash_is_canonical_json():
    items = [WorkItem('héllo "q"', 2, 5), WorkItem("b", 1, 6)]
    text = json.dumps([['héllo "q"', 5], ["b", 6]], ensure_ascii=False, separators=(",", ":"))
    assert workload_sha256(items) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    # prompt_len is client-side filtering data and is not part of the hash.
    assert workload_sha256([WorkItem("b", 99, 6)]) == workload_sha256([WorkItem("b", 1, 6)])


def test_workload_meta_fields():
    items = sample(4)
    meta = workload_meta(items, seed=SEED, path_sha256="ab" * 32)
    assert meta == {
        "name": "sharegpt",
        "dataset": SHAREGPT_REPO,
        "file": SHAREGPT_FILE,
        "revision": SHAREGPT_REVISION,
        "file_sha256": "ab" * 32,
        "seed": SEED,
        "filters": {"min_len": 4, "max_prompt_len": 1024, "max_total_len": 2048},
        "num_items": 4,
        "workload_sha256": workload_sha256(items),
    }
    json.dumps(meta, allow_nan=False)


def test_pinned_constants():
    assert SHAREGPT_REPO == "anon8231489123/ShareGPT_Vicuna_unfiltered"
    assert SHAREGPT_FILE == "ShareGPT_V3_unfiltered_cleaned_split.json"
    assert SHAREGPT_REVISION == "192ab2185289094fc556ec8ce5ce1e8e587154ca"
    assert (
        sharegpt.SHAREGPT_SHA256
        == "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
    )


def test_fixture_normal_entries_pass_under_the_tiny_tokenizer(tmp_path):
    build_engine_tokenizer(tmp_path)
    encode = tokenizer_encoder(str(tmp_path))
    # Under characters-as-tokens the two short-word entries (8 and 5 characters) are long enough
    # and the four entries of 1000+ words are over the limits, so SHORT + 2 entries survive.
    items = sample(SHORT + 2, encode=encode)
    got = set(ids_of(items))
    assert {f"normal_{k:02d}" for k in range(NORMAL)} <= got
    assert {"multi_3turn", "multi_4turn", "gptfirst"} <= got
    assert got - {f"normal_{k:02d}" for k in range(NORMAL)} - {
        "multi_3turn",
        "multi_4turn",
        "gptfirst",
    } == {"drop_short_prompt", "drop_short_reply"}
    # One id per character in the tiny tokenizer.
    assert all(item.prompt_len == len(item.prompt) for item in items)
    with pytest.raises(ValueError):
        sample(SHORT + 3, encode=encode)


def test_tokenizer_encoder_keeps_special_tokens(monkeypatch):
    calls = []

    class FakeTokenizer:
        def __init__(self, model):
            calls.append(("init", model))

        def encode(self, text, add_special_tokens=True):
            calls.append(("encode", text, add_special_tokens))
            return [0] + [1] * len(text.split()) if add_special_tokens else [1] * len(text.split())

    monkeypatch.setattr("nanoserve.tokenizer.Tokenizer", FakeTokenizer)
    encode = tokenizer_encoder("some/model")
    assert calls == [("init", "some/model")]  # the tokenizer is loaded once, when built
    assert encode("a b") == [0, 1, 1]
    assert calls[-1] == ("encode", "a b", True)


def test_download_verifies_the_hash(monkeypatch):
    seen = {}

    def fake_download(**kwargs):
        seen.update(kwargs)
        return str(FIXTURE)

    monkeypatch.setattr(sharegpt, "hf_hub_download", fake_download)
    with pytest.raises(ValueError, match="sha256"):
        download_sharegpt()  # the fixture is not the pinned file
    assert seen == {
        "repo_id": SHAREGPT_REPO,
        "filename": SHAREGPT_FILE,
        "revision": SHAREGPT_REVISION,
        "repo_type": "dataset",
    }
    monkeypatch.setattr(
        sharegpt, "SHAREGPT_SHA256", hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    )
    assert download_sharegpt() == FIXTURE


def test_matches_vllm_reference_order():
    for seed in (0, 1, SEED, 12345):
        reference = vllm_reference_ids(seed)
        assert len(reference) == KEPT
        assert ids_of(sample(len(reference), seed=seed)) == reference
