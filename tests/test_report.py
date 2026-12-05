"""The results report: loading, rendering, and the cross-engine headline ratio (S09, Task 8)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from bench.report import ResultsError, headline_ratio, load_results, render_results

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures" / "bench"


def _fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _ours() -> dict:
    return _fixture("nanoserve_fixture.json")


def _theirs() -> dict:
    return _fixture("vllm_fixture.json")


def _write(directory: Path, name: str, data: object) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(data), encoding="utf-8")


def _both(directory: Path) -> list[dict]:
    _write(directory, "nanoserve_fixture.json", _ours())
    _write(directory, "vllm_fixture.json", _theirs())
    return load_results(directory)


# --- rendering ------------------------------------------------------------------------------------


def test_render_matches_expected_markdown():
    expected = (FIXTURES / "expected_results.md").read_text(encoding="utf-8")
    assert render_results(load_results(FIXTURES)) == expected


def test_render_is_byte_identical_twice():
    first = render_results(load_results(FIXTURES))
    second = render_results(load_results(FIXTURES))
    assert first == second
    assert first.endswith("\n") and not first.endswith("\n\n")


def test_none_renders_as_a_dash_never_the_word_none():
    out = render_results(load_results(FIXTURES))
    assert "None" not in out and "null" not in out
    assert "| — | — | — | — |" in out  # the vLLM points have no KV fields


def test_files_load_sorted_by_name_whatever_the_directory_order(tmp_path, monkeypatch):
    for name in ("b.json", "c.json", "a.json"):
        data = _ours()
        data["model_label"] = f"model-{name}"
        _write(tmp_path, name, data)
    real_glob = Path.glob
    # A directory listing in reverse name order: the loader must still sort by name.
    monkeypatch.setattr(
        Path, "glob", lambda self, pattern: iter(sorted(real_glob(self, pattern), reverse=True))
    )
    labels = [result["model_label"] for result in load_results(tmp_path)]
    assert labels == ["model-a.json", "model-b.json", "model-c.json"]


def test_empty_results_keep_the_placeholder_table(tmp_path):
    out = render_results(load_results(tmp_path))
    assert "| Engine | Hardware | Throughput (tok/s) | p95 TTFT (ms) | Source |" in out
    assert "measure with the harness" in out
    assert "`make bench` (see Benchmark it)" in out
    assert load_results(tmp_path / "missing") == []


def test_headline_sentence_needs_a_pair_and_vllm_row_is_a_placeholder(tmp_path):
    _write(tmp_path, "nanoserve_fixture.json", _ours())
    out = render_results(load_results(tmp_path))
    assert "reached" not in out
    row = next(line for line in out.splitlines() if line.startswith("| vLLM |"))
    assert row.count("measure with the harness") == 3
    assert "S11 (A100, same client)" in row


def test_no_point_meets_slo_renders_words(tmp_path):
    ours = _ours()
    ours["headline"]["throughput_at_slo"] = None
    _write(tmp_path, "nanoserve_fixture.json", ours)
    _write(tmp_path, "vllm_fixture.json", _theirs())
    out = render_results(load_results(tmp_path))
    row = next(line for line in out.splitlines() if line.startswith("| nanoserve |"))
    assert "no point met the SLO" in row
    assert "reached" not in out  # no ratio without a headline


def test_highest_rate_swept_when_no_higher_rate_exists(tmp_path):
    ours = _ours()
    ours["headline"]["throughput_at_slo"]["next_rate"] = None
    _write(tmp_path, "nanoserve_fixture.json", ours)
    out = render_results(load_results(tmp_path))
    assert "at 4 req/s; highest rate swept" in out


def test_pipes_are_escaped_in_every_cell(tmp_path):
    ours = _ours()
    ours["hardware"] = "GPU|X"
    ours["model_label"] = "org|model"
    _write(tmp_path, "nanoserve_fixture.json", ours)
    row = next(
        line
        for line in render_results(load_results(tmp_path)).splitlines()
        if line.startswith("| nanoserve |")
    )
    assert "GPU\\|X" in row and "org\\|model" in row
    assert "GPU|X" not in row


@pytest.mark.parametrize("field", ["hardware", "model_label", "engine"])
def test_a_newline_in_a_cell_is_rejected(tmp_path, field):
    ours = _ours()
    ours[field] = "a\nb"
    _write(tmp_path, "nanoserve_fixture.json", ours)
    with pytest.raises(ResultsError, match="single line"):
        render_results(load_results(tmp_path))


# --- loading --------------------------------------------------------------------------------------


def test_load_results_keeps_the_readme_sync_messages(tmp_path):
    (tmp_path / "a.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(ResultsError, match="a.json is not readable JSON"):
        load_results(tmp_path)
    (tmp_path / "a.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ResultsError, match="a.json must contain a JSON object"):
        load_results(tmp_path)


def test_bad_schema_names_the_file(tmp_path):
    broken = _ours()
    del broken["hardware"]
    _write(tmp_path, "broken.json", broken)
    with pytest.raises(ResultsError, match=r"broken\.json.*'hardware'"):
        load_results(tmp_path)


def test_bad_schema_names_a_missing_nested_key(tmp_path):
    broken = _ours()
    del broken["workload"]["name"]
    _write(tmp_path, "broken.json", broken)
    with pytest.raises(ResultsError, match=r"broken\.json.*'workload\.name'"):
        load_results(tmp_path)


def test_bad_schema_names_a_missing_point_key(tmp_path):
    broken = _ours()
    del broken["points"][2]["ttft_ms_p95"]
    _write(tmp_path, "broken.json", broken)
    with pytest.raises(ResultsError, match=r"broken\.json.*points\[2\]\.ttft_ms_p95"):
        load_results(tmp_path)


def test_other_schema_version_is_refused(tmp_path):
    other = _ours()
    other["schema_version"] = 2
    _write(tmp_path, "future.json", other)
    with pytest.raises(ResultsError, match=r"future\.json.*schema_version"):
        load_results(tmp_path)


def test_report_imports_no_torch():
    result = subprocess.run(
        [sys.executable, "-c", "import bench.report, sys; assert 'torch' not in sys.modules"],
        check=False,
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


# --- the headline ratio ---------------------------------------------------------------------------


def test_ratio_computed_when_comparable():
    ratio, reason = headline_ratio(_ours(), _theirs())
    assert ratio == pytest.approx(320.0 / 400.0)
    assert reason == ""


def test_ratio_uses_throughput_at_slo_not_peak():
    # peak/peak would be 400 / 480; the headline is 320 / 400.
    ratio, _ = headline_ratio(_ours(), _theirs())
    assert ratio is not None and ratio != pytest.approx(400.0 / 480.0)


def _change_hardware(d):
    d["hardware"] = "Other GPU"


def _change_workload(d):
    d["workload"]["workload_sha256"] = "0" * 64


def _change_slo(d):
    d["slo"]["ttft_ms"] = 500.0


def _change_request(d):
    d["request"]["temperature"] = 0.7


def _change_rates(d):
    d["points"][0]["request_rate"] = 1.5


def _change_seed(d):
    d["seed"] = 1


def _change_warmup(d):
    d["warmup"] = 8


def _change_label(d):
    d["model_label"] = "other/model"


def _change_dtype(d):
    d["server"] = {"engine": {"dtype": "float16"}, "env": None}


@pytest.mark.parametrize(
    ("change", "name"),
    [
        (_change_hardware, "hardware"),
        (_change_workload, "workload.workload_sha256"),
        (_change_slo, "slo"),
        (_change_request, "request"),
        (_change_rates, "request rates"),
        (_change_seed, "seed"),
        (_change_warmup, "warmup"),
        (_change_label, "model_label"),
        (_change_dtype, "server.engine.dtype"),
    ],
)
def test_ratio_refuses_mismatched_runs(change, name):
    theirs = _theirs()
    ours = _ours()
    change(theirs)
    ratio, reason = headline_ratio(ours, theirs)
    assert ratio is None
    assert name in reason


def test_ratio_names_the_first_differing_field_in_the_stated_order():
    theirs = _theirs()
    _change_seed(theirs)
    _change_workload(theirs)
    _change_hardware(theirs)
    ratio, reason = headline_ratio(_ours(), theirs)
    assert ratio is None and "hardware" in reason
    theirs["hardware"] = _ours()["hardware"]
    _, reason = headline_ratio(_ours(), theirs)
    assert "workload.workload_sha256" in reason


def test_ratio_ignores_dtype_when_one_side_does_not_report_it():
    ratio, _ = headline_ratio(_ours(), _theirs())  # the vLLM fixture has no engine block
    assert ratio is not None


@pytest.mark.parametrize("side", ["ours", "theirs"])
def test_ratio_is_none_with_a_reason_when_a_side_met_no_slo(side):
    ours, theirs = _ours(), _theirs()
    (ours if side == "ours" else theirs)["headline"]["throughput_at_slo"] = None
    ratio, reason = headline_ratio(ours, theirs)
    assert ratio is None
    assert side in reason


def test_ratio_is_none_when_the_other_side_has_zero_throughput():
    theirs = _theirs()
    theirs["headline"]["throughput_at_slo"]["output_throughput"] = 0.0
    ratio, reason = headline_ratio(_ours(), theirs)
    assert ratio is None and reason


def test_the_rendered_sentence_uses_the_ratio_of_the_two_headlines(tmp_path):
    results = _both(tmp_path)
    out = render_results(results)
    assert out.startswith(
        "nanoserve reached 80.0% of vLLM's output throughput at equal p95 TTFT (≤ 2000 ms) "
        "on Test GPU (fixture) / fixture/tiny-model.\n"
    )


def test_an_incomparable_pair_gets_no_sentence(tmp_path):
    theirs = _theirs()
    theirs["workload"]["workload_sha256"] = "f" * 64
    _write(tmp_path, "nanoserve_fixture.json", _ours())
    _write(tmp_path, "vllm_fixture.json", theirs)
    out = render_results(load_results(tmp_path))
    assert "reached" not in out
    assert "| vLLM |" in out  # the row is still listed
