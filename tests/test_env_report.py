import math
import os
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
        ("NVIDIA GeForce RTX 4090 Laptop GPU", None),  # a different part from the pinned card
        ("NVIDIA GeForce RTX 4090 D", None),  # a sibling part, not a FACTS.md §3 row
        ("NVIDIA A100-SXM4-40GB MIG 1g.5gb", None),  # a slice gets only part of the bandwidth
        ("NVIDIA H100 80GB HBM3 MIG 1g.10gb", None),
        ("nvidia a100-sxm4-40gb mig 3g.20gb", None),  # any letter case
        ("NVIDIA A100-SXM4-40GB (MIG)", None),
        ("nvidia a100-sxm4-40gb", 1555),  # the pinned names match in any letter case
        ("  NVIDIA H100 80GB HBM3 ", 3350),
        ("GeForce RTX 4090", 1008),  # without the vendor prefix
        ("Tesla T4", None),
        (None, None),
    ],
)
def test_bandwidth_only_for_facts_pinned_gpus(name, expected):
    assert env_report.match_bandwidth(name) == expected


def test_roofline_matches_facts_arithmetic():
    r = env_report.roofline(1.2, 1555, "FACTS.md section 3")  # FACTS.md §4: Qwen3-0.6B on A100
    assert (r["per_token_floor_ms"], r["single_stream_ceiling_tok_s"]) == (0.7717, 1295.8)
    assert r["bandwidth_source"] == "FACTS.md section 3"
    assert r["note"] == "arithmetic from the bandwidth named in bandwidth_source, not a measurement"


@pytest.mark.parametrize(
    ("weight", "bandwidth"),
    [
        (0, 1555),
        (1.2, 0),
        (-1.0, 1555),
        (math.inf, 1555),  # would otherwise divide by an infinite floor
        (1.2, math.inf),  # would otherwise give a zero floor and a ZeroDivisionError
        (math.nan, 1555),
        (1.2, math.nan),
    ],
)
def test_roofline_rejects_non_positive_and_non_finite_inputs(weight, bandwidth):
    with pytest.raises(ValueError, match="finite and positive"):
        env_report.roofline(weight, bandwidth, "test")


@pytest.mark.parametrize(
    "argv",
    [
        ["--weight-gb", "0"],
        ["--weight-gb", "-1"],
        ["--weight-gb", "inf"],
        ["--weight-gb", "nan"],
        ["--bandwidth-gbps", "0"],
        ["--bandwidth-gbps", "-5"],
        ["--bandwidth-gbps", "inf"],
    ],
)
def test_bad_cli_values_are_a_usage_error_not_a_traceback(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        env_report.main(argv)
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "usage:" in err and "must be finite and positive" in err
    assert "Traceback" not in err


def _fake_stamp(gpu_name):
    return lambda: {"gpu_name": gpu_name}


def test_main_uses_the_pinned_bandwidth_for_a_matched_gpu(monkeypatch, capfd):
    monkeypatch.setattr(env_report, "env_stamp", _fake_stamp("NVIDIA A100-SXM4-40GB"))
    assert env_report.main(["--weight-gb", "1.2"]) == 0
    out = capfd.readouterr().out
    assert '"bandwidth_gbps": 1555' in out
    assert '"bandwidth_source": "FACTS.md section 3"' in out
    assert '"per_token_floor_ms": 0.7717' in out


def test_main_user_bandwidth_wins_and_is_labelled_as_user_supplied(monkeypatch, capfd):
    monkeypatch.setattr(env_report, "env_stamp", _fake_stamp("NVIDIA A100-SXM4-40GB"))
    assert env_report.main(["--weight-gb", "1.2", "--bandwidth-gbps", "900"]) == 0
    out = capfd.readouterr().out
    assert '"bandwidth_gbps": 900.0' in out
    assert '"bandwidth_source": "--bandwidth-gbps"' in out


@pytest.mark.parametrize(
    ("gpu_name", "argv", "must_mention", "must_not_mention"),
    [
        ("NVIDIA A100-SXM4-40GB", [], "--weight-gb", "--bandwidth-gbps"),  # weights size missing
        (
            "Tesla T4",
            ["--weight-gb", "1.2"],
            "--bandwidth-gbps",
            "--weight-gb",
        ),  # bandwidth missing
        (None, [], "--weight-gb", None),  # both missing
        # A flag that was passed is never asked for again.
        ("NVIDIA A100-SXM4-40GB", ["--bandwidth-gbps", "900"], "--weight-gb", "--bandwidth-gbps"),
        ("Tesla T4", ["--bandwidth-gbps", "320"], "--weight-gb", "--bandwidth-gbps"),
        (None, ["--bandwidth-gbps", "900"], "--weight-gb", "--bandwidth-gbps"),
    ],
)
def test_skipped_message_names_what_is_missing(
    monkeypatch, capfd, gpu_name, argv, must_mention, must_not_mention
):
    monkeypatch.setattr(env_report, "env_stamp", _fake_stamp(gpu_name))
    assert env_report.main(argv) == 0
    line = next(
        ln for ln in capfd.readouterr().out.splitlines() if ln.startswith("Roofline skipped.")
    )
    assert must_mention in line
    if must_not_mention:
        assert must_not_mention not in line


def test_skipped_message_asks_for_both_flags_when_neither_was_passed():
    both = env_report._skipped_message(None, "Tesla T4", None)
    assert "--weight-gb" in both and "--bandwidth-gbps" in both
    only_bandwidth = env_report._skipped_message(1.2, "Tesla T4", None)
    assert "--bandwidth-gbps" in only_bandwidth and "--weight-gb" not in only_bandwidth


def test_help_says_dot_env_is_not_loaded_automatically():
    proc = subprocess.run(
        [sys.executable, "-OO", "scripts/env_report.py", "--help"],  # survives stripped docstrings
        cwd=ROOT,
        env={**os.environ, "COLUMNS": "200"},  # argparse wraps by terminal width
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    help_text = " ".join(proc.stdout.split())  # argparse wraps the epilog
    assert "does not load .env" in help_text
    assert "--env-file .env" in help_text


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
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"per_token_floor_ms": 0.7717' in proc.stdout


def test_env_report_help_works_when_docstrings_are_stripped():
    # python -OO removes docstrings, so __doc__ is None.
    proc = subprocess.run(
        [sys.executable, "-OO", "scripts/env_report.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout
