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
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"per_token_floor_ms": 0.7717' in proc.stdout
