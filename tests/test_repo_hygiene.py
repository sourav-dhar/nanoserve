import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SECRET = re.compile(
    r"(hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}"
    r"|sk-ant-\w{10,}|KGAT\w{10,}|AIza\w{20,}|AQ\.\w{10,})"
)


def test_license_keeps_both_notices():
    text = (ROOT / "LICENSE").read_text()
    assert "Copyright 2026 Vizuara AI Labs" in text
    assert "Copyright 2026 Sourav Dhar" in text


def test_env_example_has_no_secrets():
    assert not SECRET.search((ROOT / ".env.example").read_text())


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("git or a git checkout is not available")
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def test_env_is_ignored():
    assert _git("check-ignore", "-q", ".env").returncode == 0
    assert ".env" not in _git("ls-files").stdout.splitlines()


def test_bench_results_json_is_not_ignored():
    # The README results section is generated from committed bench/results/*.json.
    assert _git("check-ignore", "-q", "bench/results/example.json").returncode == 1


def test_no_vizuara_branding_outside_credit():
    for name in ["pyproject.toml", "SPEC.md", "FACTS.md", "STYLE.md"]:
        assert "Vizuara AI Labs ·" not in (ROOT / name).read_text(), name
