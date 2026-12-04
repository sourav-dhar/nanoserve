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


GITLEAKS = shutil.which("gitleaks")


def _fake_tokens() -> dict[str, str]:
    # Built at runtime so no token-shaped literal ever appears in the repository. The bodies are
    # scrambled on purpose: gitleaks drops matches that contain sequences like "abcdef".
    body = "q9Zx3LmP7vB2nR8tYc4WdK6hJ1sF5gA0"
    return {
        "kaggle": "KGA" + "T_" + body,
        "modal-id": "a" + "k-" + body[:22],
        "modal-secret": "a" + "s-" + body[8:30],
    }


def _scan(tmp_path: pathlib.Path, text: str) -> int:
    (tmp_path / "sample.txt").write_text(text, encoding="utf-8")
    proc = subprocess.run(
        ["gitleaks", "dir", "--no-banner", "--redact", "-c", str(ROOT / ".gitleaks.toml"),
         str(tmp_path)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    return proc.returncode


@pytest.mark.skipif(GITLEAKS is None, reason="gitleaks binary is not on PATH")
@pytest.mark.parametrize("kind", ["kaggle", "modal-id", "modal-secret"])
def test_gitleaks_config_detects_project_tokens(tmp_path, kind):
    assert _scan(tmp_path, f"pasted from a log: {_fake_tokens()[kind]}\n") == 1


@pytest.mark.skipif(GITLEAKS is None, reason="gitleaks binary is not on PATH")
def test_gitleaks_config_ignores_benign_text(tmp_path):
    benign = "Kaggle and Modal are compute hosts; run as-is, then task-runner ak-47 as-needed.\n"
    assert _scan(tmp_path, benign) == 0
