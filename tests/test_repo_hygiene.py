import pathlib
import re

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


def test_env_is_ignored():
    assert ".env" in (ROOT / ".gitignore").read_text().splitlines()


def test_no_vizuara_branding_outside_credit():
    for name in ["pyproject.toml", "SPEC.md", "FACTS.md", "STYLE.md"]:
        assert "Vizuara AI Labs ·" not in (ROOT / name).read_text(), name
