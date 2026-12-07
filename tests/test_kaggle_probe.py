"""scripts/kaggle_probe.py on the Mac: the parts that need no GPU."""

import hashlib

import pytest
import torch

from scripts import kaggle_probe, kaggle_run


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture(autouse=True)
def default_constants(monkeypatch):
    monkeypatch.setattr(kaggle_run, "GEMMA_MODEL_VERSION", None)
    monkeypatch.setattr(kaggle_run, "GEMMA_MOUNT_DIR", None)
    monkeypatch.setattr(kaggle_run, "GEMMA_MANIFEST", {})
    monkeypatch.setattr(kaggle_probe, "INPUT_ROOT", "/nonexistent-kaggle-input")


def test_manifest_comparison(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    (tmp_path / "bad.json").write_bytes(b"changed")
    (tmp_path / "extra.txt").write_bytes(b"x")
    manifest = {
        "config.json": sha(b"{}"),
        "bad.json": sha(b"original"),
        "gone.json": sha(b"gone"),
    }
    results = kaggle_probe.compare_manifest(tmp_path, manifest)
    assert results == {"config.json": "OK", "bad.json": "MISMATCH", "gone.json": "MISSING"}


def test_manifest_comparison_handles_nested_names(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.bin").write_bytes(b"a")
    assert kaggle_probe.compare_manifest(tmp_path, {"sub/a.bin": sha(b"a")}) == {"sub/a.bin": "OK"}


@pytest.mark.parametrize("names, expected", [([], 0), (["model.safetensors"], 1), (["a", "b"], 2)])
def test_count_safetensors(tmp_path, names, expected):
    for name in names:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "model.safetensors").write_bytes(b"w")
    assert kaggle_probe.count_model_safetensors(tmp_path) == expected


def test_tree_is_depth_limited(tmp_path):
    (tmp_path / "a" / "b" / "c").mkdir(parents=True)
    (tmp_path / "a" / "b" / "c" / "deep.txt").write_bytes(b"x")
    (tmp_path / "a" / "top.txt").write_bytes(b"x")
    lines = kaggle_probe.tree_lines(tmp_path, max_depth=2)
    text = "\n".join(lines)
    assert "top.txt" in text
    assert "deep.txt" not in text
    assert "c" not in [line.strip().rstrip("/") for line in lines]


def test_exits_zero_without_cuda_and_without_mount(no_cuda, capsys):
    assert kaggle_probe.main([]) == 0
    out = capsys.readouterr().out
    assert "Gemma checks skipped" in out
    assert "GEMMA_MODEL_VERSION" in out
    assert "CUDA" in out


def test_exits_zero_when_the_mount_is_missing(no_cuda, monkeypatch, capsys):
    monkeypatch.setattr(kaggle_run, "GEMMA_MODEL_VERSION", 1)
    monkeypatch.setattr(kaggle_run, "GEMMA_MOUNT_DIR", "/nonexistent/gemma")
    assert kaggle_probe.main([]) == 0
    assert "not found" in capsys.readouterr().out


def test_mount_dir_unknown_lists_candidates(no_cuda, monkeypatch, tmp_path, capsys):
    (tmp_path / "gemma" / "1").mkdir(parents=True)
    (tmp_path / "gemma" / "1" / "model.safetensors").write_bytes(b"w")
    monkeypatch.setattr(kaggle_probe, "INPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(kaggle_run, "GEMMA_MODEL_VERSION", 1)
    assert kaggle_probe.main([]) == 0
    out = capsys.readouterr().out
    assert "GEMMA_MOUNT_DIR is not set" in out
    assert str(tmp_path / "gemma" / "1") in out


def test_one_candidate_mount_is_used_for_the_manifest_check(no_cuda, monkeypatch, tmp_path, capsys):
    mount = tmp_path / "gemma" / "1"
    mount.mkdir(parents=True)
    (mount / "config.json").write_bytes(b"{}")
    (mount / "model.safetensors").write_bytes(b"w")
    monkeypatch.setattr(kaggle_probe, "INPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(kaggle_run, "GEMMA_MODEL_VERSION", 1)
    monkeypatch.setattr(
        kaggle_run, "GEMMA_MANIFEST", {"config.json": sha(b"{}"), "tokenizer.json": sha(b"")}
    )
    assert kaggle_probe.main([]) == 0
    out = capsys.readouterr().out
    assert f"using discovered mount {mount}" in out
    assert "OK config.json" in out
    assert "MISSING tokenizer.json" in out
    assert "exactly one model.safetensors: yes" in out
    assert "FP16 prefill skipped: CUDA is not available" in out  # the prefill ran on the mount


def test_two_candidate_mounts_are_only_listed(no_cuda, monkeypatch, tmp_path, capsys):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_bytes(b"w")
    monkeypatch.setattr(kaggle_probe, "INPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(kaggle_run, "GEMMA_MODEL_VERSION", 1)
    monkeypatch.setattr(kaggle_run, "GEMMA_MANIFEST", {"config.json": sha(b"{}")})
    assert kaggle_probe.main([]) == 0
    out = capsys.readouterr().out
    assert str(tmp_path / "a") in out and str(tmp_path / "b") in out
    assert "using discovered mount" not in out
    assert "MISSING config.json" not in out


def test_manifest_check_is_printed_and_never_fails_the_run(no_cuda, monkeypatch, tmp_path, capsys):
    mount = tmp_path / "gemma"
    mount.mkdir()
    (mount / "config.json").write_bytes(b"{}")
    (mount / "model.safetensors").write_bytes(b"w")
    monkeypatch.setattr(kaggle_run, "GEMMA_MODEL_VERSION", 1)
    monkeypatch.setattr(kaggle_run, "GEMMA_MOUNT_DIR", str(mount))
    monkeypatch.setattr(
        kaggle_run,
        "GEMMA_MANIFEST",
        {"config.json": sha(b"{}"), "model.safetensors": sha(b"other"), "tokenizer.json": sha(b"")},
    )
    assert kaggle_probe.main([]) == 0
    out = capsys.readouterr().out
    assert "OK config.json" in out
    assert "MISMATCH model.safetensors" in out
    assert "MISSING tokenizer.json" in out
    assert "exactly one model.safetensors: yes" in out
    assert "FP16 prefill skipped" in out  # no CUDA here


def test_a_crashing_section_is_logged_and_does_not_change_the_exit_code(
    no_cuda, monkeypatch, capsys
):
    def boom():
        raise RuntimeError("section blew up")

    monkeypatch.setattr(kaggle_probe, "print_environment", boom)
    assert kaggle_probe.main([]) == 0
    out = capsys.readouterr().out
    assert "section blew up" in out
    assert "Gemma checks skipped" in out  # later sections still run


def test_prompt_is_longer_than_600_tokens_and_deterministic():
    ids = kaggle_probe.prompt_ids()
    assert len(ids) > 600
    assert ids == kaggle_probe.prompt_ids()
    assert min(ids) > 0
