import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLOCKED = ("triton", "flash_attn", "flashinfer", "vllm")
SCRIPT = """
import importlib, pkgutil, sys
for name in {blocked!r}:
    sys.modules[name] = None  # any `import <name>` now raises ImportError
import torch
import nanoserve
for info in pkgutil.walk_packages(nanoserve.__path__, "nanoserve."):
    importlib.import_module(info.name)
assert not torch.cuda.is_initialized(), "importing nanoserve initialized CUDA"
"""


def test_import_without_triton():
    proc = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(blocked=BLOCKED)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
