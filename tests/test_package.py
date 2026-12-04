import pathlib
import tomllib
from importlib.metadata import version

import pytest
import torch

import nanoserve


def test_version():
    # The version lives in nanoserve/__init__.py only; hatch reads it into the package metadata.
    assert nanoserve.__version__ == version("nanoserve")


def test_uv_cache_keys_track_the_version_file():
    # hatch reads the version from nanoserve/__init__.py; without this, uv would not rebuild the
    # editable install after a version bump and importlib.metadata would report the old version.
    root = pathlib.Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    keys = [key.get("file") for key in config["tool"]["uv"]["cache-keys"]]
    assert "nanoserve/__init__.py" in keys
    assert "pyproject.toml" in keys


@pytest.mark.mps
def test_mps_tensor_roundtrip():
    x = torch.arange(4, device="mps", dtype=torch.float32)
    assert x.sum().item() == 6.0
