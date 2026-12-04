from importlib.metadata import version

import pytest
import torch

import nanoserve


def test_version():
    # The version lives in nanoserve/__init__.py only; hatch reads it into the package metadata.
    assert nanoserve.__version__ == version("nanoserve")


@pytest.mark.mps
def test_mps_tensor_roundtrip():
    x = torch.arange(4, device="mps", dtype=torch.float32)
    assert x.sum().item() == 6.0
