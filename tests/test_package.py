import pytest
import torch

import nanoserve


def test_version():
    assert nanoserve.__version__ == "0.1.0.dev0"


@pytest.mark.mps
def test_mps_tensor_roundtrip():
    x = torch.arange(4, device="mps", dtype=torch.float32)
    assert x.sum().item() == 6.0
