import pytest
import torch


def pytest_collection_modifyitems(config, items):
    skips = {
        "mps": (
            torch.backends.mps.is_available(),
            pytest.mark.skip(reason="MPS device not available"),
        ),
        "cuda": (
            torch.cuda.is_available(),
            pytest.mark.skip(reason="CUDA device not available"),
        ),
    }
    for item in items:
        for marker, (available, skip) in skips.items():
            if marker in item.keywords and not available:
                item.add_marker(skip)
