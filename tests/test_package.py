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


def test_package_exports():
    from nanoserve import LLM, EngineConfig, LLMEngine, RequestOutput, SamplingParams
    from nanoserve import engine as engine_package
    from nanoserve.engine import llm_engine, model_runner, sequence

    assert nanoserve.__all__ == [
        "LLM",
        "LLMEngine",
        "EngineConfig",
        "SamplingParams",
        "RequestOutput",
        "__version__",
    ]
    assert LLM is llm_engine.LLM and LLMEngine is llm_engine.LLMEngine
    assert RequestOutput is sequence.RequestOutput
    assert EngineConfig.__module__ == "nanoserve.config"
    assert SamplingParams.__module__ == "nanoserve.config"
    assert engine_package.OutputProcessor is sequence.OutputProcessor
    assert engine_package.ModelRunner is model_runner.ModelRunner
    assert engine_package.ModelRunnerOutput is model_runner.ModelRunnerOutput
    assert engine_package.EngineGenerators is llm_engine.EngineGenerators
    assert engine_package.EngineError is llm_engine.EngineError
    for name in ("SamplingMetadata", "build_sampling_metadata", "make_generator", "sample"):
        assert hasattr(engine_package, name)
    for name in engine_package.__all__:
        assert hasattr(engine_package, name)
