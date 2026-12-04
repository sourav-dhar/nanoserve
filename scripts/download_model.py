"""Pull a model's weights and tokenizer from Hugging Face into the local model directory.

    python scripts/download_model.py --model Qwen/Qwen3-0.6B

The model and directory default to the ``MODEL_ID`` and ``MODEL_DIR`` environment variables
when they are non-empty, and otherwise to the ``EngineConfig`` defaults. A gated model needs
``HF_TOKEN`` in the environment first. The token is read from the environment only, passed
to the Hub, and never printed or written to disk by this script.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from collections.abc import Sequence

from nanoserve.config import EngineConfig
from nanoserve.model.loader import download_model, hf_token_from_env


def _default(env_name: str, field_name: str) -> str:
    # Read the dataclass default, not EngineConfig(): construction probes the device.
    default = next(f for f in dataclasses.fields(EngineConfig) if f.name == field_name).default
    return os.environ.get(env_name) or default


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=_default("MODEL_ID", "model"))
    parser.add_argument("--model-dir", default=_default("MODEL_DIR", "model_dir"))
    args = parser.parse_args(argv)

    path = download_model(args.model, args.model_dir, hf_token_from_env())
    print(f"Downloaded {args.model} to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
