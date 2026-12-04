"""Pull a model's weights and tokenizer from Hugging Face into the local model directory.

    python scripts/download_model.py --model Qwen/Qwen3-0.6B

The model and directory default to the ``MODEL_ID`` and ``MODEL_DIR`` environment variables
when they are non-empty, and otherwise to the ``EngineConfig`` defaults. A gated model needs
``HF_TOKEN`` in the environment first. The token is read from the environment only, passed
to the Hub, and never printed or written to disk by this script. When the Hub refuses or
cannot serve the download, the script exits 1 and says what to do.
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import os
import sys
from collections.abc import Sequence

from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)

from nanoserve.config import EngineConfig
from nanoserve.model.loader import download_model, hf_token_from_env


def _default(env_name: str, field_name: str) -> str:
    # Read the dataclass default, not EngineConfig(): construction probes the device.
    default = next(f for f in dataclasses.fields(EngineConfig) if f.name == field_name).default
    return os.environ.get(env_name) or default


def _refusal_message(model: str, token_set: bool) -> str:
    return (
        f"Could not download {model}: the Hub refused or could not serve the request (gated, "
        "private, not found, offline, or an invalid token).\n"
        f"Accept the license on https://huggingface.co/{model}, create an access token on "
        "huggingface.co, and put it in HF_TOKEN in the environment, for example\n"
        f"  uv run --env-file .env python scripts/download_model.py --model {model}\n"
        f"HF_TOKEN is {'set' if token_set else 'not set'}."
    )


def _refused(error: Exception) -> bool:
    # LocalEntryNotFoundError is what a first download raises while offline (an empty
    # local_dir and no connection); IncompleteSnapshotError is its subclass.
    if isinstance(error, GatedRepoError | RepositoryNotFoundError | LocalEntryNotFoundError):
        return True
    return isinstance(error, HfHubHTTPError) and error.response.status_code in (401, 403)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=_default("MODEL_ID", "model"))
    parser.add_argument("--model-dir", default=_default("MODEL_DIR", "model_dir"))
    args = parser.parse_args(argv)

    token = hf_token_from_env()
    try:
        path = download_model(args.model, args.model_dir, token)
    except (HfHubHTTPError, LocalEntryNotFoundError) as error:
        if not _refused(error):
            raise
        print(_refusal_message(args.model, token is not None), file=sys.stderr)
        return 1
    # snapshot_download swallows a refusal and returns local_dir when it already holds files
    # (config and tokenizer from an earlier run), so a refusal is also "no weights came back".
    if not glob.glob(os.path.join(glob.escape(path), "*.safetensors")):
        print(_refusal_message(args.model, token is not None), file=sys.stderr)
        return 1
    print(f"Downloaded {args.model} to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
