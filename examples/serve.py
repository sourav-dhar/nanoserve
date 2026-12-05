"""Start the OpenAI-compatible server.

    uv run python examples/serve.py --model ./models/Qwen__Qwen3-0.6B

``--model``, ``--host`` and ``--port`` default to the ``MODEL_ID``, ``HOST`` and ``PORT``
environment variables, then to ``Qwen/Qwen3-0.6B``, ``127.0.0.1`` and ``8000``. They are written
back to the environment because that is where the server reads them. The other settings are the
``NANOSERVE_*`` environment variables of ``EngineConfig.from_env``; this script has no further
flags. The same server starts with ``uv run python -m nanoserve.server.api``.
"""

from __future__ import annotations

import argparse
import os
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_ID") or "Qwen/Qwen3-0.6B",
        help="Hugging Face id or a local path (default: $MODEL_ID, else Qwen/Qwen3-0.6B)",
    )
    parser.add_argument("--host", default=os.environ.get("HOST") or "127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT") or "8000"))
    args = parser.parse_args(argv)

    os.environ["MODEL_ID"] = args.model
    os.environ["HOST"] = args.host
    os.environ["PORT"] = str(args.port)

    from nanoserve.server import api  # after the environment is set; importing loads torch

    api.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
