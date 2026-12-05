"""Write a tiny random checkpoint (weights, config, tokenizer) that loads on CPU in a second.

    python scripts/make_tiny_checkpoint.py DIR [--arch qwen3|gemma3]

The smoke script uses it to run the whole pipeline with no network and no real weights. The
writer lives in ``tests/engine_helpers.py`` (the tests' own tiny model builder), so this script
puts the repository root on ``sys.path`` before importing it: run from another directory or
without the package's ``tests`` folder on the path, the import would otherwise fail. It prints
the directory it wrote and exits 0.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directory", metavar="DIR", help="where to write the checkpoint")
    parser.add_argument("--arch", choices=["qwen3", "gemma3"], default="qwen3")
    args = parser.parse_args(argv)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tests.engine_helpers import write_tiny_engine_checkpoint

    path = pathlib.Path(args.directory)
    path.mkdir(parents=True, exist_ok=True)
    write_tiny_engine_checkpoint(path, arch=args.arch)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
