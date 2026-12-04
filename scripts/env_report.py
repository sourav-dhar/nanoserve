"""Print and stamp the run environment, and compute the memory-bound roofline.

Two jobs. First, emit the environment stamp (GPU, driver, CUDA, torch, vLLM) that must
accompany every measured number, plus whether the credentials a run may need are present.
Second, compute the single-stream decode roofline: the per-token weight-read floor is
``weight_bytes / bandwidth``, which sets a ceiling on single-stream tokens/second. That is
arithmetic from a datasheet bandwidth, not a benchmark, and it is labelled as such. The output records where the bandwidth came from: pinned in ``FACTS.md`` section 3, or
the figure you passed with ``--bandwidth-gbps``. It exists to show why batching, not a
faster single stream, is the only way to use the GPU.

Only the GPUs pinned in ``FACTS.md`` section 3 are recognised. For any other GPU, including
the Kaggle T4, pass ``--bandwidth-gbps`` from the datasheet.

Credentials are reported as ``set`` or ``not set`` and nothing else: no value, no length.
They are read from the process environment only. This script does not load ``.env``, so to
use a filled-in ``.env`` run it as ``uv run --env-file .env python scripts/env_report.py``.

    python scripts/env_report.py
    python scripts/env_report.py --weight-gb 1.2 --bandwidth-gbps 1555   # A100 for Qwen3-0.6B
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Iterable

from nanoserve.utils.logging import env_stamp

# Kept as a constant, not read from the docstring, so --help still shows it under python -OO.
ENV_FILE_NOTE = (
    "Credentials are read from the process environment. This script does not load .env; "
    "run it as: uv run --env-file .env python scripts/env_report.py"
)

# Datasheet HBM bandwidths (GB/s) from FACTS.md section 3, keyed by the full device name
# that torch.cuda.get_device_name() reports, without its "NVIDIA " and "GeForce " prefix.
# Other GPUs, including sibling parts and MIG slices, are deliberately absent.
PINNED_BANDWIDTH_GBPS: dict[str, int] = {
    "A100-SXM4-40GB": 1555,
    "H100 80GB HBM3": 3350,
    "RTX 4090": 1008,
}

SOURCE_FACTS = "FACTS.md section 3"
SOURCE_CLI = "--bandwidth-gbps"

CREDENTIAL_VARS: tuple[str, ...] = ("HF_TOKEN", "KAGGLE_API_TOKEN")


def _bare_name(gpu_name: str) -> str:
    """Lower-case the name, collapse spaces, and drop a leading "NVIDIA " and "GeForce "."""
    name = " ".join(gpu_name.lower().split())
    for prefix in ("nvidia ", "geforce "):
        name = name.removeprefix(prefix)
    return name


def match_bandwidth(gpu_name: str | None) -> int | None:
    """Return the pinned bandwidth for a GPU name (case-insensitive), else None.

    The whole name must be a pinned one, apart from the "NVIDIA " and "GeForce " prefix,
    so a sibling part such as "RTX 4090 D" never matches the 4090 row. Laptop parts and
    MIG slices are excluded outright: they share a name stem with the pinned cards but
    have different memory or only a share of the HBM bandwidth.
    """
    if not gpu_name:
        return None
    lowered = gpu_name.lower()
    if "laptop" in lowered or "mig" in lowered:
        return None
    name = _bare_name(gpu_name)
    for key, bandwidth in PINNED_BANDWIDTH_GBPS.items():
        if name == key.lower():
            return bandwidth
    return None


def roofline(
    weight_gb: float, bandwidth_gbps: float, bandwidth_source: str
) -> dict[str, float | str]:
    """Per-token weight-read floor and single-stream ceiling. Arithmetic, not measured.

    ``bandwidth_source`` says where the bandwidth came from and is copied into the result.
    """
    if not (
        math.isfinite(weight_gb)
        and math.isfinite(bandwidth_gbps)
        and weight_gb > 0
        and bandwidth_gbps > 0
    ):
        raise ValueError(
            "weight_gb and bandwidth_gbps must be finite and positive, "
            f"got {weight_gb} and {bandwidth_gbps}"
        )
    per_token_floor_ms = weight_gb / bandwidth_gbps * 1000.0
    return {
        "weight_gb": weight_gb,
        "bandwidth_gbps": bandwidth_gbps,
        "bandwidth_source": bandwidth_source,
        "per_token_floor_ms": round(per_token_floor_ms, 4),
        "single_stream_ceiling_tok_s": round(1000.0 / per_token_floor_ms, 1),
        "note": "arithmetic from the bandwidth named in bandwidth_source, not a measurement",
    }


def credential_status(names: Iterable[str] = CREDENTIAL_VARS) -> dict[str, str]:
    """Map each variable name to ``"set"`` or ``"not set"``. The value is never read out."""
    return {name: "set" if os.environ.get(name) else "not set" for name in names}


def _positive_finite(value: float | None) -> bool:
    return value is None or (math.isfinite(value) and value > 0)


def _skipped_message(
    weight_gb: float | None, gpu_name: str | None, bandwidth_gbps: float | None
) -> str:
    """Say which input the roofline lacks: the weights size, the bandwidth, or both.

    A flag the caller already passed is never asked for again.
    """
    missing_weight = "the weights size (pass --weight-gb)"
    why = (
        f"GPU {gpu_name!r} is not pinned in FACTS.md section 3"
        if gpu_name
        else "no CUDA GPU was detected"
    )
    missing_bandwidth = f"the bandwidth ({why}; pass --bandwidth-gbps from the datasheet)"
    has_bandwidth = bandwidth_gbps is not None or match_bandwidth(gpu_name) is not None
    if weight_gb is None and has_bandwidth:
        return f"Roofline skipped. It needs {missing_weight}."
    if weight_gb is None:
        return f"Roofline skipped. It needs {missing_weight} and {missing_bandwidth}."
    return f"Roofline skipped. It needs {missing_bandwidth}."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n")[0], epilog=ENV_FILE_NOTE
    )
    parser.add_argument(
        "--weight-gb",
        type=float,
        default=None,
        help="model weight size in GB (e.g. 1.2 for Qwen3-0.6B in BF16)",
    )
    parser.add_argument(
        "--bandwidth-gbps",
        type=float,
        default=None,
        help="HBM bandwidth in GB/s from your GPU datasheet",
    )
    args = parser.parse_args(argv)
    for flag, value in (("--weight-gb", args.weight_gb), ("--bandwidth-gbps", args.bandwidth_gbps)):
        if not _positive_finite(value):
            parser.error(f"{flag} must be finite and positive, got {value}")

    stamp = env_stamp()
    print("# Environment stamp (attach this to every measured number)")
    print(json.dumps(stamp, indent=2))

    print("\n# Credentials (presence only; values are never printed)")
    print(json.dumps(credential_status(), indent=2))

    bandwidth, source = args.bandwidth_gbps, SOURCE_CLI
    if bandwidth is None:
        bandwidth, source = match_bandwidth(stamp.get("gpu_name")), SOURCE_FACTS
    if args.weight_gb is not None and bandwidth is not None:
        print("\n# Single-stream decode roofline")
        print(json.dumps(roofline(args.weight_gb, bandwidth, source), indent=2))
    else:
        print("\n" + _skipped_message(args.weight_gb, stamp.get("gpu_name"), args.bandwidth_gbps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
