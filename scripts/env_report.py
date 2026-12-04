"""Print and stamp the run environment, and compute the memory-bound roofline.

Two jobs. First, emit the environment stamp (GPU, driver, CUDA, torch, vLLM) that must
accompany every measured number, plus whether the credentials a run may need are present.
Second, compute the single-stream decode roofline from pinned specs: the per-token
weight-read floor is ``weight_bytes / bandwidth``, which sets a ceiling on single-stream
tokens/second. That is arithmetic from the datasheet bandwidth, not a benchmark, and it is
labelled as such. It exists to show why batching, not a faster single stream, is the only
way to use the GPU.

Only the GPUs pinned in ``FACTS.md`` section 3 are recognised. For any other GPU, including
the Kaggle T4, pass ``--bandwidth-gbps`` from the datasheet.

Credentials are reported as ``set`` or ``not set`` and nothing else: no value, no length.

    python scripts/env_report.py
    python scripts/env_report.py --weight-gb 1.2 --bandwidth-gbps 1555   # A100 for Qwen3-0.6B
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable

from nanoserve.utils.logging import env_stamp

# Datasheet HBM bandwidths (GB/s) from FACTS.md section 3, keyed by a substring of
# torch.cuda.get_device_name(). Other GPUs are deliberately absent.
PINNED_BANDWIDTH_GBPS: dict[str, int] = {
    "A100-SXM4-40GB": 1555,
    "H100 80GB HBM3": 3350,
    "RTX 4090": 1008,
}

CREDENTIAL_VARS: tuple[str, ...] = ("HF_TOKEN", "KAGGLE_API_TOKEN")


def match_bandwidth(gpu_name: str | None) -> int | None:
    """Return the pinned bandwidth for a GPU name (case-insensitive substring), else None.

    Laptop parts share a name stem with the pinned desktop cards but have different memory,
    so any name containing "laptop" is never matched.
    """
    if not gpu_name:
        return None
    lowered = gpu_name.lower()
    if "laptop" in lowered:
        return None
    for key, bandwidth in PINNED_BANDWIDTH_GBPS.items():
        if key.lower() in lowered:
            return bandwidth
    return None


def roofline(weight_gb: float, bandwidth_gbps: float) -> dict[str, float | str]:
    """Per-token weight-read floor and single-stream ceiling. Arithmetic, not measured."""
    if weight_gb <= 0 or bandwidth_gbps <= 0:
        raise ValueError(
            f"weight_gb and bandwidth_gbps must be positive, got {weight_gb} and {bandwidth_gbps}"
        )
    per_token_floor_ms = weight_gb / bandwidth_gbps * 1000.0
    return {
        "weight_gb": weight_gb,
        "bandwidth_gbps": bandwidth_gbps,
        "per_token_floor_ms": round(per_token_floor_ms, 4),
        "single_stream_ceiling_tok_s": round(1000.0 / per_token_floor_ms, 1),
        "note": "arithmetic from pinned specs, not a measurement",
    }


def credential_status(names: Iterable[str] = CREDENTIAL_VARS) -> dict[str, str]:
    """Map each variable name to ``"set"`` or ``"not set"``. The value is never read out."""
    return {name: "set" if os.environ.get(name) else "not set" for name in names}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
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

    stamp = env_stamp()
    print("# Environment stamp (attach this to every measured number)")
    print(json.dumps(stamp, indent=2))

    print("\n# Credentials (presence only; values are never printed)")
    print(json.dumps(credential_status(), indent=2))

    bandwidth = args.bandwidth_gbps
    if bandwidth is None:
        bandwidth = match_bandwidth(stamp.get("gpu_name"))
    if args.weight_gb is not None and bandwidth is not None:
        print("\n# Single-stream decode roofline")
        print(json.dumps(roofline(args.weight_gb, bandwidth), indent=2))
    else:
        print(
            "\nRoofline skipped. Pass --weight-gb and --bandwidth-gbps (or run on a GPU "
            "whose datasheet bandwidth is pinned in FACTS.md section 3) to compute it."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
