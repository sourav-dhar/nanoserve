"""Structured run logging and the environment stamp.

Every measured number travels with the environment that produced it. ``FACTS.md`` section 6
states the rule: a result without its environment stamp is not reported. ``env_stamp`` makes
the stamp cheap to attach, and it always returns the same keys so that two logs can be
compared field by field.

Importing this module runs ``nanoserve/__init__.py``, which imports the engine and so torch.
What touches an accelerator is ``env_stamp``: it reads ``torch.cuda`` when it is called, and
it never imports ``vllm``; the vLLM version is read from the installed package metadata
instead. ``git_state`` makes no torch call and opens no CUDA context, so a client process can
stamp its own checkout without touching the GPU it is measuring.
"""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ENV_STAMP_KEYS: tuple[str, ...] = (
    "python",
    "platform",
    "nanoserve",
    "torch",
    "transformers",
    "vllm",
    "cuda_available",
    "mps_available",
    "cuda",
    "gpu_name",
    "gpu_memory_gb",
    "gpu_capability",
    "nvidia_driver",
    "chip",
    "git_commit",
    "git_dirty",
)

_LOGGER_NAME = "nanoserve"
_LEVEL_ENV = "NANOSERVE_LOG_LEVEL"
_COMMIT_ENV = "NANOSERVE_GIT_COMMIT"
_COMMAND_TIMEOUT_S = 5


class _NanoserveHandler(logging.StreamHandler):
    """Marks the stderr handler ``get_logger`` attached, so a repeat call can find it."""


def get_logger(name: str = _LOGGER_NAME) -> logging.Logger:
    """Return a logger with one nanoserve stderr handler. A repeat call for a name does nothing.

    The first call attaches the handler, sets the level, and turns propagation off. A handler
    someone else attached earlier is left in place and does not count as ours.

    The level comes from ``NANOSERVE_LOG_LEVEL`` (default ``INFO``, also when it is empty),
    in any letter case.
    ``NOTSET`` and unknown names raise ``ValueError`` before any handler is attached.
    """
    logger = logging.getLogger(name)
    if any(isinstance(handler, _NanoserveHandler) for handler in logger.handlers):
        return logger
    level_name = (os.environ.get(_LEVEL_ENV) or "INFO").strip().upper()
    levels = {n: v for n, v in logging.getLevelNamesMapping().items() if n != "NOTSET"}
    if level_name not in levels:
        raise ValueError(f"{_LEVEL_ENV} is not a log level; expected one of {sorted(levels)}")
    handler = _NanoserveHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(levels[level_name])
    logger.propagate = False
    return logger


def log_json(
    logger: logging.Logger, event: str, *, level: int = logging.INFO, **fields: Any
) -> None:
    """Emit one line made of an event name and a JSON payload.

    When ``level`` is disabled for this logger we return before the JSON encoding, so the
    fields are never serialized for a call that will not be logged. ``level`` is a reserved
    keyword of ``log_json`` and ``log_step``, so it cannot be used as a log field name.
    """
    if not logger.isEnabledFor(level):
        return
    logger.log(level, f"{event} {json.dumps(fields, default=str)}")


def log_step(logger: logging.Logger, **fields: Any) -> None:
    """Log one engine step at DEBUG, so the step loop is silent unless asked for.

    ``level`` is reserved (see ``log_json``) and cannot be used as a field name.
    """
    log_json(logger, "step", level=logging.DEBUG, **fields)


def _run(cmd: list[str]) -> str | None:
    """Run a command and return its stripped stdout, or None when it cannot be read.

    None covers a missing executable, a non-zero exit, a timeout, output that is not valid
    text, and empty output. The lookup goes through ``shutil`` at call time so tests can
    replace it.
    """
    if shutil.which(cmd[0]) is None:
        return None
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=_COMMAND_TIMEOUT_S, check=False
        )
    except (subprocess.TimeoutExpired, OSError, UnicodeDecodeError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def git_state(directory: Path | None = None) -> tuple[str | None, bool | None]:
    """Return ``(commit, dirty)`` for the checkout holding ``directory``.

    It makes no torch call and opens no CUDA context (importing this module still imports
    torch, through ``nanoserve/__init__.py``).

    ``directory`` defaults to the ``nanoserve`` package directory. The commit
    is ``NANOSERVE_GIT_COMMIT`` when that variable is set and not empty (a container or a
    host without ``.git``); then ``dirty`` is ``None``, because the variable says nothing
    about the working tree. Otherwise the commit is ``git rev-parse HEAD`` and ``dirty`` is
    ``True`` when ``git status --porcelain --untracked-files=no`` lists a change to a tracked
    file, ``False`` when it exits 0 with no output, so untracked files (result files) do not
    count. Both parts are ``None`` when git is missing, fails, or times out, and when the
    commit cannot be read (a repository with no commit yet), in which case ``git status`` is
    not run. The dirty check does not go through ``_run``, which would turn the empty output of
    a clean tree into ``None``.
    """
    from_env = os.environ.get(_COMMIT_ENV)
    if from_env:
        return from_env, None
    if directory is None:
        directory = Path(__file__).resolve().parents[1]
    commit = _run(["git", "-C", str(directory), "rev-parse", "HEAD"])
    if commit is None:
        return None, None
    return commit, _git_dirty(directory)


def _git_dirty(directory: Path) -> bool | None:
    if shutil.which("git") is None:
        return None
    cmd = ["git", "-C", str(directory), "status", "--porcelain", "--untracked-files=no"]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=_COMMAND_TIMEOUT_S, check=False
        )
    except (subprocess.TimeoutExpired, OSError, UnicodeDecodeError):
        return None
    if proc.returncode != 0:
        return None
    return bool(proc.stdout.strip())


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def env_stamp() -> dict[str, Any]:
    """Collect the environment fields that accompany every measured number.

    The result has exactly the keys in ``ENV_STAMP_KEYS``. A field we cannot read is
    ``None`` rather than a guess. The CUDA fields (``cuda``, ``gpu_name``, ``gpu_memory_gb``,
    ``gpu_capability``) are filled only when torch reports a CUDA device; ``nvidia_driver`` is
    the exception, read from ``nvidia-smi`` whether or not torch sees a device. ``chip`` is
    filled only on macOS. ``git_commit`` and ``git_dirty`` come from ``git_state``. The only
    environment variable whose value is recorded is ``NANOSERVE_GIT_COMMIT``.

    When torch reports a CUDA device, reading its properties initializes CUDA in the calling
    process. Call this before forking workers only if that is acceptable, because a CUDA
    context does not survive a fork.
    """
    stamp: dict[str, Any] = dict.fromkeys(ENV_STAMP_KEYS)
    stamp["python"] = platform.python_version()
    stamp["platform"] = platform.platform()
    for key in ("nanoserve", "transformers", "vllm"):
        stamp[key] = _package_version(key)

    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        stamp["torch"] = torch.__version__
        stamp["cuda_available"] = bool(torch.cuda.is_available())
        stamp["mps_available"] = bool(torch.backends.mps.is_available())
        if stamp["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            stamp["cuda"] = torch.version.cuda
            stamp["gpu_name"] = torch.cuda.get_device_name(0)
            stamp["gpu_memory_gb"] = round(props.total_memory / 1e9, 2)
            stamp["gpu_capability"] = f"{props.major}.{props.minor}"

    driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    # With several GPUs nvidia-smi prints one line each, and every line is the same host driver.
    stamp["nvidia_driver"] = driver.splitlines()[0].strip() if driver else None
    if platform.system() == "Darwin":
        stamp["chip"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    stamp["git_commit"], stamp["git_dirty"] = git_state()
    return stamp
