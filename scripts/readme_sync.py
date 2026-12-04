"""Regenerate the marked sections of README.md from docs/progress.yml and bench/results.

Usage:
    python scripts/readme_sync.py            rewrite README.md in place
    python scripts/readme_sync.py --check    exit 1 if any generated section is stale

A generated section sits between ``<!-- BEGIN:name -->`` and ``<!-- END:name -->``.
The sections are ``progress``, ``results``, and ``stack``.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

REPO = "sourav-dhar/nanoserve"
SECTIONS = ("progress", "results", "stack")
STATUS_LABEL = {
    "done": "✅ done",
    "in_progress": "🚧 in progress",
    "todo": "⏳ todo",
}


class MarkerError(ValueError):
    """A section marker is missing or appears more than once."""


def _marker(kind: str, name: str) -> str:
    return f"<!-- {kind}:{name} -->"


def render_sections(readme: str, sources: dict[str, str]) -> str:
    """Return ``readme`` with each named section replaced by its source text.

    Every marker pair is validated before anything is replaced, so a bad README
    is reported whole instead of being half rewritten.
    """
    spans: dict[str, tuple[int, int]] = {}
    for name in sources:
        begin, end = _marker("BEGIN", name), _marker("END", name)
        for marker in (begin, end):
            count = readme.count(marker)
            if count != 1:
                raise MarkerError(f"marker {marker!r} must appear exactly once, found {count}")
        start = readme.index(begin) + len(begin)
        stop = readme.index(end)
        if stop < start:
            raise MarkerError(f"marker {end!r} comes before {begin!r}")
        spans[name] = (start, stop)

    ordered = sorted(spans.items(), key=lambda item: item[1][0])
    for (prev_name, (_, prev_end)), (name, (start, _)) in pairwise(ordered):
        if start <= prev_end:
            raise MarkerError(
                f"sections {prev_name!r} and {name!r} overlap; "
                "each BEGIN/END pair must be closed before the next one opens"
            )

    out = readme
    for name, (start, stop) in sorted(spans.items(), key=lambda item: -item[1][0]):
        out = out[:start] + "\n" + sources[name].strip("\n") + "\n" + out[stop:]
    return out


def _pr_links(prs: list[int]) -> str:
    if not prs:
        return "—"
    return ", ".join(f"[#{n}](https://github.com/{REPO}/pull/{n})" for n in prs)


def render_progress(progress: dict[str, Any]) -> str:
    blocks: list[str] = []
    for milestone in progress.get("milestones", []):
        lines = [
            f"**{milestone['id']}**",
            "",
            "| Session | Goal | Status | PRs |",
            "|---|---|---|---|",
        ]
        for session in milestone.get("sessions", []):
            status = STATUS_LABEL[session["status"]]
            prs = _pr_links(list(session.get("prs") or []))
            lines.append(f"| {session['id']} | {session['title']} | {status} | {prs} |")
        blocks.append("\n".join(lines))
    if not blocks:
        return "No sessions are listed yet."
    return "\n\n".join(blocks)


def _badge_text(text: str) -> str:
    """Escape text for a shields.io static badge path segment."""
    return quote(text.replace("-", "--").replace("_", "__"), safe="")


def render_stack(progress: dict[str, Any]) -> str:
    badges: list[str] = []
    for item in progress.get("stack", []):
        name = item["name"]
        query = []
        if item.get("logo"):
            query.append(f"logo={item['logo']}")
            query.append(f"logoColor={item.get('logo_color', 'white')}")
        query.append("style=for-the-badge")
        url = f"https://img.shields.io/badge/{_badge_text(name)}-{item['color']}?" + "&".join(query)
        badges.append(f"![{name}]({url})")
    return "\n".join(badges)


def render_results(results_dir: Path) -> str:
    files = sorted(results_dir.glob("*.json")) if results_dir.is_dir() else []
    if not files:
        todo = "measure with the harness"
        source = "`make bench` (arrives with the benchmark harness)"
        rows = [
            "| Engine | Hardware | Throughput (tok/s) | p95 TTFT (ms) | Source |",
            "|---|---|---|---|---|",
            f"| nanoserve | any | {todo} | {todo} | {source} |",
            f"| vLLM | same GPU, same model | {todo} | {todo} | {source} |",
        ]
        return "\n".join(rows)
    # The benchmark session extends this renderer; list what exists until then.
    rows = ["| Result file | Engine | Model |", "|---|---|---|"]
    for path in files:
        data = json.loads(path.read_text())
        rows.append(f"| `{path.name}` | {data.get('engine', '?')} | {data.get('model', '?')} |")
    return "\n".join(rows)


def build_sources(progress: dict[str, Any], results_dir: Path) -> dict[str, str]:
    return {
        "progress": render_progress(progress),
        "results": render_results(results_dir),
        "stack": render_stack(progress),
    }


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync generated README sections.")
    parser.add_argument("--check", action="store_true", help="exit 1 if the README is stale")
    args = parser.parse_args(argv)

    root = root or Path(__file__).resolve().parents[1]
    readme_path = root / "README.md"
    progress = yaml.safe_load((root / "docs" / "progress.yml").read_text()) or {}
    sources = build_sources(progress, root / "bench" / "results")
    current = readme_path.read_text()

    try:
        updated = render_sections(current, sources)
    except MarkerError as err:
        print(f"README marker error: {err}", file=sys.stderr)
        return 2

    if args.check:
        stale = [
            name for name in SECTIONS if render_sections(current, {name: sources[name]}) != current
        ]
        for name in stale:
            print(f"README section '{name}' is out of date", file=sys.stderr)
        return 1 if stale else 0

    if updated != current:
        readme_path.write_text(updated)
        print("README.md updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
