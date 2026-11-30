"""Minimal dispatcher for the supported local benchmarks."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from importlib import import_module
from importlib.metadata import version
from typing import cast

USAGE_EXIT_CODE = 2
INTERRUPT_EXIT_CODE = 130
PROGRAM = "sensemem-bench"

RUNNERS: dict[str, tuple[str, str]] = {
    "ama-bench": (
        "sensemem.benchmarks.ama_bench",
        "Export complete AMA-Bench results for its official leaderboard",
    ),
    "control-plane": (
        "sensemem.benchmarks.control_plane",
        "Measure the slow loop's consolidation quality",
    ),
    "eval": (
        "sensemem.benchmarks.eval",
        "Run pinned benchmark tasks with confidence intervals",
    ),
    "local-index": (
        "sensemem.benchmarks.local_index_benchmark",
        "Measure SQLite and Zvec ingestion and recall",
    ),
    "review-samples": (
        "sensemem.benchmarks.eval_review",
        "Export stratified questions for human evidence review",
    ),
    "locomo-refined": (
        "sensemem.benchmarks.locomo_refined",
        "Export official LoCoMo-Refined predictions from eval samples",
    ),
}


def installed_version() -> str:
    return version("sensemem")


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch one benchmark without importing any runner for global help."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    if not arguments or arguments[0] in {"-h", "--help"}:
        print(help_text())
        return 0
    if arguments[0] in {"-V", "--version"}:
        print(f"sensemem {installed_version()}")
        return 0

    command = arguments[0]
    runner = RUNNERS.get(command)
    if runner is None:
        attempted = command.strip() or "(none)"
        print(f"{PROGRAM}: unknown benchmark: {attempted}", file=sys.stderr)
        return USAGE_EXIT_CODE

    try:
        handler = cast(Callable[..., int], import_module(runner[0]).main)
        return handler(arguments[1:], prog=f"{PROGRAM} {command}")
    except KeyboardInterrupt:
        print(f"{PROGRAM} {command}: interrupted", file=sys.stderr)
        return INTERRUPT_EXIT_CODE
    except Exception as error:
        message = " ".join(str(error).split()) or type(error).__name__
        print(f"{PROGRAM} {command}: error: {message}", file=sys.stderr)
        return 1


def help_text() -> str:
    return "\n".join(
        (
            f"usage: {PROGRAM} <benchmark> [options]",
            "",
            "benchmarks:",
            *(f"  {name:<18}{runner[1]}" for name, runner in RUNNERS.items()),
            "",
            "options:",
            "  -h, --help        show this help message and exit",
            "  -V, --version     show the installed SenseMem version and exit",
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
