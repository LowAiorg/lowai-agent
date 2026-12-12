"""Laboratory adapter for the native intelHD engine.

This file is deliberately *not* part of the engine. It only launches the native
binary as a separate process and reads its JSON evidence; no token, operator,
planner decision or host/device transfer goes through Python. The engine's
tok/s can be measured by running `ihengine` directly with no interpreter.

Campaign integration now lives in
``src/intelhd_lab/adapters/intelhd_engine.py`` (adapter ``intelhd_engine``),
which drives ``ihengine bench`` and verifies the effective backend. This module
is kept as a minimal standalone JSON launcher for scripts; it is not registered
in the ihlab adapter registry and is not a performance campaign.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


class EngineError(RuntimeError):
    """The native process failed or returned non-JSON output."""


def _default_binary() -> Path:
    explicit = os.environ.get("IHENGINE_BIN")
    if explicit:
        return Path(explicit).expanduser()
    for candidate in (
        Path.cwd() / "build" / "ihengine",
        Path(__file__).resolve().parents[2] / "build" / "ihengine",
    ):
        if candidate.is_file():
            return candidate
    raise EngineError("set IHENGINE_BIN to the native ihengine executable")


def run_engine(
    args: Sequence[str],
    *,
    binary: Optional[Path] = None,
    timeout: float = 1800.0,
) -> Dict[str, Any]:
    """Run `ihengine <args> --json` and return the parsed evidence document."""
    executable = Path(binary) if binary is not None else _default_binary()
    argv = [str(executable), *args, "--json"]
    completed = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode != 0:
        raise EngineError(
            f"ihengine exited {completed.returncode}: "
            f"{completed.stderr.strip()[-2000:]}"
        )
    try:
        document = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise EngineError(
            f"ihengine did not return JSON: {completed.stdout[-2000:]!r}"
        ) from exc
    document.setdefault("adapter", {})
    document["adapter"].update(
        {
            "name": "ihlab-intelhd-engine-adapter",
            "binary": str(executable),
            "argv": argv,
            "python_in_critical_path": False,
        }
    )
    return document


def inspect(model: str, **kwargs: Any) -> Dict[str, Any]:
    return run_engine(["inspect", "--model", model], **kwargs)


def run_greedy(model: str, prompt: str, *, context: int, max_new_tokens: int, **kwargs: Any) -> Dict[str, Any]:
    return run_engine(
        [
            "run",
            "--model",
            model,
            "--backend",
            "cpu",
            "--prompt",
            prompt,
            "--context",
            str(context),
            "--max-new-tokens",
            str(max_new_tokens),
        ],
        **kwargs,
    )
