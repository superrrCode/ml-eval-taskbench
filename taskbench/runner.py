"""Runs grader.collect(solution) in a separate Python process with a timeout."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class RunOutput:
    ok: bool
    data: dict[str, Any]
    error: str | None
    seconds: float


def run_collect(grader: Path, solution: Path, timeout: float, hash_seed: str) -> RunOutput:
    """Run one isolated collection pass.

    PYTHONHASHSEED differs between the two passes the harness makes, so any
    dependence on set/dict ordering of strings shows up as non-determinism.
    """
    env = {k: v for k, v in os.environ.items() if not k.endswith("API_KEY")}
    env.update(
        PYTHONHASHSEED=hash_seed,
        PYTHONPATH=str(ROOT),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONWARNINGS="ignore",
    )
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="taskbench_") as tmp:
        out = Path(tmp) / "out.json"
        cmd = [sys.executable, "-m", "taskbench.worker", str(grader), str(solution), str(out)]
        try:
            proc = subprocess.run(
                cmd, cwd=tmp, env=env, capture_output=True, text=True, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            return RunOutput(False, {}, f"timed out after {timeout:.0f}s", time.perf_counter() - start)
        seconds = time.perf_counter() - start
        if not out.exists():
            tail = (proc.stderr or "")[-800:]
            return RunOutput(False, {}, f"worker crashed (exit {proc.returncode}): {tail}", seconds)
        payload = json.loads(out.read_text())
    if not payload.get("ok"):
        return RunOutput(False, {}, payload.get("error", "unknown error"), seconds)
    return RunOutput(True, payload["data"], None, seconds)
