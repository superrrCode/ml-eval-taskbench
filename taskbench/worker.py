"""Subprocess entry point: import a grader and a solution, run grader.collect().

Usage: python -m taskbench.worker <grader.py> <solution.py> <out.json>
"""

from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from pathlib import Path
from types import ModuleType

import numpy as np


def load_module(path: str, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _jsonable(obj: object) -> object:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def main(argv: list[str]) -> int:
    grader_path, solution_path, out_path = argv
    try:
        grader = load_module(grader_path, "taskbench_task_grader")
        solution = load_module(solution_path, "solution")
        payload = {"ok": True, "data": grader.collect(solution)}
    except BaseException as exc:  # noqa: BLE001 - we must report anything the submission raises
        payload = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}"[:500],
            "traceback": traceback.format_exc(limit=6)[-3000:],
        }
    Path(out_path).write_text(json.dumps(payload, default=_jsonable))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
