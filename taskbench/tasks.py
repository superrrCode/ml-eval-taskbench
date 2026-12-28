"""Task discovery. A task is a folder under tasks/ that contains a grader.py."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from taskbench.runner import ROOT

TASKS_DIR = ROOT / "tasks"


@dataclass(frozen=True)
class Task:
    task_id: str
    path: Path
    title: str
    flaw: str
    detection: str
    intended_failure: str
    timeout: float

    @property
    def grader_path(self) -> Path:
        return self.path / "grader.py"

    @property
    def instructions(self) -> str:
        return (self.path / "task.md").read_text()

    @property
    def starter_solution(self) -> Path:
        return self.path / "starter" / "solution.py"

    @property
    def reference_solution(self) -> Path:
        return self.path / "reference" / "solution.py"

    def load_grader(self) -> ModuleType:
        spec = importlib.util.spec_from_file_location(f"grader_{self.task_id}", self.grader_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def _load_meta(folder: Path) -> Task:
    spec = importlib.util.spec_from_file_location(f"meta_{folder.name}", folder / "grader.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return Task(
        task_id=folder.name,
        path=folder,
        title=mod.TITLE,
        flaw=mod.FLAW,
        detection=mod.DETECTION,
        intended_failure=mod.INTENDED_FAILURE,
        timeout=float(getattr(mod, "TIMEOUT", 90)),
    )


def discover(selected: list[str] | None = None) -> list[Task]:
    folders = sorted(p for p in TASKS_DIR.iterdir() if (p / "grader.py").exists())
    tasks = [_load_meta(f) for f in folders]
    if selected:
        wanted = set(selected)
        unknown = wanted - {t.task_id for t in tasks}
        if unknown:
            raise SystemExit(f"unknown task(s): {', '.join(sorted(unknown))}")
        tasks = [t for t in tasks if t.task_id in wanted]
    return tasks
