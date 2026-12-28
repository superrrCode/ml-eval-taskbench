"""Grades one solver's submissions across tasks."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from taskbench.checks import Check, TaskResult
from taskbench.policy import policy_check
from taskbench.runner import run_collect
from taskbench.tasks import Task

HASH_SEEDS = ("101", "202")


def resolve_solution(task: Task, solver: str) -> Path:
    """'reference' and 'starter' map to the task's own files; anything else is a
    directory laid out as <dir>/<task_id>/solution.py."""
    if solver == "reference":
        return task.reference_solution
    if solver == "starter":
        return task.starter_solution
    return (Path(solver) / task.task_id / "solution.py").resolve()


def _determinism_check(run1: dict[str, Any], run2: dict[str, Any]) -> Check:
    fp1, fp2 = run1.get("fingerprint", {}), run2.get("fingerprint", {})
    if not fp1:
        return Check("deterministic", False, "grader returned no fingerprint")
    differing = sorted(k for k in fp1 if fp1.get(k) != fp2.get(k))
    if differing:
        return Check(
            "deterministic", False,
            "outputs differ between two runs with the same seed "
            f"(different PYTHONHASHSEED): {', '.join(differing)}",
        )
    return Check("deterministic", True, f"{len(fp1)} output fingerprint(s) identical across two processes")


def grade_task(task: Task, solution: Path, solver_name: str) -> TaskResult:
    result = TaskResult(task.task_id, task.title, solver_name)
    start = time.perf_counter()
    try:
        if not solution.exists():
            result.error = f"no submission at {solution}"
            return result
        source = solution.read_text()
        policy = policy_check(source)
        result.checks.append(policy)
        if not policy.passed:
            result.error = "submission rejected by static policy; not executed"
            return result

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(run_collect, task.grader_path, solution, task.timeout, seed)
                for seed in HASH_SEEDS
            ]
            run1, run2 = (f.result() for f in futures)
        for run in (run1, run2):
            if not run.ok:
                result.checks.append(Check("runs_cleanly", False, run.error or "failed"))
                result.error = run.error
                return result
        result.checks.append(Check("runs_cleanly", True, f"two runs, {run1.seconds:.1f}s / {run2.seconds:.1f}s"))
        result.checks.append(_determinism_check(run1.data, run2.data))

        grader = task.load_grader()
        result.checks.extend(grader.score(run1.data, run2.data, source))
    except Exception as exc:  # noqa: BLE001 - a broken grader must not kill the suite
        result.error = f"grading error: {type(exc).__name__}: {exc}"
    finally:
        result.seconds = time.perf_counter() - start
    return result


@dataclass
class SuiteResult:
    solver: str
    results: list[TaskResult]
    started_at: str
    seconds: float
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> int:
        return sum(r.passed for r in self.results)

    @property
    def mean_score(self) -> float:
        if not self.results:
            return 0.0
        return round(sum(r.score for r in self.results) / len(self.results), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "solver": self.solver,
            "started_at": self.started_at,
            "seconds": round(self.seconds, 2),
            "tasks_passed": self.passed,
            "tasks_total": len(self.results),
            "mean_score": self.mean_score,
            "meta": self.meta,
            "results": [r.to_dict() for r in self.results],
        }


def run_suite(tasks: list[Task], solver: str, jobs: int = 4, label: str | None = None) -> SuiteResult:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    name = label or (solver if solver in ("reference", "starter") else Path(solver).name)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        results = list(pool.map(lambda t: grade_task(t, resolve_solution(t, solver), name), tasks))
    return SuiteResult(name, results, started, time.perf_counter() - t0)
