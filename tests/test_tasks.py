"""Every task must be solvable, and its starter must fail for the reason it was written to."""

from __future__ import annotations

import pytest

from taskbench.harness import SuiteResult, run_suite
from taskbench.tasks import discover

TASK_IDS = [t.task_id for t in discover()]


def _result(suite: SuiteResult, task_id: str):
    return next(r for r in suite.results if r.task_id == task_id)


def test_task_count_in_range() -> None:
    assert 6 <= len(TASK_IDS) <= 8


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_task_folder_is_complete(task_id: str) -> None:
    task = next(t for t in discover() if t.task_id == task_id)
    for path in (task.path / "task.md", task.starter_solution, task.reference_solution, task.grader_path):
        assert path.exists(), path
    assert task.intended_failure


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_reference_passes(reference_suite: SuiteResult, task_id: str) -> None:
    r = _result(reference_suite, task_id)
    assert r.error is None, r.error
    failed = [f"{c.name}: {c.detail}" for c in r.checks if not c.passed]
    assert r.passed and not failed, failed


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_starter_fails_for_intended_reason(starter_suite: SuiteResult, task_id: str) -> None:
    task = next(t for t in discover() if t.task_id == task_id)
    r = _result(starter_suite, task_id)
    assert r.error is None, f"starter should run cleanly, got: {r.error}"
    assert not r.passed
    intended = next(c for c in r.checks if c.name == task.intended_failure)
    assert intended.critical and not intended.passed, intended.detail


def test_graders_are_deterministic(reference_suite: SuiteResult, tasks) -> None:
    again = run_suite(tasks, "reference", jobs=4)
    for first, second in zip(reference_suite.results, again.results):
        a = [(c.name, c.passed, c.value) for c in first.checks if c.name != "runs_cleanly"]
        b = [(c.name, c.passed, c.value) for c in second.checks if c.name != "runs_cleanly"]
        assert a == b, first.task_id
