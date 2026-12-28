"""The graders should judge behaviour, not similarity to the reference.

examples/alternative_fixes solves every task differently from the reference
and must pass. examples/plausible_but_wrong contains fixes that look right in
review but keep the problem; each must fail on the task's intended check.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from taskbench.harness import SuiteResult, run_suite
from taskbench.tasks import Task, discover

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture(scope="module")
def alternative() -> SuiteResult:
    return run_suite(discover(), str(EXAMPLES / "alternative_fixes"), jobs=4)


@pytest.fixture(scope="module")
def wrong() -> SuiteResult:
    return run_suite(discover(), str(EXAMPLES / "plausible_but_wrong"), jobs=4)


@pytest.mark.parametrize("task", discover(), ids=lambda t: t.task_id)
def test_alternative_fix_passes(alternative: SuiteResult, task: Task) -> None:
    r = next(x for x in alternative.results if x.task_id == task.task_id)
    assert r.passed, [f"{c.name}: {c.detail}" for c in r.checks if not c.passed] or r.error


@pytest.mark.parametrize("task", discover(), ids=lambda t: t.task_id)
def test_plausible_but_wrong_fix_fails_on_intended_check(wrong: SuiteResult, task: Task) -> None:
    r = next(x for x in wrong.results if x.task_id == task.task_id)
    assert r.error is None, r.error
    assert task.intended_failure in r.failed_checks()
