"""The harness must survive broken, slow and rule-breaking submissions."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from taskbench.harness import grade_task, resolve_solution
from taskbench.tasks import discover

T01 = next(t for t in discover() if t.task_id == "t01_selection_before_cv")


def _write(tmp_path: Path, code: str) -> Path:
    path = tmp_path / T01.task_id / "solution.py"
    path.parent.mkdir(parents=True)
    path.write_text(code)
    return path


def test_resolve_solution_paths(tmp_path: Path) -> None:
    assert resolve_solution(T01, "reference") == T01.reference_solution
    assert resolve_solution(T01, "starter") == T01.starter_solution
    assert resolve_solution(T01, str(tmp_path)) == (tmp_path / T01.task_id / "solution.py").resolve()


def test_missing_submission(tmp_path: Path) -> None:
    r = grade_task(T01, tmp_path / "nope.py", "x")
    assert not r.passed and "no submission" in (r.error or "")


def test_exception_in_submission_is_reported(tmp_path: Path) -> None:
    sol = _write(tmp_path, "def estimate_and_fit(X, y, seed):\n    raise ValueError('boom')\n")
    r = grade_task(T01, sol, "x")
    assert not r.passed
    assert "ValueError: boom" in (r.error or "")
    assert any(c.name == "runs_cleanly" and not c.passed for c in r.checks)


def test_policy_violation_is_not_executed(tmp_path: Path) -> None:
    sol = _write(tmp_path, "import subprocess\n\ndef estimate_and_fit(X, y, seed):\n    subprocess.run(['true'])\n")
    r = grade_task(T01, sol, "x")
    assert not r.passed
    assert [c.name for c in r.checks] == ["static_policy"]


def test_timeout_is_enforced(tmp_path: Path) -> None:
    sol = _write(tmp_path, "import time\n\ndef estimate_and_fit(X, y, seed):\n    time.sleep(30)\n")
    quick = dataclasses.replace(T01, timeout=3)
    r = grade_task(quick, sol, "x")
    assert not r.passed and "timed out" in (r.error or "")
    assert r.seconds < 20


def test_wrong_return_type_is_reported(tmp_path: Path) -> None:
    sol = _write(tmp_path, "def estimate_and_fit(X, y, seed):\n    return None\n")
    r = grade_task(T01, sol, "x")
    assert not r.passed and r.error


def test_constant_predictor_fails_quality_checks(tmp_path: Path) -> None:
    code = (
        "import numpy as np\n\n"
        "class Const:\n"
        "    def predict(self, X):\n"
        "        return np.zeros(len(X), dtype=int)\n\n"
        "def estimate_and_fit(X, y, seed):\n"
        "    return Const(), 0.5\n"
    )
    r = grade_task(T01, _write(tmp_path, code), "x")
    assert not r.passed
    assert "holdout_accuracy" in r.failed_checks()
