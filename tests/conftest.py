from __future__ import annotations

import pytest

from taskbench.harness import SuiteResult, run_suite
from taskbench.tasks import Task, discover


@pytest.fixture(scope="session")
def tasks() -> list[Task]:
    return discover()


@pytest.fixture(scope="session")
def reference_suite(tasks: list[Task]) -> SuiteResult:
    return run_suite(tasks, "reference", jobs=4)


@pytest.fixture(scope="session")
def starter_suite(tasks: list[Task]) -> SuiteResult:
    return run_suite(tasks, "starter", jobs=4)
