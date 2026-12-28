"""Result types shared by graders, the harness and the report."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Check:
    """One graded property of a submission.

    A task passes only if every critical check passes. Non-critical checks are
    reported (and count toward the score) but never fail the task on their own.
    """

    name: str
    passed: bool
    detail: str
    critical: bool = True
    weight: float = 1.0
    value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskResult:
    task_id: str
    title: str
    solver: str
    checks: list[Check] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0

    @property
    def passed(self) -> bool:
        if self.error is not None:
            return False
        return all(c.passed for c in self.checks if c.critical)

    @property
    def score(self) -> float:
        total = sum(c.weight for c in self.checks)
        if total == 0:
            return 0.0
        return round(sum(c.weight for c in self.checks if c.passed) / total, 4)

    def failed_checks(self) -> list[str]:
        return [c.name for c in self.checks if not c.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "solver": self.solver,
            "passed": self.passed,
            "score": self.score,
            "seconds": round(self.seconds, 2),
            "error": self.error,
            "checks": [c.to_dict() for c in self.checks],
        }
