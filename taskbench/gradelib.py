"""Small helpers used inside task graders."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from taskbench.checks import Check

__all__ = ["Check", "fingerprint", "close_enough", "fmt"]


def fingerprint(*arrays: Any, decimals: int = 6) -> str:
    """Stable hash of numeric outputs, rounded so float noise below 1e-6 is ignored."""
    h = hashlib.sha256()
    for a in arrays:
        arr = np.round(np.asarray(a, dtype=float), decimals)
        arr = np.where(arr == 0, 0.0, arr)  # fold -0.0 into 0.0
        h.update(arr.tobytes())
        h.update(b"|")
    return h.hexdigest()[:16]


def close_enough(a: float, b: float, tol: float) -> bool:
    return abs(float(a) - float(b)) <= tol


def fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"
