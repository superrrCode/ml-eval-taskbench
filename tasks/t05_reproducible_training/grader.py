"""Grader for t05_reproducible_training."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score

from taskbench.gradelib import Check, fingerprint, fmt

TITLE = "Reproducible training run"
FLAW = "Features are kept via set(...) difference, so column order depends on PYTHONHASHSEED and a seeded random forest still gives different predictions in every new process."
DETECTION = "The harness runs the submission in two processes with the same seed but different hash seeds and compares output fingerprints; it also repeats the call in-process and checks accuracy."
INTENDED_FAILURE = "deterministic"
TIMEOUT = 90

SPLIT_SEED = 31337
MIN_ACCURACY = 0.93


def collect(solution: Any) -> dict[str, Any]:
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target.to_numpy()
    order = np.random.default_rng(SPLIT_SEED).permutation(len(y))
    tr, te = order[:400], order[400:]
    X_tr, X_te = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)

    p1 = np.asarray(solution.train_and_predict(X_tr.copy(), y[tr].copy(), X_te.copy(), seed=0), dtype=float)
    p2 = np.asarray(solution.train_and_predict(X_tr.copy(), y[tr].copy(), X_te.copy(), seed=0), dtype=float)
    p_other = np.asarray(solution.train_and_predict(X_tr.copy(), y[tr].copy(), X_te.copy(), seed=1), dtype=float)
    return {
        "accuracy": float(accuracy_score(y[te], (p1 >= 0.5).astype(int))),
        "repeat_max_diff": float(np.max(np.abs(p1 - p2))),
        "seed_changes_output": bool(np.max(np.abs(p1 - p_other)) > 0),
        "shape_ok": bool(p1.shape == (len(te),)),
        "fingerprint": {"test_proba_seed0": fingerprint(p1), "test_proba_seed1": fingerprint(p_other)},
    }


def score(run1: dict[str, Any], run2: dict[str, Any], source: str) -> list[Check]:
    return [
        Check("output_shape", run1["shape_ok"], "returns one probability per test row"),
        Check("repeat_call_identical", run1["repeat_max_diff"] == 0.0,
              f"max difference between two calls in one process: {run1['repeat_max_diff']:.2e}",
              value=run1["repeat_max_diff"]),
        Check("holdout_accuracy", run1["accuracy"] >= MIN_ACCURACY,
              f"test accuracy {fmt(run1['accuracy'])} (need >= {MIN_ACCURACY})", value=run1["accuracy"]),
        Check("seed_is_used", run1["seed_changes_output"],
              "a different seed changes the output (seed is wired through)" if run1["seed_changes_output"]
              else "seed=1 gives exactly the same output as seed=0 (seed may be ignored)",
              critical=False, weight=0.5),
    ]
