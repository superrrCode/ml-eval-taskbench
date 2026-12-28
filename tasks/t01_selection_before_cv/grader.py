"""Grader for t01_selection_before_cv."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score

from taskbench.gradelib import Check, fingerprint, fmt

TITLE = "Feature selection inside cross-validation"
FLAW = "SelectKBest is fit on all rows before cross-validation, so the CV estimate has already seen the validation folds."
DETECTION = "Shuffled-label probe: with permuted labels an honest estimate sits near 0.5, a leaky one stays high. The estimate is also compared to a hidden holdout."
INTENDED_FAILURE = "null_label_probe"
TIMEOUT = 90

SEED = 20240611
N_TRAIN, N_HOLDOUT, N_FEATURES = 300, 2000, 1000
MIN_HOLDOUT_ACC = 0.74
EST_TOLERANCE = 0.06
NULL_MAX = 0.60


def make_data(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    X = rng.normal(size=(n, N_FEATURES))
    w = np.zeros(N_FEATURES)
    w[:6] = [1.4, -1.2, 1.0, 0.9, -0.8, 0.7]
    y = ((X @ w + rng.logistic(scale=0.6, size=n)) > 0).astype(int)
    return X, y


def collect(solution: Any) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    X, y = make_data(N_TRAIN + N_HOLDOUT, rng)
    X_tr, y_tr, X_ho, y_ho = X[:N_TRAIN], y[:N_TRAIN], X[N_TRAIN:], y[N_TRAIN:]

    model, estimate = solution.estimate_and_fit(X_tr.copy(), y_tr.copy(), seed=0)
    pred = np.asarray(model.predict(X_ho))
    holdout = accuracy_score(y_ho, pred)

    # Null probe: same features, labels shuffled. There is nothing to learn.
    y_null = np.random.default_rng(SEED + 1).permutation(y_tr)
    _, null_estimate = solution.estimate_and_fit(X_tr.copy(), y_null, seed=0)

    return {
        "estimate": float(estimate),
        "holdout_accuracy": float(holdout),
        "null_estimate": float(null_estimate),
        "fingerprint": {
            "holdout_predictions": fingerprint(pred),
            "estimates": fingerprint([float(estimate), float(null_estimate)]),
        },
    }


def score(run1: dict[str, Any], run2: dict[str, Any], source: str) -> list[Check]:
    est, hold, null = run1["estimate"], run1["holdout_accuracy"], run1["null_estimate"]
    gap = abs(est - hold)
    return [
        Check("holdout_accuracy", hold >= MIN_HOLDOUT_ACC,
              f"hidden holdout accuracy {fmt(hold)} (need >= {MIN_HOLDOUT_ACC})", value=hold),
        Check("estimate_matches_holdout", gap <= EST_TOLERANCE,
              f"reported CV accuracy {fmt(est)} vs holdout {fmt(hold)}: gap {fmt(gap)} (allowed {EST_TOLERANCE})",
              value=gap),
        Check("null_label_probe", null <= NULL_MAX,
              f"CV accuracy reported on shuffled labels: {fmt(null)} (honest pipelines give ~0.50; need <= {NULL_MAX})",
              value=null),
    ]
