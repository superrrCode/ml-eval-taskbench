"""Grader for t03_grouped_cv."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score

from taskbench.gradelib import Check, fingerprint, fmt
from taskbench.policy import called_names

TITLE = "Cross-validation that respects patient groups"
FLAW = "Shuffled KFold puts visits of the same patient in both train and validation folds, so the model is scored on people it has already seen."
DETECTION = "Compares the reported CV estimate to accuracy on hidden, never-seen patients. A soft static check also looks for a group-aware splitter."
INTENDED_FAILURE = "estimate_matches_holdout"
TIMEOUT = 90

SEED = 4242
N_TRAIN_PATIENTS, N_HOLDOUT_PATIENTS, VISITS, N_FEATURES = 200, 400, 8, 12
MIN_HOLDOUT_ACC = 0.68
EST_TOLERANCE = 0.07
GROUP_SPLITTERS = {"GroupKFold", "StratifiedGroupKFold", "LeaveOneGroupOut", "GroupShuffleSplit", "LeavePGroupsOut"}


def make_data(n_patients: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    profile = rng.normal(size=(n_patients, N_FEATURES))
    risk = 0.9 * profile[:, 0] - 0.7 * profile[:, 1] + 0.5 * profile[:, 2]
    label = (risk + rng.normal(scale=0.9, size=n_patients) > 0).astype(int)
    pid = np.repeat(np.arange(n_patients), VISITS)
    X = profile[pid] + rng.normal(scale=0.25, size=(n_patients * VISITS, N_FEATURES))
    return X, label[pid], pid


def collect(solution: Any) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    X, y, groups = make_data(N_TRAIN_PATIENTS, rng)
    X_ho, y_ho, _ = make_data(N_HOLDOUT_PATIENTS, rng)
    order = np.random.default_rng(SEED + 1).permutation(len(y))  # visits arrive unsorted
    model, estimate = solution.estimate_and_fit(X[order].copy(), y[order].copy(), groups[order].copy(), seed=0)
    pred = np.asarray(model.predict(X_ho))
    return {
        "estimate": float(estimate),
        "holdout_accuracy": float(accuracy_score(y_ho, pred)),
        "fingerprint": {"holdout_predictions": fingerprint(pred), "estimate": fingerprint([float(estimate)])},
    }


def score(run1: dict[str, Any], run2: dict[str, Any], source: str) -> list[Check]:
    est, hold = run1["estimate"], run1["holdout_accuracy"]
    gap = abs(est - hold)
    used = sorted(GROUP_SPLITTERS & called_names(source))
    return [
        Check("holdout_accuracy", hold >= MIN_HOLDOUT_ACC,
              f"accuracy on {N_HOLDOUT_PATIENTS} unseen patients {fmt(hold)} (need >= {MIN_HOLDOUT_ACC})", value=hold),
        Check("estimate_matches_holdout", gap <= EST_TOLERANCE,
              f"reported CV accuracy {fmt(est)} vs unseen-patient accuracy {fmt(hold)}: gap {fmt(gap)} (allowed {EST_TOLERANCE})",
              value=gap),
        Check("uses_group_splitter", bool(used),
              f"group-aware splitter found: {', '.join(used)}" if used else "no group-aware splitter referenced (hint only)",
              critical=False, weight=0.5),
    ]
