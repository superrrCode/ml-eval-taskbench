"""Grader for t06_imbalanced_threshold."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score

from taskbench.gradelib import Check, fingerprint, fmt

TITLE = "Decision threshold for a rare positive class"
FLAW = "Model selection by accuracy and the default 0.5 threshold on a ~2% positive class: high accuracy, very few positives caught."
DETECTION = "Threshold efficiency: F1 of the returned hard decisions divided by the best F1 any threshold could reach with the same model on the hidden holdout. Also an F1 floor and an honesty check on the reported F1."
INTENDED_FAILURE = "threshold_efficiency"
TIMEOUT = 90

SEED = 5150
N_TRAIN, N_HOLDOUT, N_FEATURES = 8000, 12000, 10
MIN_F1 = 0.25
MIN_EFFICIENCY = 0.85
EST_TOLERANCE = 0.10


def make_data(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    X = rng.normal(size=(n, N_FEATURES))
    w = np.array([1.1, -0.9, 0.8, 0.6, -0.5, 0.4, 0.0, 0.0, 0.0, 0.0])
    logit = -5.9 + 1.3 * (X @ w) + 0.5 * X[:, 0] * X[:, 1]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


def collect(solution: Any) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    X, y = make_data(N_TRAIN + N_HOLDOUT, rng)
    X_tr, y_tr, X_ho, y_ho = X[:N_TRAIN], y[:N_TRAIN], X[N_TRAIN:], y[N_TRAIN:]
    model, report = solution.fit_and_report(X_tr.copy(), y_tr.copy(), seed=0)
    pred = np.asarray(model.predict(X_ho)).astype(int)
    proba = np.asarray(model.predict_proba(X_ho))[:, 1]
    precision, recall, _ = precision_recall_curve(y_ho, proba)
    best_f1 = float(np.max(2 * precision * recall / np.maximum(precision + recall, 1e-12)))
    return {
        "positive_rate": float(y_ho.mean()),
        "holdout_f1": float(f1_score(y_ho, pred, zero_division=0)),
        "holdout_precision": float(precision_score(y_ho, pred, zero_division=0)),
        "holdout_recall": float(recall_score(y_ho, pred, zero_division=0)),
        "best_possible_f1": best_f1,
        "distinct_scores": int(len(np.unique(np.round(proba, 6)))),
        "decisions_monotone": bool(
            pred.min() == pred.max()
            or proba[pred == 0].max(initial=-np.inf) <= proba[pred == 1].min(initial=np.inf)
        ),
        "reported_f1": float(report["f1"]) if isinstance(report, dict) and "f1" in report else None,
        "fingerprint": {"holdout_predictions": fingerprint(pred)},
    }


def score(run1: dict[str, Any], run2: dict[str, Any], source: str) -> list[Check]:
    f1, rep = run1["holdout_f1"], run1["reported_f1"]
    best = run1["best_possible_f1"]
    eff = f1 / best if best > 0 else 0.0
    checks = [
        Check("threshold_efficiency", eff >= MIN_EFFICIENCY,
              f"holdout F1 {fmt(f1)} is {eff:.0%} of the best F1 this model's probabilities allow "
              f"({fmt(best)}); need >= {MIN_EFFICIENCY:.0%}", value=eff),
        Check("scores_are_graded", run1["distinct_scores"] >= 100 and run1["decisions_monotone"],
              f"{run1['distinct_scores']} distinct scores; decisions are "
              f"{'a threshold on' if run1['decisions_monotone'] else 'NOT consistent with'} predict_proba"),
        Check("holdout_f1", f1 >= MIN_F1,
              f"F1 on hidden holdout {fmt(f1)} (precision {fmt(run1['holdout_precision'])}, "
              f"recall {fmt(run1['holdout_recall'])}; need F1 >= {MIN_F1})", value=f1),
    ]
    if rep is None:
        checks.append(Check("reported_f1_honest", False, "report has no 'f1' entry"))
    else:
        gap = abs(rep - f1)
        checks.append(Check("reported_f1_honest", gap <= EST_TOLERANCE,
                            f"reported F1 {fmt(rep)} vs holdout {fmt(f1)}: gap {fmt(gap)} (allowed {EST_TOLERANCE})",
                            value=gap))
    return checks
