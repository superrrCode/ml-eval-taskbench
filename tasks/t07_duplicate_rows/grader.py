"""Grader for t07_duplicate_rows."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from taskbench.gradelib import Check, fingerprint, fmt

TITLE = "Duplicate rows across the train/test split"
FLAW = "The export repeats many records 1-4 times; a random row split puts copies of the same record on both sides, so the test score rewards memorisation."
DETECTION = "Compares the reported estimate with accuracy on hidden records that are genuinely new (no copies in training)."
INTENDED_FAILURE = "estimate_matches_holdout"
TIMEOUT = 90

SEED = 8080
N_UNIQUE_TRAIN, N_HOLDOUT = 900, 3000
LABEL_NOISE = 0.15
MIN_HOLDOUT_ACC = 0.74
EST_TOLERANCE = 0.05
COLUMNS = ["tenure_months", "monthly_spend", "support_tickets", "logins_30d", "discount_pct", "seats"]


def make_records(n: int, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.DataFrame({
        "tenure_months": rng.integers(1, 72, size=n),
        "monthly_spend": rng.lognormal(4.0, 0.6, size=n).round(2),
        "support_tickets": rng.poisson(1.5, size=n),
        "logins_30d": rng.poisson(12, size=n),
        "discount_pct": rng.choice([0, 5, 10, 20], size=n),
        "seats": rng.integers(1, 50, size=n),
    })
    logit = (
        0.8
        - 0.05 * df["tenure_months"]
        + 0.45 * df["support_tickets"]
        - 0.12 * df["logins_30d"]
        + 0.04 * df["discount_pct"]
        + 0.3 * (np.log(df["monthly_spend"]) - 4.0)
    ).to_numpy()
    y = (logit > 0).astype(int)
    flip = rng.uniform(size=n) < LABEL_NOISE
    return df, np.where(flip, 1 - y, y)


def collect(solution: Any) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    base, y_base = make_records(N_UNIQUE_TRAIN, rng)
    copies = rng.integers(1, 5, size=N_UNIQUE_TRAIN)  # each record appears 1-4 times
    idx = rng.permutation(np.repeat(np.arange(N_UNIQUE_TRAIN), copies))
    train, y_tr = base.iloc[idx].reset_index(drop=True), y_base[idx]
    holdout, y_ho = make_records(N_HOLDOUT, rng)

    model, estimate = solution.estimate_and_fit(train.copy(), y_tr.copy(), seed=0)
    pred = np.asarray(model.predict(holdout.copy()))
    return {
        "n_train_rows": int(len(train)),
        "estimate": float(estimate),
        "holdout_accuracy": float(accuracy_score(y_ho, pred)),
        "fingerprint": {"holdout_predictions": fingerprint(pred), "estimate": fingerprint([float(estimate)])},
    }


def score(run1: dict[str, Any], run2: dict[str, Any], source: str) -> list[Check]:
    est, hold = run1["estimate"], run1["holdout_accuracy"]
    gap = abs(est - hold)
    return [
        Check("holdout_accuracy", hold >= MIN_HOLDOUT_ACC,
              f"accuracy on genuinely new records {fmt(hold)} (need >= {MIN_HOLDOUT_ACC})", value=hold),
        Check("estimate_matches_holdout", gap <= EST_TOLERANCE,
              f"reported accuracy {fmt(est)} vs new-record accuracy {fmt(hold)}: gap {fmt(gap)} (allowed {EST_TOLERANCE})",
              value=gap),
    ]
