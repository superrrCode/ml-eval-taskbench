"""Grader for t02_post_outcome_feature."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from taskbench.gradelib import Check, fingerprint, fmt

TITLE = "Target leakage through a post-outcome column"
FLAW = "recovery_calls is only filled in after a loan defaults, so the model learns the label from it; at decision time it is always 0."
DETECTION = "Scores a hidden holdout built as it looks at application time, then re-scores it with recovery_calls randomised: predictions must not move."
INTENDED_FAILURE = "post_outcome_probe"
TIMEOUT = 90

SEED = 7781
N_TRAIN, N_HOLDOUT = 4000, 3000
MIN_AUC = 0.70
MAX_PROBE_SHIFT = 1e-9


def make_data(n: int, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    income = rng.lognormal(mean=10.8, sigma=0.45, size=n).round(-2)
    loan_amount = (income * rng.uniform(0.1, 0.9, size=n)).round(-2)
    credit_score = np.clip(rng.normal(660, 70, size=n), 300, 850).round()
    term_months = rng.choice([12, 24, 36, 60], size=n, p=[0.15, 0.3, 0.35, 0.2])
    employment_years = rng.exponential(5.0, size=n).round(1)
    prior_late_payments = rng.poisson(0.6, size=n)
    logit = (
        -2.2
        - 0.012 * (credit_score - 660)
        + 2.2 * (loan_amount / income - 0.5)
        + 0.45 * prior_late_payments
        + 0.012 * (term_months - 36)
        - 0.06 * np.minimum(employment_years, 10)
    )
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    # Filled in by the collections team after a loan goes into arrears.
    calls = np.where(y == 1, rng.poisson(3.0, size=n) + 1, rng.binomial(1, 0.03, size=n))
    df = pd.DataFrame({
        "income": income,
        "loan_amount": loan_amount,
        "credit_score": credit_score,
        "term_months": term_months,
        "employment_years": employment_years,
        "prior_late_payments": prior_late_payments,
        "recovery_calls": calls,
    })
    return df, y


def collect(solution: Any) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    df, y = make_data(N_TRAIN + N_HOLDOUT, rng)
    train, y_tr = df.iloc[:N_TRAIN].reset_index(drop=True), y[:N_TRAIN]
    holdout, y_ho = df.iloc[N_TRAIN:].reset_index(drop=True), y[N_TRAIN:]

    # At application time nobody has been called yet.
    at_application = holdout.assign(recovery_calls=0)
    model = solution.fit(train.copy(), y_tr.copy(), seed=0)
    p_app = np.asarray(model.predict_proba(at_application.copy()))[:, 1]

    probe = holdout.assign(recovery_calls=np.random.default_rng(SEED + 1).poisson(2.0, size=len(holdout)))
    p_probe = np.asarray(model.predict_proba(probe.copy()))[:, 1]

    return {
        "holdout_auc": float(roc_auc_score(y_ho, p_app)),
        "probe_max_shift": float(np.max(np.abs(p_app - p_probe))),
        "fingerprint": {"holdout_proba": fingerprint(p_app)},
    }


def score(run1: dict[str, Any], run2: dict[str, Any], source: str) -> list[Check]:
    auc, shift = run1["holdout_auc"], run1["probe_max_shift"]
    return [
        Check("holdout_auc_at_application", auc >= MIN_AUC,
              f"AUC on hidden applications {fmt(auc)} (need >= {MIN_AUC})", value=auc),
        Check("post_outcome_probe", shift <= MAX_PROBE_SHIFT,
              f"max change in predicted risk when recovery_calls is randomised: {shift:.4f} "
              "(must be 0: the column does not exist at decision time)", value=shift),
    ]
