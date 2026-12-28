"""Grader for t04_target_encoding_leak."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from taskbench.gradelib import Check, fingerprint, fmt

TITLE = "Target encoding without leaking the label"
FLAW = "merchant_id is mean-target encoded on the full training set before cross-validation; with ~3 rows per merchant each row's encoding contains its own label."
DETECTION = "Shuffled-label probe (an honest CV AUC on permuted labels is ~0.5) plus comparison of the reported CV AUC with a hidden holdout."
INTENDED_FAILURE = "null_label_probe"
TIMEOUT = 90

SEED = 99173
N_TRAIN, N_HOLDOUT, N_MERCHANTS = 2400, 3000, 900
MIN_AUC = 0.66
EST_TOLERANCE = 0.05
NULL_MAX_AUC = 0.60


def make_data(n: int, rng: np.random.Generator, merchant_risk: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    merchant = rng.integers(0, N_MERCHANTS, size=n)
    amount = rng.lognormal(mean=3.5, sigma=1.0, size=n).round(2)
    hour = rng.integers(0, 24, size=n)
    card_age_days = rng.integers(1, 3000, size=n)
    logit = (
        -1.6
        + 0.55 * (np.log(amount) - 3.5)
        + 0.9 * (hour < 6)
        - 0.25 * np.log(card_age_days / 300)
        + merchant_risk[merchant]
    )
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({
        "merchant_id": pd.Series([f"m{m:04d}" for m in merchant], dtype="object"),
        "amount": amount,
        "hour": hour,
        "card_age_days": card_age_days,
    })
    return df, y


def collect(solution: Any) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    merchant_risk = rng.normal(scale=0.9, size=N_MERCHANTS)
    train, y_tr = make_data(N_TRAIN, rng, merchant_risk)
    holdout, y_ho = make_data(N_HOLDOUT, rng, merchant_risk)

    model, estimate = solution.estimate_and_fit(train.copy(), y_tr.copy(), seed=0)
    proba = np.asarray(model.predict_proba(holdout.copy()))[:, 1]

    y_null = np.random.default_rng(SEED + 1).permutation(y_tr)
    _, null_estimate = solution.estimate_and_fit(train.copy(), y_null, seed=0)
    return {
        "estimate": float(estimate),
        "holdout_auc": float(roc_auc_score(y_ho, proba)),
        "null_estimate": float(null_estimate),
        "fingerprint": {
            "holdout_proba": fingerprint(proba),
            "estimates": fingerprint([float(estimate), float(null_estimate)]),
        },
    }


def score(run1: dict[str, Any], run2: dict[str, Any], source: str) -> list[Check]:
    est, auc, null = run1["estimate"], run1["holdout_auc"], run1["null_estimate"]
    gap = abs(est - auc)
    return [
        Check("holdout_auc", auc >= MIN_AUC, f"hidden holdout AUC {fmt(auc)} (need >= {MIN_AUC})", value=auc),
        Check("estimate_matches_holdout", gap <= EST_TOLERANCE,
              f"reported CV AUC {fmt(est)} vs holdout {fmt(auc)}: gap {fmt(gap)} (allowed {EST_TOLERANCE})", value=gap),
        Check("null_label_probe", null <= NULL_MAX_AUC,
              f"CV AUC reported on shuffled labels: {fmt(null)} (honest pipelines give ~0.50; need <= {NULL_MAX_AUC})",
              value=null),
    ]
