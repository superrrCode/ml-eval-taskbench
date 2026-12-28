"""Grader for t08_rolling_window_leak."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from taskbench.gradelib import Check, fingerprint, fmt

TITLE = "Off-by-one in a rolling time-series feature"
FLAW = "The 7-day rolling mean includes the current day's demand (no shift before rolling), so the feature for day t already contains the target for day t."
DETECTION = "Causality probe: perturb demand on and after a cut-off date, rebuild features, and require every row up to the cut-off to be unchanged. MAE must also beat a seasonal-naive baseline."
INTENDED_FAILURE = "causality_probe"
TIMEOUT = 90

SEED = 2718
N_DAYS, N_HOLDOUT_DAYS, WARMUP_DAYS = 1095, 120, 35
MAX_MAE_RATIO = 0.75  # model MAE must be at most this fraction of seasonal-naive MAE
N_PROBES = 6


def make_series(rng: np.random.Generator) -> pd.DataFrame:
    t = np.arange(N_DAYS)
    dates = pd.date_range("2022-01-01", periods=N_DAYS, freq="D")
    dow_effect = np.array([0, -5, -3, 0, 12, 35, 25])[dates.dayofweek]
    promo = (rng.uniform(size=N_DAYS) < 0.12).astype(int)
    noise = np.zeros(N_DAYS)
    for i in range(1, N_DAYS):
        noise[i] = 0.75 * noise[i - 1] + rng.normal(scale=9)
    demand = 220 + 0.04 * t + 28 * np.sin(2 * np.pi * t / 365.25) + dow_effect + 45 * promo + noise
    return pd.DataFrame({"date": dates, "promo": promo, "demand": demand.round(1)})


def _features(solution: Any, df: pd.DataFrame) -> pd.DataFrame:
    feats = solution.make_features(df.copy())
    if not isinstance(feats, pd.DataFrame) or len(feats) != len(df):
        raise ValueError("make_features must return a DataFrame with one row per input row")
    return feats.reset_index(drop=True).astype(float)


def collect(solution: Any) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    df = make_series(rng)
    feats = _features(solution, df)
    y = df["demand"].to_numpy()

    cut = N_DAYS - N_HOLDOUT_DAYS
    train_rows = np.arange(WARMUP_DAYS, cut)
    train_rows = train_rows[~feats.iloc[train_rows].isna().any(axis=1).to_numpy()]
    hold_rows = np.arange(cut, N_DAYS)
    hold_nan = bool(feats.iloc[hold_rows].isna().any().any())

    model = solution.fit(feats.iloc[train_rows].copy(), y[train_rows].copy(), seed=0)
    pred = np.asarray(model.predict(feats.iloc[hold_rows].fillna(0.0)), dtype=float)
    mae = mean_absolute_error(y[hold_rows], pred)
    naive = mean_absolute_error(y[hold_rows], y[hold_rows - 7])

    # Causality probe: change the future, the past must not move.
    probe_rng = np.random.default_rng(SEED + 1)
    violations = []
    for cut_idx in probe_rng.integers(WARMUP_DAYS, N_DAYS - 1, size=N_PROBES):
        changed = df.copy()
        changed.loc[cut_idx:, "demand"] += probe_rng.normal(scale=300, size=N_DAYS - cut_idx)
        f2 = _features(solution, changed)
        before = feats.iloc[: cut_idx + 1].to_numpy()
        after = f2.iloc[: cut_idx + 1].to_numpy()
        same = np.isclose(before, after, equal_nan=True, rtol=0, atol=1e-9)
        if not same.all():
            bad_cols = [feats.columns[j] for j in np.where(~same.all(axis=0))[0]]
            violations.append({"cut": str(df["date"].iloc[cut_idx].date()), "columns": bad_cols})

    return {
        "mae": float(mae),
        "naive_mae": float(naive),
        "holdout_has_nan": hold_nan,
        "violations": violations,
        "n_features": int(feats.shape[1]),
        "fingerprint": {"holdout_forecast": fingerprint(pred)},
    }


def score(run1: dict[str, Any], run2: dict[str, Any], source: str) -> list[Check]:
    ratio = run1["mae"] / run1["naive_mae"]
    v = run1["violations"]
    if v:
        cols = sorted({c for item in v for c in item["columns"]})
        probe_detail = (f"{len(v)}/{N_PROBES} probes changed features on or before the cut-off date "
                        f"(e.g. {v[0]['cut']}); columns using same-day or future demand: {', '.join(cols)}")
    else:
        probe_detail = f"{N_PROBES}/{N_PROBES} probes: features up to each cut-off unchanged"
    return [
        Check("causality_probe", not v, probe_detail),
        Check("holdout_features_complete", not run1["holdout_has_nan"],
              "no missing feature values in the forecast period" if not run1["holdout_has_nan"]
              else "features contain NaN in the forecast period"),
        Check("beats_seasonal_naive", ratio <= MAX_MAE_RATIO,
              f"MAE {fmt(run1['mae'])} vs seasonal-naive {fmt(run1['naive_mae'])} "
              f"(ratio {ratio:.2f}, need <= {MAX_MAE_RATIO})", value=ratio),
    ]
