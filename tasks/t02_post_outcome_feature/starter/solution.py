"""Default-risk model, v2. Trained on the full loan book export."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURES = [
    "income",
    "loan_amount",
    "credit_score",
    "term_months",
    "employment_years",
    "prior_late_payments",
    "recovery_calls",
]


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURES].copy()
    out["loan_to_income"] = out["loan_amount"] / out["income"]
    return out


class RiskModel:
    def __init__(self, seed: int):
        self.clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "RiskModel":
        self.clf.fit(_prepare(df), y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(_prepare(df))


def fit(df: pd.DataFrame, y: np.ndarray, seed: int) -> RiskModel:
    return RiskModel(seed).fit(df, y)
