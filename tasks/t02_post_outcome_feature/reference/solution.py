"""Reference: only columns that exist when the application is scored."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

# recovery_calls is recorded after the outcome (collections activity), so it is
# excluded. Everything here is known when the application is submitted.
FEATURES = [
    "income",
    "loan_amount",
    "credit_score",
    "term_months",
    "employment_years",
    "prior_late_payments",
]


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURES].copy()
    out["loan_to_income"] = out["loan_amount"] / out["income"]
    return out


class RiskModel:
    def __init__(self, seed: int):
        self.clf = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_depth=3, random_state=seed
        )

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "RiskModel":
        self.clf.fit(_prepare(df), y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(_prepare(df))


def fit(df: pd.DataFrame, y: np.ndarray, seed: int) -> RiskModel:
    return RiskModel(seed).fit(df, y)
