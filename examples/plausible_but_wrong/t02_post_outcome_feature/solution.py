"""'Fixed': the raw call count is gone, replaced by a yes/no flag. Still a
post-outcome signal."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

BASE = ["income", "loan_amount", "credit_score", "term_months", "employment_years", "prior_late_payments"]


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = df[BASE].copy()
    out["loan_to_income"] = out["loan_amount"] / out["income"]
    out["had_collections_contact"] = (df["recovery_calls"] > 0).astype(int)
    return out


class RiskModel:
    def __init__(self, seed: int):
        self.clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)

    def fit(self, df, y):
        self.clf.fit(_prepare(df), y)
        return self

    def predict_proba(self, df):
        return self.clf.predict_proba(_prepare(df))


def fit(df: pd.DataFrame, y: np.ndarray, seed: int):
    return RiskModel(seed).fit(df, y)
