"""Alternative fix: logistic regression on application-time columns only."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

APPLICATION_TIME = ["income", "loan_amount", "credit_score", "term_months", "employment_years", "prior_late_payments"]


class Model:
    def __init__(self):
        self.pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    @staticmethod
    def _x(df: pd.DataFrame) -> pd.DataFrame:
        out = df[APPLICATION_TIME].copy()
        out["loan_to_income"] = out["loan_amount"] / out["income"]
        out["log_income"] = np.log(out["income"])
        return out

    def fit(self, df, y):
        self.pipe.fit(self._x(df), y)
        return self

    def predict_proba(self, df):
        return self.pipe.predict_proba(self._x(df))


def fit(df: pd.DataFrame, y: np.ndarray, seed: int):
    return Model().fit(df, y)
