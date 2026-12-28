"""Card-fraud scorer. merchant_id has ~900 levels, so it is target-encoded."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

NUMERIC = ["amount", "hour", "card_age_days"]


class FraudModel:
    def __init__(self, merchant_rate: pd.Series, prior: float, seed: int):
        self.merchant_rate = merchant_rate
        self.prior = prior
        self.clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=seed)

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[NUMERIC].copy()
        out["merchant_rate"] = df["merchant_id"].map(self.merchant_rate).fillna(self.prior).to_numpy()
        return out

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "FraudModel":
        self.clf.fit(self.features(df), y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self.features(df))


def estimate_and_fit(df: pd.DataFrame, y: np.ndarray, seed: int):
    prior = float(np.mean(y))
    merchant_rate = pd.Series(y, index=df["merchant_id"]).groupby(level=0).mean()

    model = FraudModel(merchant_rate, prior, seed)
    X = model.features(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_auc = cross_val_score(model.clf, X, y, cv=cv, scoring="roc_auc").mean()

    model.fit(df, y)
    return model, float(cv_auc)
