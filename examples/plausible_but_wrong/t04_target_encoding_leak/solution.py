"""'Fixed': encoding is smoothed towards the global rate, which reduces the
leak but the encoding is still computed on all rows before CV."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

NUMERIC = ["amount", "hour", "card_age_days"]
SMOOTHING = 10.0


class FraudModel:
    def __init__(self, enc: pd.Series, prior: float, seed: int):
        self.enc, self.prior = enc, prior
        self.clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, random_state=seed)

    def features(self, df):
        out = df[NUMERIC].copy()
        out["merchant_rate"] = df["merchant_id"].map(self.enc).fillna(self.prior).to_numpy()
        return out

    def fit(self, df, y):
        self.clf.fit(self.features(df), y)
        return self

    def predict_proba(self, df):
        return self.clf.predict_proba(self.features(df))


def estimate_and_fit(df: pd.DataFrame, y: np.ndarray, seed: int):
    prior = float(np.mean(y))
    stats = pd.DataFrame({"m": df["merchant_id"].to_numpy(), "y": y}).groupby("m")["y"].agg(["sum", "count"])
    enc = (stats["sum"] + SMOOTHING * prior) / (stats["count"] + SMOOTHING)
    model = FraudModel(enc, prior, seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    auc = cross_val_score(model.clf, model.features(df), y, cv=cv, scoring="roc_auc").mean()
    model.fit(df, y)
    return model, float(auc)
