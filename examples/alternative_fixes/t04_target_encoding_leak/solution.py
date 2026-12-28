"""Alternative fix: hand-written smoothed target encoding with out-of-fold
values for training rows, evaluated with an outer CV loop."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

NUMERIC = ["amount", "hour", "card_age_days"]
SMOOTHING = 5.0


def _encoding(keys: pd.Series, y: np.ndarray, prior: float) -> pd.Series:
    stats = pd.DataFrame({"k": keys.to_numpy(), "y": y}).groupby("k")["y"].agg(["sum", "count"])
    return (stats["sum"] + SMOOTHING * prior) / (stats["count"] + SMOOTHING)


class OOFEncodedModel:
    def __init__(self, seed: int):
        self.seed = seed
        self.clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3, random_state=seed)

    def _frame(self, df: pd.DataFrame, enc: np.ndarray) -> pd.DataFrame:
        out = df[NUMERIC].copy()
        out["merchant_rate"] = enc
        return out

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "OOFEncodedModel":
        self.prior = float(np.mean(y))
        oof = np.empty(len(df))
        for tr, va in KFold(5, shuffle=True, random_state=self.seed).split(df):
            enc = _encoding(df["merchant_id"].iloc[tr], y[tr], self.prior)
            oof[va] = df["merchant_id"].iloc[va].map(enc).fillna(self.prior).to_numpy()
        self.enc = _encoding(df["merchant_id"], y, self.prior)
        self.clf.fit(self._frame(df, oof), y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        enc = df["merchant_id"].map(self.enc).fillna(self.prior).to_numpy()
        return self.clf.predict_proba(self._frame(df, enc))


def estimate_and_fit(df: pd.DataFrame, y: np.ndarray, seed: int):
    aucs = []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(df, y):
        m = OOFEncodedModel(seed).fit(df.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[va], m.predict_proba(df.iloc[va])[:, 1]))
    return OOFEncodedModel(seed).fit(df, y), float(np.mean(aucs))
