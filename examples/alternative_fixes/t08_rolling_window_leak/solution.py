"""Alternative fix: linear model on lagged values and calendar dummies."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    past = df["demand"].shift(1)
    out = pd.DataFrame(index=df.index)
    for k in (1, 2, 7, 14):
        out[f"lag_{k}"] = df["demand"].shift(k)
    out["mean_7"] = past.rolling(7).mean()
    out["promo"] = df["promo"]
    doy = df["date"].dt.dayofyear
    out["season_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["season_cos"] = np.cos(2 * np.pi * doy / 365.25)
    for d in range(1, 7):
        out[f"dow_{d}"] = (df["date"].dt.dayofweek == d).astype(int)
    return out


def fit(X: pd.DataFrame, y: np.ndarray, seed: int):
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, y)
