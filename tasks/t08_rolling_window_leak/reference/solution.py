"""Reference: every rolling window is computed on demand shifted by one day,
so the features for day t only use demand up to day t-1."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    past = df["demand"].shift(1)  # what is known when forecasting day t
    out = pd.DataFrame(index=df.index)
    out["lag_1"] = past
    out["lag_7"] = df["demand"].shift(7)
    out["rolling_mean_7"] = past.rolling(7).mean()
    out["rolling_std_7"] = past.rolling(7).std()
    out["rolling_mean_28"] = past.rolling(28).mean()
    out["dayofweek"] = df["date"].dt.dayofweek
    out["dayofyear"] = df["date"].dt.dayofyear
    out["promo"] = df["promo"]  # promotions are planned in advance
    return out


def fit(X: pd.DataFrame, y: np.ndarray, seed: int):
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4, random_state=seed)
    return model.fit(X, y)
