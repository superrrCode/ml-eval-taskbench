"""'Fixed': the rolling mean is shifted, but the rolling std was missed."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    demand = df["demand"]
    out = pd.DataFrame(index=df.index)
    out["lag_1"] = demand.shift(1)
    out["lag_7"] = demand.shift(7)
    out["rolling_mean_7"] = demand.shift(1).rolling(7).mean()
    out["rolling_std_7"] = demand.rolling(7).std()
    out["dayofweek"] = df["date"].dt.dayofweek
    out["dayofyear"] = df["date"].dt.dayofyear
    out["promo"] = df["promo"]
    return out


def fit(X, y, seed):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed).fit(X, y)
