"""Alternative fix: collapse duplicates first, then cross-validate on unique records."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


def estimate_and_fit(df: pd.DataFrame, y: np.ndarray, seed: int):
    data = df.assign(_y=y).drop_duplicates()
    X, target = data.drop(columns="_y"), data["_y"].to_numpy()
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=1)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    acc = cross_val_score(model, X, target, cv=cv, scoring="accuracy").mean()
    model.fit(X, target)
    return model, float(acc)
