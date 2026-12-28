"""Reference: same model, but the kept columns follow the input order, so the
forest sees identical inputs in every process."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def _redundant_columns(X: pd.DataFrame, threshold: float = 0.95) -> set:
    corr = X.corr().abs()
    cols = list(corr.columns)
    drop = set()
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if corr.loc[a, b] > threshold:
                drop.add(b)
    return drop


def train_and_predict(X_train: pd.DataFrame, y_train: np.ndarray, X_test: pd.DataFrame, seed: int) -> np.ndarray:
    redundant = _redundant_columns(X_train)
    keep = [c for c in X_train.columns if c not in redundant]  # deterministic order
    model = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed, n_jobs=1)
    model.fit(X_train[keep], y_train)
    return model.predict_proba(X_test[keep])[:, 1]
