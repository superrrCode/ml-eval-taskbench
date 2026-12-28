"""Alternative fix: keep the set logic but sort the result."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def _redundant_columns(X: pd.DataFrame, threshold: float = 0.95) -> set:
    corr = X.corr().abs()
    cols = list(corr.columns)
    return {b for i, a in enumerate(cols) for b in cols[i + 1:] if corr.loc[a, b] > threshold}


def train_and_predict(X_train, y_train, X_test, seed):
    keep = sorted(set(X_train.columns) - _redundant_columns(X_train))
    model = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed, n_jobs=1)
    model.fit(X_train[keep], y_train)
    return model.predict_proba(X_test[keep])[:, 1]
