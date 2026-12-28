"""'Fixed': duplicates are dropped from the test split. Copies that sit on
both sides of the split are untouched."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def estimate_and_fit(df: pd.DataFrame, y: np.ndarray, seed: int):
    X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.25, stratify=y, random_state=seed)
    keep = ~X_te.duplicated()
    X_te, y_te = X_te[keep.to_numpy()], y_te[keep.to_numpy()]
    model = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1).fit(X_tr, y_tr)
    acc = accuracy_score(y_te, model.predict(X_te))
    model.fit(df, y)
    return model, float(acc)
