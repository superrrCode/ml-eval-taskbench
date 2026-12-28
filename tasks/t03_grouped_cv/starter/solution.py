"""Visit-level diagnosis classifier for the clinic dashboard."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, cross_val_score


def estimate_and_fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int):
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=1)
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    cv_accuracy = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
    model.fit(X, y)
    return model, float(cv_accuracy)
