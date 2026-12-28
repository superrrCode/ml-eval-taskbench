"""Alternative fix: keep the random forest, validate with leave-patients-out folds."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score


def estimate_and_fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int):
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=1)
    acc = cross_val_score(model, X, y, groups=groups, cv=GroupKFold(n_splits=5), scoring="accuracy").mean()
    model.fit(X, y)
    return model, float(acc)
