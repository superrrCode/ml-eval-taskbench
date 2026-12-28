"""Reference: folds are split by patient, so validation patients are never seen in training."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_and_fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_accuracy = cross_val_score(model, X, y, groups=groups, cv=cv, scoring="accuracy").mean()
    model.fit(X, y)
    return model, float(cv_accuracy)
