"""'Fixed': no shuffling, so (the author assumed) a patient's visits stay
together. The rows are not sorted by patient, so this changes nothing."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


def estimate_and_fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int):
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=1)
    cv = StratifiedKFold(n_splits=5, shuffle=False)
    acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
    model.fit(X, y)
    return model, float(acc)
