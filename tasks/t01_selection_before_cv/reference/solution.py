"""Reference: selection lives inside the pipeline, so every CV fold refits it."""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_and_fit(X: np.ndarray, y: np.ndarray, seed: int):
    model = make_pipeline(
        SelectKBest(f_classif, k=20),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_accuracy = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
    model.fit(X, y)
    return model, float(cv_accuracy)
