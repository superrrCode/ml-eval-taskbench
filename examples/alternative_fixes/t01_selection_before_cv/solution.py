"""Alternative fix: fewer features and a linear SVM, still selected inside each fold."""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def estimate_and_fit(X: np.ndarray, y: np.ndarray, seed: int):
    model = make_pipeline(SelectKBest(f_classif, k=10), StandardScaler(), LinearSVC(random_state=seed))
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
    model.fit(X, y)
    return model, float(acc)
