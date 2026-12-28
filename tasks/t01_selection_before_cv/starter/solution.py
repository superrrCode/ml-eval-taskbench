"""Model for the gene-expression screening study (v1, written for the pilot)."""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_and_fit(X: np.ndarray, y: np.ndarray, seed: int):
    # 1000 probes is too many for 300 samples, keep the 20 most associated ones.
    selector = SelectKBest(f_classif, k=20).fit(X, y)
    X_sel = selector.transform(X)

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_accuracy = cross_val_score(clf, X_sel, y, cv=cv, scoring="accuracy").mean()

    clf.fit(X_sel, y)
    model = make_pipeline(selector, clf)
    return model, float(cv_accuracy)
