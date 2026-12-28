"""'Fixed': class_weight='balanced'. Recall goes up, but the 0.5 cut-off on
re-weighted scores now flags far too many orders."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def fit_and_report(X: np.ndarray, y: np.ndarray, seed: int):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    model = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced"))
    model.fit(X_tr, y_tr)
    report = {"f1": f1_score(y_te, model.predict(X_te))}
    model.fit(X, y)
    return model, report
