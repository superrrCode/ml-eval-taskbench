"""Alternative fix: plain logistic regression, threshold picked on a
validation split, F1 reported on a separate untouched test split."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class Thresholded:
    def __init__(self, pipe, t):
        self.pipe, self.t = pipe, t

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)

    def predict(self, X):
        return (self.pipe.predict_proba(X)[:, 1] >= self.t).astype(int)


def _pipe():
    return make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), LogisticRegression(max_iter=2000))


def fit_and_report(X: np.ndarray, y: np.ndarray, seed: int):
    X_fit, X_te, y_fit, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_fit, y_fit, test_size=0.4, stratify=y_fit, random_state=seed)
    p_va = _pipe().fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    grid = np.linspace(0.02, 0.8, 79)
    t = float(grid[int(np.argmax([f1_score(y_va, p_va >= g, zero_division=0) for g in grid]))])
    test_f1 = f1_score(y_te, Thresholded(_pipe().fit(X_fit, y_fit), t).predict(X_te), zero_division=0)
    return Thresholded(_pipe().fit(X, y), t), {"f1": float(test_f1), "threshold": t}
