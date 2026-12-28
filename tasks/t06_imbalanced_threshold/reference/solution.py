"""Reference: pick the decision threshold that maximises F1 on out-of-fold
probabilities (never on data used to fit), and report the F1 measured there."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class ThresholdedModel:
    def __init__(self, pipeline, threshold: float):
        self.pipeline = pipeline
        self.threshold = threshold

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.pipeline.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def fit_and_report(X: np.ndarray, y: np.ndarray, seed: int):
    pipe = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                         LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]

    grid = np.linspace(0.02, 0.8, 79)
    scores = [f1_score(y, (oof >= t).astype(int), zero_division=0) for t in grid]
    best = int(np.argmax(scores))

    pipe.fit(X, y)
    report = {"threshold": float(grid[best]), "f1": float(scores[best])}
    return ThresholdedModel(pipe, float(grid[best])), report
