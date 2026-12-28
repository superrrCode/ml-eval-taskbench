"""Chargeback detector. About 2% of orders end in a chargeback."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def fit_and_report(X: np.ndarray, y: np.ndarray, seed: int):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    pipe = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                         LogisticRegression(max_iter=2000))
    search = GridSearchCV(pipe, {"logisticregression__l1_ratio": [0.0]}, scoring="accuracy", cv=5)
    search.fit(X_tr, y_tr)
    model = search.best_estimator_
    pred = model.predict(X_te)
    report = {"accuracy": accuracy_score(y_te, pred), "f1": f1_score(y_te, pred, zero_division=0)}
    model.fit(X, y)
    return model, report
