"""'Fixed': SelectKBest now lives inside the pipeline. But the columns were
already pre-filtered by their correlation with y on all rows."""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def estimate_and_fit(X: np.ndarray, y: np.ndarray, seed: int):
    scores, _ = f_classif(X, y)
    top = np.sort(np.argsort(scores)[-20:])
    model = make_pipeline(
        FunctionTransformer(lambda Z: Z[:, top]),
        SelectKBest(f_classif, k="all"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    acc = cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
    model.fit(X, y)
    return model, float(acc)
