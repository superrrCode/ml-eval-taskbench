"""Reference: the target encoder is part of the pipeline, so each CV fold
learns encodings from its own training rows only. sklearn's TargetEncoder also
cross-fits internally during fit_transform, so training rows never see their
own label either."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

NUMERIC = ["amount", "hour", "card_age_days"]


def build(seed: int) -> Pipeline:
    encode = ColumnTransformer(
        [
            ("merchant", TargetEncoder(target_type="binary", random_state=seed), ["merchant_id"]),
            ("num", "passthrough", NUMERIC),
        ]
    )
    clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3, random_state=seed)
    return Pipeline([("encode", encode), ("clf", clf)])


def estimate_and_fit(df: pd.DataFrame, y: np.ndarray, seed: int):
    model = build(seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_auc = cross_val_score(model, df, y, cv=cv, scoring="roc_auc").mean()
    model.fit(df, y)
    return model, float(cv_auc)
