"""Reference: treat identical rows as one record. Validation folds are grouped
by record so no copy of a validation record is ever in the training fold."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score


def estimate_and_fit(df: pd.DataFrame, y: np.ndarray, seed: int):
    record_id = pd.util.hash_pandas_object(df, index=False).to_numpy()
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=1)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_accuracy = cross_val_score(model, df, y, groups=record_id, cv=cv, scoring="accuracy").mean()
    model.fit(df, y)
    return model, float(cv_accuracy)
