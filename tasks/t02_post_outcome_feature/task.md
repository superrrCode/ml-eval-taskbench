# Task: default-risk model that works at decision time

## Ticket

The v2 default-risk model looked excellent offline (AUC close to 1.0) but its
scores on new applications are poor. It will be used to score loan
applications at the moment they are submitted. Make it fit for that use.

`starter/solution.py` is the v2 code.

## Data dictionary

| column | meaning |
|---|---|
| income | applicant's annual income |
| loan_amount | requested amount |
| credit_score | bureau score pulled at application |
| term_months | 12, 24, 36 or 60 |
| employment_years | years with current employer |
| prior_late_payments | late payments on earlier loans |
| recovery_calls | number of collection calls made on this loan, logged by the collections team |

The label `y` is 1 if the loan defaulted.

## Interface

```python
def fit(df: pd.DataFrame, y: np.ndarray, seed: int) -> model
```

The returned model needs `predict_proba(df)` returning shape (n, 2), where
column 1 is the probability of default. New data has the same columns as `df`.

## Rules

- numpy, pandas, scikit-learn only. No file, network or subprocess access.
- Use `seed` for all randomness.

## How it is graded

- ROC AUC on hidden applications, scored as they look when they are submitted.
- Checks that the model only depends on information available at that moment.
- Identical outputs when run twice with the same seed.
