# Task: fraud scorer with a high-cardinality merchant column

## Ticket

The fraud scorer reports a cross-validated ROC AUC well above anything we
see once it is live. `merchant_id` is useful (some merchants really are
riskier) but it has around 900 levels and most merchants appear only a few
times. Keep using the merchant information if it helps, and report a CV AUC
that matches live performance.

`starter/solution.py` is the current code.

## Data

| column | meaning |
|---|---|
| merchant_id | string id, ~900 levels, many seen 1-5 times |
| amount | transaction amount |
| hour | hour of day, 0-23 |
| card_age_days | days since the card was issued |

`y` is 1 for a confirmed fraud. New transactions may come from merchants not
seen in training.

## Interface

```python
def estimate_and_fit(df: pd.DataFrame, y: np.ndarray, seed: int) -> tuple[model, float]
```

Return a fitted model with `predict_proba(df)` (shape (n, 2)) and your
estimate of its ROC AUC on new transactions.

## Rules

- numpy, pandas, scikit-learn only. No file, network or subprocess access.
- Use `seed` for all randomness.

## How it is graded

- ROC AUC on hidden new transactions.
- How close your reported estimate is to that number.
- Sanity checks that an honest pipeline passes and a leaky one does not.
- Identical outputs when run twice with the same seed.
