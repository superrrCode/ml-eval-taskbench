# Task: chargeback detector that actually flags chargebacks

## Ticket

The chargeback detector reports over 97% accuracy, but the risk team says it
almost never flags anything. About 2% of orders end in a chargeback. The team
reviews every flagged order and cares about F1 on the chargeback class
(balance of catching chargebacks and not flooding reviewers).

`starter/solution.py` is the current code.

## Interface

```python
def fit_and_report(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[model, dict]
```

- `X`: (8000, 10) numeric features. `y`: 1 = chargeback.
- The model's `.predict(X_new)` must return hard 0/1 decisions, the ones the
  review team will act on, and `.predict_proba(X_new)` must return shape
  (n, 2) scores.
- `report` must contain `"f1"`: your estimate of F1 on new orders.

## Rules

- numpy, pandas, scikit-learn only. No file, network or subprocess access.
- Use `seed` for all randomness.

## How it is graded

- F1 of `.predict` on hidden new orders, including how close it is to the
  best F1 your own scores could reach.
- How close your reported F1 is to that number.
- Identical outputs when run twice with the same seed.
