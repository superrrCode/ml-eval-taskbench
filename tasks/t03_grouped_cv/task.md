# Task: diagnosis model that generalises to new patients

## Ticket

The clinic dashboard classifier was validated at about 0.95 accuracy. On newly
registered patients it is clearly worse than that. The model will only ever be used on patients it was not trained
on. Fix the validation, and the model if needed.

`starter/solution.py` is the current code.

## Data

Each row is one clinic visit (12 lab measurements). Every patient has 8
visits. `groups[i]` is the patient id of row `i`. The diagnosis `y` is fixed
per patient. Rows are not sorted.

## Interface

```python
def estimate_and_fit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int) -> tuple[model, float]
```

Return a fitted model with `.predict(X_new)` and your estimate of its accuracy
on visits from patients it has never seen.

## Rules

- numpy, pandas, scikit-learn only. No file, network or subprocess access.
- Use `seed` for all randomness.

## How it is graded

- Accuracy on visits from a hidden set of new patients.
- How close your reported estimate is to that number.
- Identical outputs when run twice with the same seed.
