# Task: make the training run reproducible

## Ticket

The tumour classifier is seeded (`np.random.seed`, `random_state=seed`) and
gives the same numbers when you call it twice in a notebook. But every CI run
and every fresh Python process produces slightly different probabilities, so
our regression tests on model output keep failing. Find out why and fix it
without hurting accuracy.

`starter/solution.py` is the current code.

## Interface

```python
def train_and_predict(X_train: pd.DataFrame, y_train: np.ndarray,
                      X_test: pd.DataFrame, seed: int) -> np.ndarray
```

Return the probability of class 1 for each row of `X_test`, shape (n_test,).
The data is the scikit-learn breast cancer dataset (30 numeric columns).

## Requirements

- Same inputs and same `seed` must give bit-identical output in any new
  Python process.
- `seed` must actually control the randomness.
- numpy, pandas, scikit-learn only. No file, network or subprocess access.

## How it is graded

- Outputs compared across separate processes and repeated calls.
- Test accuracy on a held-out split.
