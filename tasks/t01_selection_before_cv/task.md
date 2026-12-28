# Task: honest accuracy estimate for a wide screening dataset

## Ticket

The pilot model for a gene-expression screening study reported 0.86
cross-validated accuracy. A reviewer flagged that the validation procedure is
biased, so the number cannot go in the report as it is. The team needs an
accuracy estimate they can defend, and a model that still performs well.

`starter/solution.py` is the pilot code. Fix it.

## Interface

Write `solution.py` with:

```python
def estimate_and_fit(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[model, float]
```

- `X`: shape (300, 1000), float. Each column is one probe; most carry no signal.
- `y`: shape (300,), binary labels.
- Return a fitted model with `.predict(X_new)` on raw 1000-column input, and
  your estimate of the model's accuracy on new samples from the same source.
- Use `seed` for every source of randomness.

## Rules

- Allowed libraries: numpy, pandas, scikit-learn.
- No file, network or subprocess access.
- Must finish in well under a minute.

## How it is graded

- Accuracy of your model on a hidden set of new samples.
- How close your reported estimate is to that hidden accuracy.
- Sanity checks that an honest pipeline passes and a leaky one does not.
- Identical outputs when run twice with the same seed.
