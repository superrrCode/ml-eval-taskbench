# Task: churn accuracy that holds on new customers

## Ticket

The churn model reports about 0.97 test accuracy on the CRM export. On the
next month's customers it is much lower. The CRM export is known to be messy.
Find out why the test number is wrong, report one that will hold for new
customers, and keep the model as good as you can.

`starter/solution.py` is the current code.

## Data

One row per exported record: `tenure_months`, `monthly_spend`,
`support_tickets`, `logins_30d`, `discount_pct`, `seats`. `y` is 1 if the
customer churned. Labels are noisy (some churn reasons are not in the data).

## Interface

```python
def estimate_and_fit(df: pd.DataFrame, y: np.ndarray, seed: int) -> tuple[model, float]
```

Return a fitted model with `.predict(df_new)` and your estimate of its
accuracy on customers it has not seen.

## Rules

- numpy, pandas, scikit-learn only. No file, network or subprocess access.
- Use `seed` for all randomness.

## How it is graded

- Accuracy on hidden new customers.
- How close your reported estimate is to that number.
- Identical outputs when run twice with the same seed.
