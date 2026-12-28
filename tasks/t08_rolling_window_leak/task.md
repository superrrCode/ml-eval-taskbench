# Task: next-day demand forecast without look-ahead

## Ticket

A code review of the warehouse forecast flagged that the backtest may use
information that is not available when the forecast is actually made. In
production it runs each night to forecast tomorrow's demand, using demand
recorded up to and including today. Make the features honest and keep the
forecast clearly better than the naive "same day last week" forecast.

`starter/solution.py` is the current code.

## Data

`df` has one row per day, sorted by date: `date` (datetime64), `promo`
(0/1, promotions are planned weeks ahead so tomorrow's value is known), and
`demand` (units shipped that day).

## Interface

```python
def make_features(df: pd.DataFrame) -> pd.DataFrame
def fit(X: pd.DataFrame, y: np.ndarray, seed: int) -> model   # model.predict(X)
```

`make_features` returns one row of numeric features per input row (same
order). The features for day t are used to predict `demand` on day t, so they
may only use what is known on the evening of day t-1. Early rows may be NaN;
the grader drops rows with missing values from training.

## Rules

- numpy, pandas, scikit-learn only. No file, network or subprocess access.
- Use `seed` for all randomness.

## How it is graded

- Forecast error on the final 120 days, compared with a seasonal-naive
  forecast.
- Checks that features for any day do not depend on that day's demand or
  anything after it.
- Identical outputs when run twice with the same seed.
