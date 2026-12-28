# Adding a task

A task is a folder under `tasks/` with a `grader.py`. The harness finds it
automatically; folders are run in name order, so prefix new ones with the
next number (`t09_...`).

```
tasks/t09_my_task/
    task.md                 instructions, exactly what a solver receives
    starter/solution.py     code with the flaw
    reference/solution.py   a correct solution
    grader.py               metadata + collect() + score()
```

## 1. Write the ticket (`task.md`)

Follow the structure of the existing tasks: **Ticket** (the symptom, in the
voice of a teammate), **Data** (columns, shapes, anything about ordering or
timing that matters), **Interface** (exact function signature and return
types), **Rules**, and **How it is graded** (what is measured, not the
thresholds or probe details).

Check that a careful engineer could find the cause from the ticket and the
code alone. If the cause depends on a fact about the data, the ticket has to
state that fact.

## 2. Write the starter and the reference

- The starter should run, look tidy and produce a convincing number.
- The reference should differ from the starter only where the fix needs it,
  with a short comment on why. Keep it readable; it is also documentation.
- Both must use the `seed` argument for every source of randomness and set
  `n_jobs=1` where relevant.

## 3. Write the grader

```python
from taskbench.gradelib import Check, fingerprint, fmt

TITLE = "One line"
FLAW = "What is wrong in the starter, one or two sentences."
DETECTION = "How the grader catches it."
INTENDED_FAILURE = "name_of_the_check_the_starter_must_fail"
TIMEOUT = 90  # seconds per run

def collect(solution) -> dict:
    """Runs in a subprocess. Build data from fixed seeds, call the
    submission, run probes, return JSON-serialisable numbers. Must include
    "fingerprint": {name: fingerprint(array), ...} for the determinism check."""

def score(run1: dict, run2: dict, source: str) -> list[Check]:
    """Runs in the harness process. Turn the numbers into Checks with a
    readable detail string. `source` is the submission's code, for optional
    static hints."""
```

Guidelines:

- Generate data from fixed seeds inside the grader. Keep the holdout separate
  from anything passed to the submission.
- Put every quantity you want to judge into `collect()`'s return value, and
  every judgement into `score()`. That keeps the expensive part in the
  sandboxed process and makes thresholds easy to tune.
- Prefer probes that do not depend on the model: shuffled labels, randomised
  columns, perturbed future values.
- Make the detail string say what was measured, what was expected, and the
  numbers.
- Use `critical=False` only for hints.

## 4. Calibrate

Run the reference, the starter and at least one different correct approach,
and look at the margins:

```bash
python -m taskbench run --solver reference --tasks t09_my_task
python -m taskbench run --solver starter   --tasks t09_my_task
```

Aim for clear gaps on both sides of every threshold. If the honest estimate
is noisy, increase the data size before loosening a tolerance. Check run time;
the whole bench should stay well under two minutes.

## 5. Add the examples and run the tests

- Add `examples/alternative_fixes/t09_my_task/solution.py`: a correct fix
  that takes a different route from the reference.
- Add `examples/plausible_but_wrong/t09_my_task/solution.py`: the fix a
  reviewer might accept that still has the problem.

Then:

```bash
python -m pytest -q
```

The suite checks that the folder is complete, the reference passes, the
starter fails on `INTENDED_FAILURE`, the grader is deterministic, the
alternative passes and the plausible-but-wrong fix fails on
`INTENDED_FAILURE`.

## Checklist

- [ ] Ticket states the symptom and every fact needed to reason about it
- [ ] Starter runs cleanly and has exactly one flaw
- [ ] Reference passes with margin on every check
- [ ] Starter fails on `INTENDED_FAILURE` by a clear margin
- [ ] An alternative correct fix passes
- [ ] A plausible wrong fix fails for the intended reason
- [ ] Every check's detail string includes measured value and threshold
- [ ] Task runs in a few seconds
