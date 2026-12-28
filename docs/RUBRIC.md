# Task design rubric

These are the rules I used to write and accept a task. A task is only worth
keeping if it is hard to get right by pattern-matching, and still has an
answer that a script can check without arguing.

## 1. The flaw

- **One flaw per task.** It should be the kind of mistake that ships in real
  projects: leakage, wrong validation scheme, hidden non-determinism, wrong
  metric or threshold for the business goal.
- **The starter must run cleanly and look reasonable.** No syntax errors, no
  obviously wrong names, no comments pointing at the bug. Several starters
  contain a step that looks like good practice (seeding, feature selection,
  target encoding) and that step is where the problem is.
- **The ticket describes a symptom, not the cause.** "The CV number doesn't
  hold up", "results drift between CI runs". It gives the facts needed to
  reason about the cause (data dictionary, how the model is used in
  production, that rows are unsorted) without naming it.

## 2. The interface

- Each task asks for a small function with a fixed signature, and the grader
  supplies all data. The solution never reads files, so the grader controls
  exactly what it sees, including probe versions of the data.
- When the honesty of an estimate is part of the task, the function returns
  the estimate. That makes "the reported number is wrong" gradable.
- Every function takes a `seed`. Determinism is a requirement on every task,
  not only the reproducibility one.

## 3. Grading principles

**Grade behaviour, not code.** The main checks measure what the submission
does on data it has not seen. Static checks are used only for the sandbox
policy and for soft hints that never fail a task on their own
(`uses_group_splitter` in t03).

**Use more than one angle.** Each task combines some of:

| Check type | What it catches | Used in |
|---|---|---|
| Hidden holdout score floor | A "fix" that breaks the model, or a degenerate answer | all except t08 (uses a baseline) |
| Estimate vs holdout gap | Optimistic validation (grouping, duplicates, leakage) | t01, t03, t04, t06, t07 |
| Shuffled-label probe | Any step that lets labels reach validation folds | t01, t04 |
| Counterfactual probe | Dependence on a column or value that should not matter | t02 (randomise post-outcome column), t08 (change the future) |
| Cross-process determinism | Hidden global state, hash-order dependence, unseeded RNGs | all (from the harness) |
| Relative-to-best metric | Poor decision threshold independent of model strength | t06 |
| Baseline comparison | A forecast that is honest but useless | t08 |

**Thresholds have margin on both sides.** I calibrated every threshold
against the reference, an independent alternative fix and the buggy versions.
The rule I aimed for: correct solutions clear the bar with room to spare, and
buggy ones miss it by a clear margin, not by noise. Where noise made this
hard I increased the holdout size (t03 went from 150 to 400 unseen patients)
rather than loosening the tolerance.

**Be fair to valid alternatives.** `examples/alternative_fixes/` solves each
task in a different way from the reference; all must pass. If a grader
rejects a correct solution, the grader is wrong.

**Fail plausible wrong fixes for the right reason.**
`examples/plausible_but_wrong/` contains the fixes a reviewer might accept at
a glance. Each must fail, and on the task's `INTENDED_FAILURE` check rather
than by accident. The test suite enforces both.

## 4. Reasons, not just scores

Every check returns a sentence with the measured value and the threshold, for
example:

```
reported CV accuracy 0.960 vs unseen-patient accuracy 0.725: gap 0.235 (allowed 0.07)
6/6 probes changed features on or before the cut-off date (e.g. 2023-08-30);
columns using same-day or future demand: rolling_mean_7, rolling_std_7
```

A failing grade should tell the solver (or the person reviewing the model's
attempt) what went wrong without opening the grader.

## 5. Scoring

- Each check has a weight (1.0 by default, 0.5 for hints).
- **Pass/fail**: a task passes only if every critical check passes.
- **Score**: weighted share of checks passed. It shows partial progress, but
  a high score with a FAIL still means the bug is there; the starter for t05
  scores 0.85 and is still wrong.

## 6. Robustness of the harness

- Submissions run in a subprocess with a timeout (90 s by default) and with
  `*_API_KEY` variables removed from the environment.
- Exceptions, `sys.exit`, crashes and wrong return types become a failed
  `runs_cleanly` check with the error message.
- A static check rejects imports of `subprocess`, `socket`, `urllib`,
  `importlib`, `pickle`, the harness itself, and calls such as `open`,
  `exec` and `eval`, before the code runs.
- Graders are deterministic: running the reference twice gives identical
  check values (tested).

## 7. Known weak spots

- t06 relies on `predict_proba` to compute the best achievable F1. A solution
  could return scores that agree with its own decisions to look efficient.
  The `scores_are_graded` check (at least 100 distinct scores, decisions are a
  threshold on the scores) makes that harder, and the F1 floor still applies,
  but it is not airtight.
- Probes only test what they test. The t08 probe catches any use of same-day
  or future demand; it does not catch leakage through a different column.
