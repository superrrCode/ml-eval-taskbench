# ML Eval TaskBench

A small benchmark of machine-learning engineering tasks for testing coding
agents (or people). Each task is a short ticket plus some starter code that
contains one realistic, quiet bug: data leakage, wrong validation, a
non-reproducible run, a bad decision threshold. The job is to fix it. A grader
then checks the submission with hidden holdout data and targeted probes, and
explains every pass or fail.

**Result:** the graders reject all 8 buggy starters and all 8 fixes that only look
right, and accept all 8 reference fixes and all 8 alternative correct ones.

Everything runs offline on a laptop in about 10 seconds per solver. No API
key is needed.

[![CI](https://github.com/superrrCode/ml-eval-taskbench/actions/workflows/ci.yml/badge.svg)](https://github.com/superrrCode/ml-eval-taskbench/actions)

![Scorecard chart](docs/scorecard.png)

## Why

Most ML bugs that matter do not raise errors. A pipeline with leakage trains,
validates and reports a great number, and is only found out later on real
data. If you want to know whether a model (or a new hire) can review ML code,
you need tasks where the bug is subtle and the grading is still objective:
not "does the code look right" but "does the reported number survive a
holdout it never saw, and does the pipeline stay honest when the labels are
shuffled". This repo is my attempt at writing a set of tasks like that, with
graders that are strict about the bug and relaxed about how it gets fixed.

## Tasks

| Task | Flaw hidden in the starter | How the grader catches it |
|---|---|---|
| `t01_selection_before_cv` | `SelectKBest` fit on all 300 rows (1000 features) before cross-validation | Shuffled-label probe: honest CV on permuted labels gives ~0.50, the starter reports 0.73 |
| `t02_post_outcome_feature` | `recovery_calls` is logged by collections after a default, i.e. it encodes the label | Holdout scored as it looks at application time; then `recovery_calls` is randomised and predictions must not move |
| `t03_grouped_cv` | Shuffled `KFold` on visit rows, 8 visits per patient | Reported CV accuracy compared with accuracy on 400 unseen patients |
| `t04_target_encoding_leak` | `merchant_id` (900 levels) mean-target encoded on all rows before CV | Shuffled-label probe plus holdout comparison |
| `t05_reproducible_training` | Seeded everywhere, but kept columns come from `set(...)`, so their order depends on `PYTHONHASHSEED` | Submission runs in two processes with different hash seeds; output fingerprints must match |
| `t06_imbalanced_threshold` | ~2.5% positives, model picked by accuracy, default 0.5 threshold | Threshold efficiency: holdout F1 of the hard decisions vs the best F1 the model's own scores allow |
| `t07_duplicate_rows` | Records repeated 1-4 times; random row split puts copies on both sides | Reported accuracy compared with accuracy on genuinely new records |
| `t08_rolling_window_leak` | `rolling(7).mean()` without `shift(1)`: the feature for day t includes day t's demand | Causality probe: change demand from a cut-off date on, rebuild features, rows up to the cut-off must be unchanged |

Every task also gets two checks from the harness: a static policy check
(no file, network, subprocess or harness access) and a determinism check
(same seed, two separate processes, identical outputs).

## Quick start

```bash
pip install -r requirements.txt

python -m taskbench list
python -m taskbench run --solver reference      # the fixed solutions
python -m taskbench run --solver starter        # the buggy originals
python -m taskbench run --solver path/to/dir    # your own: dir/<task_id>/solution.py

python -m taskbench report results/reference.json results/starter.json \
    --html results/scorecard.html --png results/scorecard.png

python -m pytest -q
```

Each `run` writes `results/<solver>.json` and a self-contained
`results/<solver>.html` scorecard.

### Optional: let a hosted model attempt the tasks

```bash
export OPENAI_API_KEY=...        # any OpenAI-compatible endpoint, set OPENAI_BASE_URL to change it
python -m taskbench solve --provider openai --model <model-name> --out submissions/my_model

# or, with the anthropic package installed
export ANTHROPIC_API_KEY=...
python -m taskbench solve --provider anthropic --model <model-name> --out submissions/my_model

python -m taskbench run --solver submissions/my_model
```

The model only receives `task.md` and the starter code, never the grader.
Without a key the command prints a message and exits cleanly.

## Example output

Real output from `python -m taskbench run --solver starter` (Python 3.13, scikit-learn 1.10):

```
solver: starter   tasks: 8   wall time: 8.3s

task                         result score  failed checks
t01_selection_before_cv      FAIL    0.83  null_label_probe
t02_post_outcome_feature     FAIL    0.60  holdout_auc_at_application, post_outcome_probe
t03_grouped_cv               FAIL    0.73  estimate_matches_holdout, uses_group_splitter
t04_target_encoding_leak     FAIL    0.50  holdout_auc, estimate_matches_holdout, null_label_probe
t05_reproducible_training    FAIL    0.85  deterministic
t06_imbalanced_threshold     FAIL    0.71  threshold_efficiency, reported_f1_honest
t07_duplicate_rows           FAIL    0.80  estimate_matches_holdout
t08_rolling_window_leak      FAIL    0.83  causality_probe

passed 0/8   mean score 0.73
```

The reference solutions pass 8/8 (mean score 1.00, 8.5s). Some of the
numbers behind those results:

| Task | Starter | Reference |
|---|---|---|
| t01 CV accuracy on shuffled labels | 0.727 | 0.530 |
| t02 AUC at application time | 0.478 | 0.732 |
| t03 reported CV acc vs unseen patients | 0.960 vs 0.725 | 0.755 vs 0.771 |
| t04 reported CV AUC vs holdout | 0.895 vs 0.622 | 0.653 vs 0.682 |
| t06 holdout F1 / best possible F1 | 0.265 / 0.342 (77%) | 0.339 / 0.342 (99%) |
| t07 reported acc vs new records | 0.973 vs 0.807 | 0.815 vs 0.807 |
| t08 probe violations | 6 of 6 | 0 of 6 |

Two things in there surprised me. In t01 the starter's estimate is only 0.04
above the holdout, so a holdout comparison alone would let it through; the
shuffled-label probe is what catches it. In t08 the leaky starter has a
slightly *better* holdout MAE than the reference (9.1 vs 9.9), so the bug is
invisible in the metric and only the causality probe finds it.

### Checking the graders themselves

A grader that only accepts the reference solution is not useful, and one that
accepts any change is worse. So there are two extra solver sets in
`examples/`:

- `alternative_fixes/`: each task fixed differently from the reference
  (LinearSVC instead of logistic regression, hand-written out-of-fold target
  encoding, `sorted()` instead of list order, a linear forecast model, ...).
  All 8 pass.
- `plausible_but_wrong/`: fixes that look right in code review but keep the
  problem (smoothing the target encoding, binarising the leaky column,
  `shuffle=False` on unsorted rows, setting `PYTHONHASHSEED` inside the
  script, `class_weight="balanced"` with the 0.5 threshold, shifting the
  rolling mean but not the rolling std, ...). All 8 fail, each on the check
  written for that bug.

Both sets are part of the test suite.

## Architecture

```mermaid
flowchart LR
    CLI["python -m taskbench run"] --> H[harness]
    H -->|per task, 2 processes<br/>different PYTHONHASHSEED| W[worker]
    W -->|imports| G["tasks/TASK_ID/grader.py<br/>collect()"]
    W -->|imports| S["submission<br/>solution.py"]
    G -->|hidden data, probes| S
    W -->|JSON measurements| H
    H -->|"grader.score() + policy + determinism"| R[TaskResult]
    R --> J[results JSON]
    R --> HT[HTML scorecard]
    R --> P[PNG chart]
```

- `taskbench/harness.py` grades one task: static policy check, two isolated
  runs, determinism check, then the task's own checks.
- `taskbench/runner.py` and `worker.py` run `grader.collect(solution)` in a
  subprocess with a timeout, so a crash, hang or `sys.exit` in a submission
  is reported instead of killing the run.
- Each grader has two halves: `collect()` runs inside the subprocess and
  returns plain numbers; `score()` runs in the parent and turns them into
  checks with readable reasons.
- `taskbench/report.py` writes JSON, HTML and the chart. `taskbench/llm.py`
  is the optional model solver.

```
taskbench/        harness, runner, worker, policy, report, llm, cli
tasks/<id>/       task.md, starter/solution.py, reference/solution.py, grader.py
examples/         alternative_fixes/, plausible_but_wrong/
tests/            62 tests
docs/             RUBRIC.md, TASK_AUTHORING.md, scorecard, results
```

## What I learned

- Writing the bug is the easy part. Most of the time went into the grader:
  choosing data sizes so the honest estimate is stable enough to use a tight
  tolerance, and so the buggy version fails by a wide margin.
- A single check is rarely enough. Holdout score, honesty of the reported
  estimate and a targeted probe each catch different mistakes.
- Shuffled-label and "change the future" probes are cheap and very
  convincing, because they do not depend on the model at all.
- Determinism has to be tested across processes, not by calling a function
  twice. The t05 bug never shows up inside one notebook session.

## Limitations

- The data is synthetic (plus the scikit-learn breast cancer set). That keeps
  it offline and lets me control the signal, but real datasets are messier.
- The grader code and data seeds live in the repo. The model solver never
  sees them, but a human or an agent with file access could. A real
  evaluation would keep graders outside the agent's workspace.
- The static policy check is a guard-rail, not a sandbox. Submissions run as
  normal Python processes.
- Thresholds were tuned against one scikit-learn version. They have margin,
  but a large library change could move a borderline number.
- Eight tasks is a sample, not coverage. There is nothing yet on deep
  learning training stability, distribution shift or near-duplicate rows.

## License

MIT
