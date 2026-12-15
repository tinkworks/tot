# Evals: metrics per model

The metrics a decision model is judged by, from [#6](https://github.com/tinkworks/tot/issues/6):
precision, recall and F1 at the model's threshold, ROC and precision–recall curves with their area,
calibration (a reliability table and the Brier score), and the cost of the errors at the threshold.
They are reported for one model on one dataset version, for all rows and per slice. The code is
`tot_model::metrics` (`crates/tot-model/src/metrics.rs`); this page is the specification.

Report files and baselines ([#7](https://github.com/tinkworks/tot/issues/7)) are
[below](#report-files-and-baselines); the CI regression gate that compares a report with its
baseline is [#8](https://github.com/tinkworks/tot/issues/8).

## `tot eval`

```
tot eval MODEL DATASET --positive LABEL [--threshold T] [--fp-cost C --fn-cost C]
         [--slice COLUMN]... [--format text|json] [--out FILE]
         [--save | --accept] [--commit SHA]
```

Loads a model file ([model-format.md](model-format.md)) and a dataset, its directory or its
`manifest.json` ([datasets.md](datasets.md)), scores every example and prints the report below.
Each example's `input` is the candidate value and the reserved `meta` keys `name`, `prefix`,
`path` and `surrounding` are its context ([datasets.md](datasets.md#feature-context)); the
features are `tot_model::features` ([features.md](features.md)), scored through a
`StringModel`.

- The model must read tot's string features (`features::fits`): any other is refused, saying why
  (another feature count, another name, no `features` tag). It is pinned to its own id, which the
  report names; the dataset is verified against the id in its manifest.
- `--positive` is required and must be one of the dataset's labels.
- `--threshold` is on the margin scale; without it, the model's `margin_threshold`.
- `--fp-cost` and `--fn-cost` come together or not at all; with them the report has its cost
  section.
- `--slice` takes a `meta` column and can be repeated; the context keys are columns too.
- `--format text` (the default) or `json`, to stdout or to `--out` (written atomically).
- `--save` also writes the report file next to the model and reads it back; `--accept` does that
  and records it as the baseline ([below](#report-files-and-baselines)). `--commit` names the
  commit in the file and goes only with one of them.
- `--threshold`, `--fp-cost` and `--fn-cost` must be finite numbers: `inf`, `-inf` and `NaN` are
  usage errors (JSON has no such number).

A malformed dataset line is refused naming its line; an empty dataset is reported (every rate
`null`, see the degenerate cases below). Errors exit 1, usage errors 2. The output depends only on
the files and the flags. The e2e tests pin the text and JSON reports of a hand-written model over
all the string features on a ten-example dataset, `apps/tot/tests/eval/`, whose metrics are worked
out by hand in the test.

## Input

One `Row` per example:

| Field | Meaning |
| --- | --- |
| `margin` | The model's raw margin (`LoadedModel::margin`, or `Decision::margin`). Must be finite. |
| `label` | The example's label. |
| `meta` | The example's `meta` map, read for slice columns. |

And a `Config`:

| Field | Meaning |
| --- | --- |
| `model`, `dataset` | The model's id and the dataset's version id, written into the report as given. |
| `positive` | The label that counts as positive, chosen by the caller. Every other label is negative. |
| `threshold` | On the margin scale: a row is predicted positive when `margin >= threshold`, as the model decides. Usually the model's `margin_threshold`. |
| `costs` | Optional: what a false positive and a false negative each cost, in any one unit the caller picks (finite, 0 or more). |
| `slices` | The `meta` columns to slice by. Empty by default: only the whole is reported. |

`report` refuses a margin or threshold that is not finite, a cost that is negative or not finite,
and a slice column given twice.

## The metrics

With `TP`, `FP`, `TN`, `FN` the counts at the threshold, `P` the positives and `N` the negatives:

| Metric | Definition | Undefined (`null`) when |
| --- | --- | --- |
| precision | `TP / (TP + FP)` | nothing is predicted positive |
| recall | `TP / P` | there is no positive |
| F1 | `2·TP / (2·TP + FP + FN)` (the harmonic mean of the two, in counts) | `TP + FP + FN = 0`: no positive and nothing predicted positive |
| ROC AUC | below | there is no positive or no negative |
| PR AUC | below | there is no positive |
| Brier | mean of `(p - y)²`, `p = logistic(margin)`, `y` 1 for a positive | there are no rows |
| cost total | `cost_fp·FP + cost_fn·FN` | — (present only when costs are given) |
| cost per example | `total / rows` | there are no rows |

F1 from counts is defined in cases where precision is not: with positives but nothing predicted
positive it is 0.

### Curves, ties and area

The rows are sorted by margin, highest first, and **grouped by equal margin** (`-0.0` and `0.0`
are one margin). Each group is one point on each curve: the threshold at that margin, where every
row of the group and above is predicted positive. A group with both classes moves both
coordinates at once, a diagonal segment, so a positive tied with a negative counts as half a win.
That is the usual definition, and it makes ROC AUC equal to the Mann–Whitney probability that a
random positive outscores a random negative, ties counting one half.

- **ROC** (false-positive rate, true-positive rate) starts at `(0, 0)` with threshold `null` (above every margin) and ends at `(1, 1)`.
  The area is the trapezoids between the points. Twice the area in counts,
  `Σ ΔFP·(TP_before + TP_after)`, is an integer: it is summed exactly and divided by `2·P·N` once.
- **PR** starts at recall 0 with the precision of the first group (threshold `null`); no point at
  precision 1 is invented. The area is the trapezoids between the points,
  `Σ ΔTP·(precision_before + precision_after) / (2·P)`. With every margin equal it is the share of
  positives; with no negative it is 1. PR AUC here is the trapezoidal area, not scikit-learn's
  average precision (`average_precision_score`), and the two can differ.

Degenerate cases, exactly:

| Case | ROC | PR | Others |
| --- | --- | --- | --- |
| No rows | `null`, no points | `null`, no points | every rate `null`; cost total 0, per example `null` |
| No positives | `null`, no points | `null`, no points | recall `null`; precision 0 if anything is predicted positive |
| No negatives | `null`, no points | 1 | — |
| All margins equal, both classes | exactly 0.5 | the share of positives | — |

The JSON keeps every curve point; the text shows only the areas.

## Probabilities

The Brier score and the reliability table need a probability, and a margin is not one. The
margin is read as **log-odds** and converted with the logistic function,
`p = 1 / (1 + e^-margin)`, as the exporters do for a probability threshold
([exporters.md](exporters.md)) (owner's decision on #6). A model whose margin is not log-odds still
gets precision, recall, the curves and the cost, which depend only on the order of the margins;
its Brier score and reliability table say how far its margin is from log-odds.

`e^x` is `tot_model::math::exp`, not the platform's: math libraries differ in the last bit, which
is why the model format computes no probability ([model-format.md](model-format.md#evaluation)).
tot's `exp` is fdlibm's algorithm built from `+`, `-`, `*`, `/` and comparisons only, within 1 ulp
of the exact value, so `p` is the same bits everywhere. Its bits are pinned in the cross-platform
test (`bit_exact.rs`, run on x86, ARM and 32-bit x86), and its values are checked against Python's
`decimal`. `logistic` takes `e^x` only of `x <= 0`, so it cannot overflow, and `logistic(0)` is
exactly 0.5.

### Reliability table

Ten fixed bins of equal width over `[0, 1]`: `[0, 0.1)`, `[0.1, 0.2)`, … `[0.9, 1.0]` (the last one
closed). A row falls in bin `i` when `p` is at or above `i / 10` (computed as `i as f64 / 10.0`, the
value printed as the edge) and below the next edge. Each bin gives its count, the mean `p` and the
share of positives, both `null` when the bin is empty.

## Slices

For each column in `slices`, in the order given, the rows are grouped by `meta[column]`. Rows
without the column form a slice whose value is `null` (text: `missing`), listed first, then the
values by their UTF-8 bytes. Each slice has the full set of metrics over its rows alone, at the same
threshold and costs. The whole (`all`) is always reported.

## Determinism

The same rows give the same report, to the bit, on every run and platform, whatever their order:

- the rows are sorted with a total order (margin descending by `f64::total_cmp` after `-0.0` is
  made `0.0`, then negatives before positives), and every sum runs in that order. Rows that compare
  equal add identical terms, so the input order cannot change a sum;
- the ROC area is summed in integers; counts are integers;
- probabilities use tot's own `exp`;
- JSON numbers are the shortest decimal that reads back to the same `f64`; text uses six decimals.

## The report

`Report::to_json` and `Report::to_text`. The JSON shape is versioned by its `version` field, now
`1`; a change a version-1 reader would misread is a new version. The golden report of the toy model
([explanations.md](explanations.md#the-toy-model)) on ten synthetic rows,
`crates/tot-model/tests/golden/eval/`, pins both outputs byte for byte (`rows.json` in,
`report.json` and `report.txt` out).

```json
{
  "version": 1,
  "model": "sha256:…",
  "dataset": "sha256:…",
  "positive_label": "secret",
  "threshold": 0.0,
  "costs": {"false_positive": 1.0, "false_negative": 10.0},
  "all": {
    "examples": 10, "positives": 4, "negatives": 6,
    "confusion": {"true_positives": 3, "false_positives": 1, "true_negatives": 5, "false_negatives": 1},
    "precision": 0.75, "recall": 0.75, "f1": 0.75,
    "roc": {"auc": 0.8958333333333334, "points": [{"threshold": null, "false_positive_rate": 0.0, "true_positive_rate": 0.0}, …]},
    "pr": {"auc": …, "points": [{"threshold": null, "recall": 0.0, "precision": 1.0}, …]},
    "calibration": {"brier": …, "bins": [{"lower": 0.0, "upper": 0.1, "count": 2, "mean_predicted": …, "observed_rate": 0.0}, …]},
    "cost": {"total": 11.0, "per_example": 1.1}
  },
  "slices": [{"column": "source", "value": null, "metrics": {…}}, …]
}
```

`costs` is `null` and each `cost` is absent when no costs are given.

## Report files and baselines

`tot eval --save` keeps the report in a file next to the model, `--accept` records it as the
baseline: the last report accepted, which the regression gate (#8) compares new reports with. The
code is `tot_model::metrics::file`.

| File | What |
| --- | --- |
| `<model>.eval/` | The model's eval directory: `.eval` appended to the model file's whole name, so a dot in the name is part of it (`models/secret.json` → `models/secret.json.eval/`; `models/v1.2` and `models/v1.3` → `models/v1.2.eval/` and `models/v1.3.eval/`, never one directory for both). |
| `<model>.eval/report.json` | The last report saved (`--save` or `--accept`). |
| `<model>.eval/baseline.json` | The last report accepted (`--accept`): byte for byte the `report.json` written with it. Commit it with the model, so a review sees what an accept changed. |
| `<model>.eval/.lock` | An empty file `tot eval` locks while it writes. Don't commit it: add `*.eval/.lock` to the model repository's `.gitignore`. |

Both are written atomically. After writing `report.json`, `tot eval` reads it back, checks it and
refuses to go on unless it reads back equal to what was written. Stdout is the same as without
`--save`; `wrote` and `accepted` lines go to stderr.

A report with a number that is not finite (a cost total that overflowed, say: `--fp-cost 1e308
--fn-cost 1e308`) is refused before anything is written, so a good `report.json` is never replaced
by one holding `null`s.

Runs on one model take turns. `tot eval` locks `.lock` in the eval directory (an advisory file
lock, released when the process ends, even if it dies) from before it reads the baseline until it
has written the report and, with `--accept`, the baseline. Two runs at once on one model, or one
`--accept` racing a `--save`, therefore neither fail the read-back nor leave a baseline different
from the one the "replaces" note described. The lock holds against other `tot eval` runs, not
against other programs, and a file system without file locks (some network ones) gives no
protection.

### The file

```json
{
  "commit": "0123456789abcdef0123456789abcdef01234567",
  "date": "2025-12-15T12:00:00Z",
  "dirty": false,
  "format": 1,
  "report": {
    "all": {
      "calibration": {…},
      …
    },
    "costs": {…},
    "dataset": "sha256:…",
    "model": "sha256:…",
    "positive_label": "secret",
    "slices": […],
    "threshold": 0.0,
    "version": 1
  }
}
```

| Field | Meaning |
| --- | --- |
| `format` | The file's format, now `1`. A file of another format is refused before anything else is read; a change a format-1 reader would misread is a new format. |
| `date` | When the report was made, UTC, `YYYY-MM-DDTHH:MM:SSZ`: `SOURCE_DATE_EPOCH` (seconds since 1970) when set, else the clock. |
| `commit` | The commit the model was evaluated at: `--commit`, else `git rev-parse HEAD` run with `-C` the model file's directory (a symlinked model's real directory, so its own repository); `null` when neither gives one. A full id, 40 or 64 lowercase hex digits. It names `HEAD`, not uncommitted changes: `dirty` says whether there were any. |
| `dirty` | Whether the model file had changes that `commit` does not contain: `true` when `git status --porcelain`, limited to the model file, prints anything (edited, staged, not yet tracked, or ignored and so never committed), `false` when it prints nothing, `null` when it was not asked: with `--commit` (a named commit says nothing of the working tree), with no commit, or when git can't say. Other files in the repository do not count. A report made with `dirty: true` names a commit that does not contain the model it measured. |
| `report` | [The report](#the-report), the same values `--format json` prints: the model id, the dataset version, the positive label, the threshold, the costs and every metric. |

The report is deterministic ([above](#determinism)); `date`, `commit` and `dirty` are the only fields that
change from run to run, and they sit outside it, so the metrics can be compared, and goldens
pinned, without them. `SOURCE_DATE_EPOCH` and `--commit` make the whole file reproducible.

Git is run with `GIT_DIR`, `GIT_WORK_TREE`, `GIT_INDEX_FILE`, `GIT_CEILING_DIRECTORIES` and the
other variables that change which repository it finds or how it reads it (`GIT_COMMON_DIR`,
`GIT_OBJECT_DIRECTORY`, `GIT_ALTERNATE_OBJECT_DIRECTORIES`, `GIT_NAMESPACE`, `GIT_PREFIX`,
`GIT_DISCOVERY_ACROSS_FILESYSTEM`, `GIT_QUARANTINE_PATH`, `GIT_CONFIG_COUNT` and
`GIT_CONFIG_PARAMETERS`) removed from its environment. Git exports those when it runs a hook or
`rebase --exec`, and an eval run from one (a pre-push gate, say) would otherwise record the commit
of whatever repository the hook is running for. The commit is the one where the model file is:
the repository found from its directory, or none.

The file is laid out for diffs. Every object's keys are sorted (the report inside too, unlike
`--format json`, which keeps the structs' order); each value has its own line (pretty JSON, two
spaces); numbers are the shortest decimal that reads back to the same `f64`, the same on every
platform. Changing one metric changes one line, and a new date, commit or `dirty` flag changes one
line each. The curve points are the exception: the ROC and PR curves are arrays with one object per
distinct margin, and each point takes several lines, so a change in how many points there are (new
data, a different model) adds or removes several lines at once, and a new value of a slice column
adds a slice block. A line diff still lines the unchanged points up.

Reading a file checks the format, then the shape, the report's `version` (`1`), the model and
dataset ids (`sha256:` and 64 lowercase hex), the date and the commit. The date must be a real one:
month 1-12, a day the month has (February 29 only in a leap year), hour 0-23, minute and second
0-59. Unknown fields are ignored; a missing `dirty` or `commit` reads as `null`.

### Baselines

A baseline holds for one model on one dataset version, and for the configuration it was made
with. `ReportFile::check_matches` compares a baseline with a report and returns every field that
differs, naming both values: the model id, the dataset version, the positive label, the threshold,
the costs and the slices (the columns and their values). The date, the commit and `dirty` are not
configuration and are not compared. The gate (#8) uses it, so a threshold changed without a new
baseline is a mismatch. `tot eval`:

- `--save`, with a baseline that differs (a retrained model, a new dataset, another threshold),
  writes the report, leaves the baseline and warns, naming each field that differs, that the two
  can't be compared until one is accepted. With an unreadable baseline it stops, saying why.
- `--accept` writes the report and the baseline, and says which fields differed from the baseline it
  replaced, or that it was unreadable. Accepting is how a baseline moves to a new model or
  configuration.

`--accept` replaces any baseline without asking: another model's, another dataset's, an unreadable
one. A person runs it, where the baseline is committed, and review of the `baseline.json` diff is
what makes the change a decision. CI must never run `--accept`: a gate that accepts its own report
passes whatever it measures. CI runs `--save` (or the gate of #8) and fails on a mismatch or a
regression.

The e2e tests pin the file of the fixture model, `apps/tot/tests/eval/report-file.json`, byte for
byte, and check that it reads back equal to the report `--format json` prints.
