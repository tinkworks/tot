# Evals: metrics per model

The metrics a decision model is judged by, from [#6](https://github.com/tinkworks/tot/issues/6):
precision, recall, F1 and the false-positive rate at the model's threshold, ROC and precision–recall curves with their area,
calibration (a reliability table and the Brier score), and the cost of the errors at the threshold.
They are reported for one model on one dataset version, for all rows and per slice. The code is
`tot_model::metrics` (`crates/tot-model/src/metrics.rs`); this page is the specification.

Report files and baselines ([#7](https://github.com/tinkworks/tot/issues/7)) are
[below](#report-files-and-baselines); the CI regression gate that compares a fresh report with its
baseline ([#8](https://github.com/tinkworks/tot/issues/8)) is `tot gate`, [at the end](#the-regression-gate).

## `tot eval`

```
tot eval MODEL DATASET --positive LABEL [--threshold T] [--fp-cost C --fn-cost C]
         [--slice COLUMN]... [--format text|json] [--out FILE]
         [--save | --accept] [--commit SHA] [--allow-real]
         [--min-recall SHARE] [--max-fp-rate SHARE] [--run-log FILE]
```

`--run-log` records the run ([runs.md](runs.md)).

Loads a model file ([model-format.md](model-format.md)) and a dataset, its directory or its
`manifest.json` ([datasets.md](datasets.md)), scores every example and prints the report below.
Each example's `input` is the candidate value and the reserved `meta` keys `name`, `prefix`,
`path` and `surrounding` are its context ([datasets.md](datasets.md#feature-context)); the
features are `tot_model::features` ([features.md](features.md)), scored through a
`StringModel`. In a dataset of records (a manifest with a `schema`,
[datasets.md](datasets.md#records)) each example's `record` is scored instead, through a
`RecordModel` ([features.md](features.md#records)).

- A model whose `meta` names tot's text features ([features.md](features.md#text)) reads each
  `input` as a text, through a `TextModel`, and no context key. A text it refuses (not UTF-8, or
  no term of its vocabulary) has no margin, so it stops the eval with the example's id: a model is
  reported only on a dataset it can read whole.
- Any other model must read tot's string features (`features::fits`), or it is refused, saying why
  (another feature count, another name, no `features` tag). For a dataset of records it must have
  been trained on the dataset's schema and version (`record::fits`): any other is refused, naming
  the field that was added, removed, changed or moved. It is pinned to its own id, which the
  report names; the dataset is verified against the id in its manifest.
- `--positive` is required and must be one of the dataset's labels.
- The dataset's manifest must mark it synthetic (`provenance.synthetic: true`); the loader refuses
  a dataset marked otherwise, the same rule as for datasets committed here ([datasets.md](datasets.md)),
  unless `--allow-real` is given ([below](#real-datasets)).
- `--threshold` is on the margin scale; without it, the model's `margin_threshold`.
- `--fp-cost` and `--fn-cost` come together or not at all; with them the report has its cost
  section.
- `--slice` takes a `meta` column and can be repeated; the context keys are columns too.
- `--format text` (the default) or `json`, to stdout or to `--out` (written atomically).
- `--save` also writes the report file next to the model and reads it back; `--accept` does that
  and records it as the baseline ([below](#report-files-and-baselines)). `--commit` names the
  commit in the file and goes only with one of them.
- `--threshold`, `--fp-cost` and `--fn-cost` must be finite numbers: `inf`, `-inf` and `NaN` are
  usage errors (JSON has no such number). A cost below 0 is refused, saying so.

A malformed dataset line is refused naming its line (and, for a dataset that is not synthetic,
without quoting it); an empty dataset is reported (every rate
`null`, see the degenerate cases below). Errors exit 1, usage errors 2. The output depends only on
the files and the flags. The e2e tests pin the text and JSON reports of a hand-written model over
all the string features on a ten-example dataset, `apps/tot/tests/eval/`, whose metrics are worked
out by hand in the test.

### Targets

`--min-recall 0.99` and `--max-fp-rate 0.7` make the run fail, with exit code 1, when the recall at the
threshold is below the first or the false-positive rate above the second. The report is written either way,
and the error names each target missed, with its counts. Both compare all rows, not a slice, and exactly:
a rate equal to its target meets it. An undefined rate misses it, as nothing was measured. Unlike
[`tot gate`](#the-regression-gate), this needs no baseline, so it works on a dataset that no repository may
hold.

With `--accept`, a missed target also leaves the baseline as it was: the report file is saved, not accepted.

### Real datasets

`--allow-real` reads a dataset marked `synthetic: false`, such as one built locally from real text
([datasets.md](datasets.md#datasets-built-locally)), but only if its resolved directory is outside
every git work tree and jj workspace: one inside, reached directly, through `..` or through a
symbolic link, is refused, and so is one whose place can't be decided. On Unix one whose files have
another hard link is refused too, saying to copy it. A synthetic dataset loads with or
without the flag. With a dataset that is not synthetic, nothing `tot eval` prints quotes an
example:

- The report holds metrics over the examples, never an example's `input` or `meta`, except the
  values of the `--slice` columns. A context key (`name`, `prefix`, `path`, `surrounding`) holds an
  example's text, so `--slice` on one is refused; another `meta` column's values are printed as
  slice names, as for any dataset.
- A bad line is refused naming its number and the kind of error (for a JSON syntax error, its
  position), with its content withheld ([datasets.md](datasets.md#loading)). An example the model
  can't score is named by its line, not by its `id` as in a synthetic dataset.
- `--save` and `--accept` are refused: the report file is written next to the model, usually in
  a repository, and a baseline there would name a dataset `tot gate` can't find. Write the report
  with `--out`, outside the repository.

`tot gate` has no `--allow-real`: it gates only on datasets under the directory it searches, and
refuses one that is not synthetic.

## The time split

```
tot holdout DATASET --by COLUMN --recipe RECIPE [--recipe RECIPE]... [--share S]
            [--confidence P | --agree S] [--slice COLUMN]... [--allow-real]
```

How well would a model trained yesterday have done today? `tot holdout` puts a dataset's examples in
order by a `meta` column, trains each [recipe](training.md#the-recipe) on the older part as `tot train`
does, and scores the newest part ([#145](https://github.com/tinkworks/tot/issues/145)). It writes no
model.

- `--by`: the column, compared as text, so ISO 8601 times in one time zone are in order. An example
  without it is refused.
- `--share`: how much to hold out, 0.2 by default. Examples of the same moment stay on one side, so
  the held-out part can be larger.
- `--slice` and `--allow-real` are as for `tot eval`.

For all held-out examples, and for each value of a sliced column, it prints one line for the baseline,
which always answers what the older part has most, the positive label or not, and one for each recipe:

| Column | Meaning |
| --- | --- |
| `agrees` | The share of answers that are the example's label, at the recipe's `margin_threshold`. |
| `gain` | That less the baseline's, in points. |
| `noise` | A gain or loss up to this can be chance (95%): `1.96·√d / n` in points, with `n` examples of which `d` are right for one of the two and wrong for the other. It is rough when `d` is below about 25, as in a small slice: 4 answers that all go one way pass it, and chance does that 1 time in 8. |
| `AUC`, `Brier` | As in `tot eval`. |
| `confident` | The least probability of the given answer that counts as confident: `--confidence`, 0.85 by default. |
| `covers` | The share of answers that are confident. |
| `of those` | The share of those that are the example's label. |

`--agree 0.9` chooses each recipe's `confident` from the older part alone: it holds out the newest
`--share` of that part too, trains on the rest, and takes the lowest probability at which at least 20
answers are confident and 90% of them agree, or rather halfway from there to the next lower one, so that
a model trained again, on all of the older part, doesn't lose the answers at the edge. Without one it
is `none`, and the model covers nothing.

[`datasets/decisions-example`](../datasets/decisions-example/DATASHEET.md) is a dataset to try it on, and
a test holds its numbers in CI. Those on the owner's real decisions are made locally, with
`--allow-real`.

A text with no term that a text model knows gets the older part's share of the positive label as its
probability. Last comes each recipe's
reliability table on the held-out part, without the empty bins.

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
| false-positive rate | `FP / N` | there is no negative |
| ROC AUC | below | there is no positive or no negative |
| PR AUC | below | there is no positive |
| Brier | mean of `(p - y)²`, `p = logistic(margin)`, `y` 1 for a positive | there are no rows |
| cost total | `cost_fp·FP + cost_fn·FN` | — (present only when costs are given) |
| cost per example | `total / rows` | there are no rows |

The text report prints the false-positive rate as `FP rate`. The JSON report has no field for it, only
the two counts it is made of (`confusion.false_positives`, `negatives`).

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
`p = 1 / (1 + e^-margin)`, as the exporter does for a probability threshold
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

This takes the model's margins as given. Linear and tree models give the same margins everywhere, so
their whole eval is the same everywhere. An embedding or language model gives the same answer only on
one machine and build ([decision 0002](decisions/0002-language-models.md)), so its eval has to report
the differences between CPUs: how many answers change, and by how much the scores move. That report
comes with the first such model; nothing measures it today.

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
baseline: the last report accepted, which [the regression gate](#the-regression-gate) compares new reports with. The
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
configuration and are not compared. [The gate](#the-regression-gate) uses it, so a threshold changed
without a new baseline is a mismatch. `tot eval`:

- `--save`, with a baseline that differs (a retrained model, a new dataset, another threshold),
  writes the report, leaves the baseline and warns, naming each field that differs, that the two
  can't be compared until one is accepted. With an unreadable baseline it stops, saying why.
- `--accept` writes the report and the baseline, and says which fields differed from the baseline it
  replaced, or that it was unreadable. Accepting is how a baseline moves to a new model or
  configuration.

Unless the report misses a [target](#targets), `--accept` replaces any baseline without asking:
another model's, another dataset's, an unreadable one. A person runs it, where the baseline is committed, and review of the `baseline.json` diff is
what makes the change a decision. CI must never run `--accept`: a gate that accepts its own report
passes whatever it measures. CI runs [`tot gate`](#the-regression-gate), which writes nothing and
fails on a mismatch or a regression.

The e2e tests pin the file of the fixture model, `apps/tot/tests/eval/report-file.json`, byte for
byte, and check that it reads back equal to the report `--format json` prints.

## The regression gate

```
tot gate [DIR]
```

`tot gate` checks every model that has a baseline against it, and fails when one got worse. CI's
`eval` job runs it from the repository root on every pull request that needs the Rust jobs, and on
main ([ci.md](ci.md)). It writes nothing. The comparison is `tot_model::metrics::gate`; the command
is `apps/tot/src/cmd/gate.rs`.

**What it gates.** It searches `DIR` (default `.`) for eval directories, `<model>.eval/`, and for
datasets, `manifest.json` files. It skips hidden directories, `target` and `node_modules`, and does
not follow symbolic links. Each eval directory with a `baseline.json` is one gated model: the model
file is the eval directory's name without `.eval`. An eval directory without a baseline is listed
as `skip` and does not fail the gate: a model is gated from the first baseline a person accepts.
A baseline whose model file is gone fails.

**How it evaluates.** As `tot eval` would, with the configuration taken from the baseline: its
positive label, its costs and its slice columns. The threshold is the model's own
`margin_threshold`, so a baseline must be accepted at it. The dataset is the one whose version id
the baseline names, found among the datasets under `DIR` (the first in path order if two have
the same id). Nothing else needs to be recorded.

**What fails:**

- **A changed configuration.** `ReportFile::check_matches` finds the fields that differ: the
  threshold, the positive label, the costs or the slices. Each one is reported with both values,
  and no metric is compared, since the two reports measure different things. A dataset that
  changed has a new version id, so the baseline's is no longer under `DIR`: that is reported
  too. Either way, a person accepts a new baseline (`tot eval … --accept`; the gate prints the
  command).
- **A regression.** Each metric below is compared for all examples and for every slice. A value worse than
  the baseline's by more than its tolerance fails, and so does a value the baseline had that is now
  undefined (`null`). The message names the metric, the slice, the baseline's value, the new
  value, the difference and the tolerance.

A model id that differs from the baseline's is not a mismatch: a retrained model is what the gate
is for, and it is judged by its metrics. A better value passes and is listed as `better`, with the
`--accept` command that would make it the new baseline. Until someone runs it, later changes are
compared with the old baseline.

| Metric | Name | Better | Default tolerance |
| --- | --- | --- | --- |
| precision | `precision` | higher | 0.01 |
| recall | `recall` | higher | 0.01 |
| F1 | `f1` | higher | 0.01 |
| false-positive rate | `false_positive_rate` | lower | 0.01 |
| ROC AUC | `roc_auc` | higher | 0.01 |
| PR AUC | `pr_auc` | higher | 0.01 |
| Brier score | `brier` | lower | 0.01 |
| cost per example | `cost_per_example` | lower | 0 |

Where there is no positive, as in a slice of harmless examples only, precision and F1 are not
compared: they are 0 with a false positive and undefined without one, so the first false positive
would read as an improvement. The false-positive rate judges such a slice.

The tolerances are absolute differences. The rates, areas and the Brier score lie between 0 and 1,
so 0.01 is one point. The cost is in whatever unit the baseline's costs use, so no default fits
every model, and 0 fails any increase. The report is deterministic, so an unchanged model and
dataset give the baseline's values exactly; the tolerance is there for a retrained model. A model
states its own tolerances in `<model>.eval/tolerances.json`, committed with the baseline. It
overrides the defaults for the metrics it names:

```json
{"f1": 0.02, "cost_per_example": 0.5}
```

An unknown name, or a tolerance that is negative or not a number, fails the gate. The cost total
is not compared: on one dataset version it is the cost per example times a fixed count.

The output has one line per model, `ok`, `FAIL` or `skip`, with its findings indented below it,
and then a count. The exit code is 1 when any model failed, and 0 otherwise, also when no model
has a baseline. CI adds one annotation per failed model. For example, after a retrained model
lost a feature:

```
FAIL models/secret.json
  model changed since the baseline: sha256:e1af… -> sha256:bb2f…; judged by its metrics
  worse: recall (all): 0.8 -> 0.6, worse by 0.2 (tolerance 0.01)
  worse: f1 (all): 0.7272727272727273 -> 0.6, worse by 0.127273 (tolerance 0.01)
  worse: recall (slice source="code"): 0.6666666666666666 -> 0.3333333333333333, worse by 0.333333 (tolerance 0.01)
gate: 1 model with a baseline, 1 failed, 0 without a baseline
```

Values are printed exactly, as the shortest decimal that reads back to the same number. The
difference is rounded to six decimals.

The fixture model `apps/tot/tests/eval/model.json` has a committed baseline (with costs 1 and 5
and the `source` slice), so the gate always has a model to run on. The e2e tests (`gate_*`)
build a small repository in a scratch directory. They check that an unchanged model and a better
one pass, and that a worse one fails, naming each metric and both values. They check tolerances
and their overrides, a changed threshold or dataset, and a model without a baseline.

## erk's held-out set

The gate above says that a model got no worse on a set it is trained on. Whether the secret classifier is good
enough where it is used is measured on erk's
[held-out set](https://github.com/tinkworks/erk/blob/main/corpus/README.md#held-out-set): strings that erk flags
in slices of public repositories that tot has never read, and in made-up documents. The owner's targets
([#126](https://github.com/tinkworks/tot/issues/126)), at erk's default threshold (score 0.10, margin -2.1972):

| | For now | Long-term goal |
| --- | ---: | ---: |
| Secrets kept | at least 99% | at least 99% |
| Harmless strings cleared | at least 30% | 99% |

`scripts/ci/heldout.sh` checks the column "for now". It fetches erk at a pinned commit, checks that the set
shares nothing with tot's training data, builds it, and runs `tot eval` with
[both targets](#targets). CI's `eval` job runs it on a pull request that changes the model, what scores it,
its training data or the script (`heldout` in `ci-verdict.toml`), in a merge queue and when dispatched, not again on main.

- **The set is real text, so it is never committed, cached or uploaded.** The script builds it outside the work tree, removes
  it at the end and prints only counts. That is why it has no baseline for `tot gate`.
- **It depends on GitHub** and some 400 repositories of others. The script tries three times, and leaves out up to ten
  repositories that are gone, naming them. That also moves the made-up secrets erk plants in the other slices, so
  the numbers can change a little without a change here. Exit code 2 means "not measured"; the job is red then too.
- **Never train on it or choose features by it.** A set the model has seen measures nothing.
- To move to a newer set, change `erk_commit` in the script.

```bash
cargo build --profile ci -p tot
HELDOUT_WORK=<a directory outside every repository> scripts/ci/heldout.sh   # keeps the downloads for the next run
```

## The moderation eval

[`datasets/moderation`](../datasets/moderation/DATASHEET.md)
([#16](https://github.com/tinkworks/tot/issues/16)) holds made-up issues and requests from strangers:
spam, abuse, and ordinary ones that are terse, misspelled, angry or in a second language. Its slices
(`group`, `surface`, `source`) show who a model would wrongly turn away.

```bash
tot eval models/moderation.example.json datasets/moderation --positive unwanted \
  --slice group --slice surface --slice source
```

No moderation model exists yet ([#15](https://github.com/tinkworks/tot/issues/15)).
`models/moderation.example.json` is a word list with weights set by hand, a stand-in that gives the
gate something to run on. Its `tolerances.json` sets `{"false_positive_rate": 0}`: one more
ordinary text flagged, over all of them or in any slice, fails the gate, even if the model catches
more spam. A model that replaces it should keep that tolerance. The e2e test
`gate_fails_a_moderation_model_that_flags_more_ordinary_texts` checks it.
