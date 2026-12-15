- `tot eval MODEL DATASET --positive LABEL` scores every example of a dataset with a string model
  and reports precision, recall, F1, ROC and PR curves, calibration and, with `--fp-cost` and
  `--fn-cost`, the cost of the errors, for all examples and per `--slice` column, as text or
  versioned JSON (`--format`, `--out`). A model that does not read tot's string features is
  refused. See `docs/evals.md`.
- Datasets reserve the `meta` keys `name`, `prefix`, `path` and `surrounding` for the candidate's
  context; `tot eval` reads them, and a missing key is empty. The format and dataset ids are
  unchanged. See `docs/datasets.md`.
