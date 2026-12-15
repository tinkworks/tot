- `tot eval --save` writes the report to `<model>.eval/report.json` next to the model (the
  model file's whole name plus `.eval`), with the date, the commit and whether the model had
  uncommitted changes, and reads it back; `tot eval --accept` also records it as the baseline,
  `<model>.eval/baseline.json`. The file is versioned JSON with sorted keys, one value per line, so
  a diff of a baseline shows what changed. `SOURCE_DATE_EPOCH` and `--commit` pin the date and
  commit. A baseline made with another model, dataset version, label, threshold, costs or slices
  is flagged, naming each field. Runs on one model take turns, and a report with a number that is
  not finite is refused before a file is written. See `docs/evals.md`.
