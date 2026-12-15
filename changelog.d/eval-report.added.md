- `tot eval --save` writes the report to `<model>.eval/report.json` next to the model, with the
  date and commit, and reads it back; `tot eval --accept` also records it as the baseline,
  `<model>.eval/baseline.json`. The file is versioned JSON with sorted keys, one value per line, so
  a diff of a baseline shows what changed. `SOURCE_DATE_EPOCH` and `--commit` pin the date and
  commit. A baseline for another model or dataset version is flagged. See `docs/evals.md`.
