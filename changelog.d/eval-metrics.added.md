- `tot_model::metrics` scores a model on labeled rows: precision, recall and F1 at the threshold,
  ROC and precision-recall curves with their area, a reliability table and the Brier score, and
  the cost of the errors, for all rows and per slice, as text or versioned JSON. The same rows give
  the same report, bit for bit, on every platform. The `tot eval` command waits on feature
  extraction (#10). See `docs/evals.md`.
