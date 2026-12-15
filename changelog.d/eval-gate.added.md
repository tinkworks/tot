- `tot gate [DIR]` is the eval regression gate: it finds every model with a baseline under `DIR`
  (`<model>.eval/baseline.json`), evaluates it again on the dataset its baseline names, found by
  version id, at the model's own threshold, and compares every metric, for all examples and per
  slice. It fails when a metric is worse than the baseline's by more than its tolerance (0.01 for
  the rates, areas and Brier score, 0 for the cost; `<model>.eval/tolerances.json` overrides them),
  or when the threshold or the dataset changed without a new baseline, naming the metric, the
  slice, both values and the tolerance. A retrained model that is better passes. It writes
  nothing; CI's new `eval` job runs it. See `docs/evals.md`.
