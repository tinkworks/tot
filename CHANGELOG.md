# Changelog

User-visible changes, in the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.
Don't edit this file: add a fragment in [changelog.d/](changelog.d/README.md).
`scripts/release/release.sh X.Y.Z` folds the fragments and anything still under `## [Unreleased]`
into the release's heading.

## [Unreleased]

## [0.1.0] - 2026-12-16

### Added

- `tot_model::classify`: the pure, sync `Classifier::classify(candidate, context) -> Decision`
  library seam for host scanners, with the bounded `Context::around` helper, calibrated score and
  confidence, explanation terms summing to the raw margin, static errors, docs and a runnable
  example (`apps/tot/examples/classify.rs`).
- `tot_core::dataset` reads a dataset (a manifest and a JSON Lines file of labeled examples) and
  verifies it by content hash, with size limits; the format is in `docs/datasets.md`.
- `DecisionRecord`: a versioned record of one decision — input id, model and version, the
  features, the score, the threshold and the drivers — that carries no input content, reads
  back from its JSON, and renders as a short explanation a person can appeal from.
- `tot eval MODEL DATASET --positive LABEL` scores every example of a dataset with a string model
  and reports precision, recall, F1, ROC and PR curves, calibration and, with `--fp-cost` and
  `--fn-cost`, the cost of the errors, for all examples and per `--slice` column, as text or
  versioned JSON (`--format`, `--out`). A model that does not read tot's string features is
  refused. See `docs/evals.md`.
- Datasets reserve the `meta` keys `name`, `prefix`, `path` and `surrounding` for the candidate's
  context; `tot eval` reads them, and a missing key is empty. The format and dataset ids are
  unchanged. See `docs/datasets.md`.
- `tot gate [DIR]` is the eval regression gate: it finds every model with a baseline under `DIR`
  (`<model>.eval/baseline.json`), evaluates it again on the dataset its baseline names, found by
  version id, at the model's own threshold, and compares every metric, for all examples and per
  slice. It fails when a metric is worse than the baseline's by more than its tolerance (0.01 for
  the rates, areas and Brier score, 0 for the cost; `<model>.eval/tolerances.json` overrides them),
  or when the threshold or the dataset changed without a new baseline, naming the metric, the
  slice, both values and the tolerance. A retrained model that is better passes. It writes
  nothing; CI's new `eval` job runs it. See `docs/evals.md`.
- `tot_model::metrics` scores a model on labeled rows: precision, recall and F1 at the threshold,
  ROC and precision-recall curves with their area, a reliability table and the Brier score, and
  the cost of the errors, for all rows and per slice, as text or versioned JSON. The same rows give
  the same report, bit for bit, on every platform. The `tot eval` command waits on feature
  extraction (#10). See `docs/evals.md`.
- `tot eval --save` writes the report to `<model>.eval/report.json` next to the model (the
  model file's whole name plus `.eval`), with the date, the commit and whether the model had
  uncommitted changes, and reads it back; `tot eval --accept` also records it as the baseline,
  `<model>.eval/baseline.json`. The file is versioned JSON with sorted keys, one value per line, so
  a diff of a baseline shows what changed. `SOURCE_DATE_EPOCH` and `--commit` pin the date and
  commit. A baseline made with another model, dataset version, label, threshold, costs or slices
  is flagged, naming each field. Runs on one model take turns, and a report with a number that is
  not finite is refused before a file is written. See `docs/evals.md`.
- XGBoost and LightGBM models can be exported to tot's model format, offline, with
  `tools/export/tot_export.py`. Each export records the library version and the training dataset's
  id, and a model is refused when the format can't represent it exactly (categorical splits,
  multiclass, DART, linear trees and others). Parity tests check that tot reaches the same leaves and
  decisions as each library. See `docs/exporters.md`.
- Added the TLA+ `ModelSwap` design spec (proposed model load/swap state machine: no half-loaded
  model is ever published or used for a decision) and Lean checks for the two current decision
  invariants (a decision has a non-empty explanation; the verdict is `margin >= threshold`),
  checked with `scripts/verify.sh tla` and `scripts/verify.sh lean`.
- tot has its own model format: one JSON file per linear model or tree ensemble, refused unless it
  matches a recorded `sha256:` id, and evaluated to the same raw margin on every platform with an
  explanation (each feature's contribution, or each tree's path). A required `input_precision`
  (`"f32"` or `"f64"`) says whether inputs are rounded to `f32` first, as XGBoost does. See
  `docs/model-format.md`.
- JSON numbers now read back to exactly the `f64` they were written from, everywhere in tot (some,
  such as `9.482750634371179e-48`, used to read back slightly off). A unique job whose arguments
  hold such a number gets a different unique key after the upgrade, so one duplicate of a job
  enqueued before it can get through.
- Every tot model now answers through one `Model` trait: typed features in, a `Decision` out. A
  decision always carries its explanation (each feature's contribution, or each tree's path), its
  margin is that explanation's exact sum, and `drivers(k)` ranks the features that drove it, 8 by
  default. See `docs/explanations.md`.
- `datasets/secret-vs-not`: version 1.0.0 of the synthetic secret-vs-not dataset for erk's
  classifier, with a datasheet and the deterministic generator `tools/datasets/gen_secret_vs_not.py`.
- `models/secret.json`: the first shipped secret-vs-not model, a linear model over the string
  features, with its recipe (`docs/recipes/secret.md`, `tools/train/secret/train.py`) and its
  eval report and baseline (`models/secret.json.eval/`).
- `tot_model::features` turns a candidate string and its context (the key or variable name, the
  text before it, the file path, the surrounding text) into a fixed, named, versioned feature
  vector for the secret classifier: length, character classes, entropy over bytes, hex and base64,
  bigram ratios, secret-like names, file kinds, known provider prefixes, and hex, base64, JWT,
  UUID and PEM shapes. Any bytes are accepted, input is capped, and the same input gives the same
  bits on every platform. `tot_model::math::ln` is tot's own logarithm. See `docs/features.md`.
- `tot_model::features::fits` checks that a model reads this feature set and returns a
  `StringModel`, which scores only extracted features (or a `Candidate`: the value and its
  context), so a model trained on other features cannot score them.

### Changed

- Published the first shipped model's benchmark rows (`models/secret.json`: warm decision
  latency, throughput, peak RSS and cold start in `docs/benchmarks.md` S1–S2), with a CI
  regression tolerance test and `bench/secret/run.py` to reproduce them.
- The secret classifier's trainer now uses a port of tot's platform-independent fdlibm `exp`, so
  the committed model reproduces bit for bit on every platform; `models/secret.json` is
  retrained with the same metrics and a new id (`sha256:a9045641…`), and CI's `static` job checks
  the dataset and model still match their generators.
- The project is now licensed under FSL-1.1-ALv2 (the Functional Source License; each release becomes Apache-2.0 after two years) instead of MIT OR Apache-2.0.
- `tot_model::Model` is now the trait; a loaded model file is a `LoadedModel`, and `evaluate`
  returns a `Decision`, whose margin, threshold and explanation are read through methods.
- String-feature word lookups are faster (binary search over the word lists, bounded
  run-together splits); every feature value is unchanged.
- String features are version 2 (`tot-string-features-v2`): an `sk-` value now needs a
  mixed-case body with a digit and no hyphen runs to count as a provider prefix, so slugs like
  `sk-scikit-learn-2024-04-01-release-notes` no longer match; `.pgpass`, `.kube/config` and
  `*.tfstate.backup` count as env files; `rk_test_`, `ya29.` and `xoxs-` are known prefixes;
  and names like `max_tokens` and `TOKEN_TTL` no longer count as secret words. Models trained
  on version 1 features no longer fit.

### Removed

- Removed the template's server, database, jobs, client, token, TLS and telemetry crates and
  their CLI commands, routes, docs and tests; `tot` now exposes only `eval` and `gate`.

### Fixed

- `tot eval` refuses a negative `--fp-cost` or `--fn-cost` with a message saying the costs must
  be 0 or more, instead of clap's "unexpected argument '-1'".
- A failed atomic write (for example `tot eval --out` naming a directory) no longer leaves its
  temp file behind.
- The LightGBM exporter refuses `dart` models under every spelling of the parameter (`boosting`,
  `boosting_type`, `boost`), reading it from the saved model file, where it used to be missed. It
  also exports a split at the zero band's upper edge that defaults right, and the parity tests now
  cover LightGBM's `zero_as_missing` splits.

