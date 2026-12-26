# Classifier library API

`tot_model::classify` is the small, stable library seam a host scanner calls to ask a loaded tot
secret classifier about one candidate ([#12](https://github.com/tinkworks/tot/issues/12)). The
shape is the one agreed with erk's classifier seam
([erk#27](https://github.com/tinkworks/erk/pull/78), [docs/tot-classifier.md](https://github.com/tinkworks/erk/blob/main/docs/tot-classifier.md)):
`classify(candidate, context) -> Decision`, pure, synchronous, deterministic, local, and free of
async or I/O at call time. Model loading happens once when the host builds the classifier.

## Example

```rust
use tot_model::Limits;
use tot_model::classify::{CONTEXT_BYTES, Classifier, Context};

let bytes = std::fs::read("models/secret.json")?;
let limits = Limits::default();
let pin = tot_model::id_of(&bytes, &limits)?;        // the model id to record or check
let classifier = Classifier::load(&bytes, &pin, &limits)?;

let input = b"api_key = \"AKIAexample00\"";
let candidate = b"AKIAexample00";
let context = Context::around(input, 11..11 + candidate.len(), "high-entropy", CONTEXT_BYTES);
let decision = classifier.classify(candidate, &context)?;

assert!(decision.score > 0.5);
assert!((0.0..=1.0).contains(&decision.confidence));
for term in &decision.explanation {
    println!("{}: {:+.6}", term.feature, term.contribution);
}
```

A runnable version is `apps/tot/examples/classify.rs`
(`cargo run -q -p tot --example classify -- models/secret.json`). The model file is loaded and
pinned by its `sha256:` id; `Classifier::load_file(path, pin, limits)` is the file convenience.

## Types

| Item | Meaning |
| --- | --- |
| `Classifier` | A loaded, pinned string model, linear or trees. `load`, `load_file` or `from_model` construct it; `model_id()` is the model's `sha256:...` id; `model_version()` is `meta.model_version` when the file names one, else the tag of the features it reads (`tot-string-features-v4`). |
| `Context<'a>` | `before` and `after` bytes around the candidate, `kind` (the detector's static kind name), and `truncated_before`/`truncated_after`. `Context::around(input, range, kind, max_each)` clamps the range and keeps at most `max_each` bytes per side; `CONTEXT_BYTES` is 256. |
| `Decision` | `score` in `0.0..=1.0`: `logistic(margin)`, the calibrated probability that the candidate is a secret. `confidence` in `0.0..=1.0`: `|2 * score - 1|`, distance from the 0.5 boundary (not separately calibrated). `explanation`: the bias and each named feature's contribution. |
| `FeatureContribution` | A static feature name (`"bias"`, or a name from `features::NAMES`) and its finite `f64` contribution to the raw margin. |
| `ClassifyError` | Static variants: `ModelUnavailable` (the file was refused or does not read tot's string features), `Failed { reason: &'static str }`. Errors never contain candidate or context bytes. |

`Context` maps to tot's feature context exactly: the last line of `before` is passed as the
feature `prefix`, `before` and `after` joined (with a newline between them when both are
non-empty) are the `surrounding` text, and the name and path are empty. `kind` and the truncation
flags describe the detector's slice and are not features. `explanation` is the bias plus one
contribution per feature in `features::NAMES` order; the contributions sum to the raw margin
(`ln(score / (1 - score))`), to rounding, and the score compares that margin with the model's threshold.

In a linear model a contribution is weight times value. A tree ensemble has no such term, so each split is
given the step it made: a node stands for the mean of its two children, down to the leaves, and a split adds
the node it went to less the node it left to its feature. The bias is the base score plus every root.
This divides the margin up; it doesn't say what the score would be without a feature.

The API requires a model that `features::fits` accepts: it reads the
61 string features of version 4 and records `"features": "tot-string-features-v4"` in its `meta`, or the first 60 or 54
of them with the tag of version 3 or 2, `tot-string-features-v3` or `-v2`. A file with another feature count, names or tag is refused with a static error.
Nothing in `classify` logs input bytes; candidate and context may themselves hold other secrets,
so callers must treat them as sensitive too.

## Mapping to erk's seam

| erk-scan (`crates/erk-scan/src/classifier.rs`) | tot |
| --- | --- |
| `Classifier::classify(candidate, context)` | `Classifier::classify(candidate, &Context)` |
| `Context { before, after, kind, truncated_before, truncated_after }` | same fields (`Context::around` clamps and truncates like erk's) |
| `Decision { score, confidence, explanation }` | `score`, `confidence`, `explanation` in `0.0..=1.0` / finite terms |
| `FeatureContribution { feature: &'static str, contribution: f32 }` | `FeatureContribution { feature: &'static str, contribution: f64 }` (the erk adapter casts to `f32`) |
| `Classifier::model_id`, `model_version` | `Classifier::model_id`, `Classifier::model_version` |
| `DecisionPolicy` / `classify_decision` | **not in tot**: the host owns keep/suppress policy and abstention; tot only reports the score, confidence and explanation. Errors and invalid values should fail safe in the host. |

No model present is the host's path: construct no `Classifier` and keep the host's existing
behavior (erk's `Entropy::default()`). A model that fails to load maps to `ModelUnavailable`, which
the host should treat like no model (keep/redact). The operating score threshold and cost ratio
remain the open decision in [#13](https://github.com/tinkworks/tot/issues/13); the model's
`margin_threshold` is 0.0 while that is open.

## Versioning, pinning and distribution

A model file is canonical JSON pinned by its `sha256:` id (docs/model-format.md); `Classifier::load`
verifies the pin before the model is usable. The id identifies the exact bytes; `model_version()`
reports the file's `meta.model_version` or, as for `models/secret.json`, its feature tag
(`tot-string-features-v4`). Log the id and version next to decisions so a report names the model
that answered; a retrained model is a new file and a new id, never an edit under the same pin.
Feature-set version mismatches are refused at load (`ModelUnavailable`).

## Performance

Published in [benchmarks.md](benchmarks.md#the-secret-classifier) (row `S3`, measured by
`python3 -I bench/secret/run.py 5` on `m3max-shared`): the `classify` path includes building tot's
feature context from the bounded `before`/`after`, extracting the string features and scoring the
model; it has no async, no allocation beyond the context join, the feature vector, the
explanation and a JWT's decoded header, and no I/O. The underlying `StringModel::decide`
latency is row `S1`.
