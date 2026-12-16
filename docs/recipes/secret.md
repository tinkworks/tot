# Recipe: the secret-vs-not classifier

`models/secret.json` is tot's first model ([#11](https://github.com/tinkworks/tot/issues/11)):
a small linear model over tot's string features that says whether a candidate string is a
secret (`secret` or `not_secret`). It is the first of the `model file + recipe + eval report`
triples tot ships ([#33](https://github.com/tinkworks/tot/issues/33)); nothing Python runs at
inference time — `tot eval` and `tot-model` read the committed JSON file in Rust.

| | |
| --- | --- |
| Model file | `models/secret.json` |
| Model id | `sha256:a9045641fe452f13d6ca7bb1a07ab3cf83cf26e9928eab004543c638169262de` |
| Eval report / baseline | `models/secret.json.eval/report.json`, `models/secret.json.eval/baseline.json` |
| Dataset | `datasets/secret-vs-not` version 1.0.0, id `sha256:8c40c984b5dc41aa6d2f7fa05ac73ab037b20750d9f96a73076c41825e7fc0e5` ([datasheet](../../datasets/secret-vs-not/DATASHEET.md)) |
| Features | `tot-string-features-v2` (`docs/features.md`) |
| Format | linear model, `format: 1`, `input_precision: "f64"`, `margin_threshold: 0.0` (open policy: [#13](https://github.com/tinkworks/tot/issues/13)) |

## Reproduce it

The two offline steps need only the repository's Rust toolchain and Python 3.11+ stdlib (no
third-party packages), and run from the repository root:

```bash
# 1. The feature vectors, with the same features::extract and Context keys tot eval uses.
cargo run -q -p tot --example extract_features -- datasets/secret-vs-not > /tmp/secret-features.jsonl

# 2. Full-batch logistic regression on standardized features: Adam, lr 0.05, 2000 epochs, L2 0.01.
python3 -I tools/train/secret/train.py /tmp/secret-features.jsonl models/secret.json
# prints: wrote models/secret.json (480 examples, 478 correct at threshold 0.0, 99.583%)
#         model id: sha256:a9045641fe452f13d6ca7bb1a07ab3cf83cf26e9928eab004543c638169262de
```

The trainer is pure Python (`tools/train/secret/train.py`), deterministic, and writes the model
in tot's canonical JSON field order. Its logistic `exp` is a port of `tot_model::math::exp`
(fdlibm's `e_exp.c` from basic IEEE operations) so training also gives the same bits on every
platform, not the platform math library's last-bit differences. CI's `static` job reruns both generators into a scratch
directory and fails on any byte difference (`scripts/ci/check-generated.sh`, also `make generated`),
so the committed dataset and model must always be what the generators write. `extract_features` (`apps/tot/examples/extract_features.rs`)
is a cargo example, not a `tot` subcommand: it exists so training reads exactly the bytes
`features::extract` produces, not a Python reimplementation.

## Evaluate it

```bash
cargo run -q -p tot -- eval models/secret.json datasets/secret-vs-not \
    --positive secret --slice source --format text
```

On the 480-example dataset (240 `secret`, 240 `not_secret`) at threshold 0:

| Metric | Value |
| --- | --- |
| precision | 1.000000 |
| recall | 0.991667 (238 of 240) |
| F1 | 0.995816 |
| ROC AUC | 1.000000 |
| PR AUC | 1.000000 |
| Brier | 0.007123 |

The per-slice report and the full metrics are committed in
`models/secret.json.eval/baseline.json` (and `report.json`); `tot gate` re-evaluates every model
with a baseline in CI, so a retrain or threshold/dataset change must be accepted with
`tot eval … --accept` (a person's review). The report is on the training dataset: it shows the
model fits what it was trained on, not performance on real traffic. erk's own corpus and eval
(erk#23, erk#28) is where the classifier is measured for its production use.

## What was trained

- **Data:** `datasets/secret-vs-not` version 1.0.0 (synthetic only; no real secret; see its
  datasheet). The dataset id is recorded in the model's `meta.dataset`.
- **Features:** the 54 string features of version 2 (the model's `feature_names` and
  `meta.features` record them; `tot-model` refuses a mismatch).
- **Model:** a linear model (`bias` plus `weights`, one per feature), 54 weights. The trainer's
  standardized weights are folded back to the raw feature scale, so the committed JSON needs no
  scaler at inference.
- **Hyperparameters:** full-batch logistic regression; features standardized to zero mean and unit
  variance for optimization only; Adam (`beta1` 0.9, `beta2` 0.999, `eps` 1e-8), learning rate
  0.05, 2000 epochs, L2 penalty 0.01 on the weights (not the bias); output written as `f64` with
  `margin_threshold` 0.0. The exact constants are at the top of `tools/train/secret/train.py`.
- **Not a decision:** the margin threshold and the cost ratio are [#13](https://github.com/tinkworks/tot/issues/13);
  until that is decided the model uses the default 0.0 and `tot eval` reports the full curves
  so a threshold can be chosen without retraining.

## Changing it

Changing an example, a feature value, or a hyperparameter changes the model file's id; update
this recipe's id and metric table, run `tot eval … --accept` to record the new baseline, and let
`tot gate` and review check the diff. Changing the feature set means a new `features::VERSION`
(`docs/features.md`), a retrain, and a new model id.
