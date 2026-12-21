# Recipe: the secret-vs-not classifier

`models/secret.json` is tot's first model ([#11](https://github.com/tinkworks/tot/issues/11)):
a small linear model over tot's string features that says whether a candidate string is a
secret (`secret` or `not_secret`). It is the first of the `model file + recipe + eval report`
triples tot ships ([#33](https://github.com/tinkworks/tot/issues/33)); nothing Python runs at
inference time — `tot eval` and `tot-model` read the committed JSON file in Rust.

| | |
| --- | --- |
| Model file | `models/secret.json` |
| Model id | `sha256:a60f0055c006a0d360fa3df2c233ae0c1db8b4924f7d15fd64828758415cc333` |
| Eval report / baseline | `models/secret.json.eval/report.json`, `models/secret.json.eval/baseline.json` |
| Dataset | `datasets/secret-vs-not` version 1.1.0, id `sha256:a92c5b87a41bf6984166a6e491608e06e11dfe5d15ba9ffa0dbf689eaa2d975a` ([datasheet](../../datasets/secret-vs-not/DATASHEET.md)) |
| Features | `tot-string-features-v2` (`docs/features.md`) |
| Format | linear model, `format: 1`, `input_precision: "f64"`, `margin_threshold: 0.0` (open policy: [#13](https://github.com/tinkworks/tot/issues/13)) |

## Reproduce it

The two offline steps need only the repository's Rust toolchain and Python 3.11+ stdlib (no
third-party packages), and run from the repository root:

```bash
# 1. The feature vectors, with the same features::extract and Context keys tot eval uses.
cargo run -q -p tot --example extract_features -- datasets/secret-vs-not > /tmp/secret-features.jsonl

# 2. Full-batch logistic regression on standardized features: Adam, lr 0.05, 2000 epochs, L2 0.003.
python3 -I tools/train/secret/train.py /tmp/secret-features.jsonl models/secret.json
# prints: wrote models/secret.json (660 examples, 657 correct at threshold 0.0, 99.545%)
#         model id: sha256:a60f0055c006a0d360fa3df2c233ae0c1db8b4924f7d15fd64828758415cc333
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
    --positive secret --slice source --slice length --format text
```

On the 660-example dataset (320 `secret`, 340 `not_secret`) at threshold 0:

| Metric | Value |
| --- | --- |
| precision | 1.000000 |
| recall | 0.990625 (317 of 320) |
| F1 | 0.995290 |
| ROC AUC | 0.999963 |
| PR AUC | 0.999961 |
| Brier | 0.005406 |

The per-slice report and the full metrics are committed in
`models/secret.json.eval/baseline.json` (and `report.json`); `tot gate` re-evaluates every model
with a baseline in CI, so a retrain or threshold/dataset change must be accepted with
`tot eval … --accept` (a person's review). The report is on the training dataset: it shows the
model fits what it was trained on, not performance on real traffic. erk's own corpus and eval
(erk#23, erk#28) is where the classifier is measured for its production use.

## Long values (#108)

Until #108 the dataset had no secret longer than 256 bytes, and the model scored a high-entropy
token lower the longer it was: its length and class-count weights were negative, so past about
800 bytes erk's default policy (keep at 0.10 or above) suppressed random tokens. Version 1.1.0 of
the dataset adds four long secret families and five long non-secret families (lockfile and SRI
hashes, base64 data, UUID lists, data URIs; [datasheet](../../datasets/secret-vs-not/DATASHEET.md)),
and the model was retrained on it. L2 went from 0.01 to 0.003. Of the four settings tried (L2
0.01 at 2000 and at 4000 epochs, 0.003 at 2000, 0.001 at 4000), 0.003 is the one that makes no
error on version 1.0.0 the old model did not make; both 0.01 runs missed two more short secrets
there, and 0.001 added false positives on the held-out set.

Precision (P) and recall (R) at threshold 0 by length bucket, before (`sha256:a9045641…`, L2 0.01,
dataset 1.0.0) and after (`sha256:a60f0055…`). "Held-out" is the same generator with the seed
`tot-secret-vs-not-heldout-v1` ([datasheet](../../datasets/secret-vs-not/DATASHEET.md#how-it-was-built)),
which no model was trained on. Measured 2026-12-21 with
`tot eval MODEL DATASET --positive secret --slice length --format json`:

| Data | Bucket (bytes) | Rows | Before P | Before R | After P | After R |
| --- | --- | --: | --: | --: | --: | --: |
| 1.1.0 | all | 660 | 0.992 | 0.772 | 1.000 | 0.991 |
| 1.1.0 | 0–63 | 385 | 1.000 | 0.990 | 1.000 | 0.990 |
| 1.1.0 | 64–255 | 120 | 0.946 | 1.000 | 1.000 | 1.000 |
| 1.1.0 | 256–1023 | 32 | 1.000 | 0.650 | 1.000 | 1.000 |
| 1.1.0 | 1024–4096 | 123 | 1.000 | 0.015 | 1.000 | 0.985 |
| held-out | all | 660 | 0.992 | 0.769 | 0.997 | 0.991 |
| held-out | 0–63 | 385 | 1.000 | 0.990 | 0.995 | 0.990 |
| held-out | 64–255 | 120 | 0.946 | 1.000 | 1.000 | 1.000 |
| held-out | 256–1023 | 33 | 1.000 | 0.600 | 1.000 | 1.000 |
| held-out | 1024–4096 | 122 | 1.000 | 0.015 | 1.000 | 0.985 |
| 1.0.0 | all | 480 | 1.000 | 0.992 | 1.000 | 0.992 |

The one short-value change is a held-out false positive: a 28-byte random base64url value with no
name, prefix or path (`random_token_not_secret`), which the old model scored 0.37 and the new one
0.81. With no context, a random token that short is as likely a key as a nonce; a host that keeps
it redacts a value that needed no redaction, which is the safe side.

The issue's table, rerun the same way (200 random tokens a length and kind in `token = "..."`,
context from `Context::around`, scored through `classify`; "suppressed" is erk's
`DecisionPolicy::DEFAULT`, a score below 0.10), measured 2026-12-21 on `m3max-shared` with
`cargo run -q --release -p tot --example length_scores -- models/secret.json 200`:

| Length | Random base64url: before | Suppressed | After | Suppressed | JWT-shaped: before | Suppressed | After | Suppressed |
| --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 256 B | 0.752 | 0/200 | 0.934 | 0/200 | 0.987 | 0/200 | 0.993 | 0/200 |
| 640 B | 0.219 | 0/200 | 0.946 | 0/200 | 0.885 | 0/200 | 0.995 | 0/200 |
| 768 B | 0.107 | 62/200 | 0.946 | 0/200 | 0.784 | 0/200 | 0.995 | 0/200 |
| 896 B | 0.051 | 200/200 | 0.949 | 0/200 | 0.641 | 0/200 | 0.996 | 0/200 |
| 1,024 B | 0.023 | 200/200 | 0.950 | 0/200 | 0.455 | 0/200 | 0.996 | 0/200 |
| 1,280 B | 0.004 | 200/200 | 0.953 | 0/200 | 0.159 | 0/200 | 0.996 | 0/200 |
| 2,048 B | 0.000 | 200/200 | 0.958 | 0/200 | 0.002 | 200/200 | 0.997 | 0/200 |
| 3,072 B | 0.000 | 200/200 | 0.962 | 0/200 | 0.000 | 200/200 | 0.998 | 0/200 |
| 4,096 B | 0.000 | 200/200 | 0.965 | 0/200 | 0.000 | 200/200 | 0.998 | 0/200 |

Scores are means. This example's JWT-shaped tokens (`example` claims and one random field) are not
the issue's, so its "before" JWT column is close to the issue's, not equal.
`long_secret_shaped_tokens_score_above_erks_threshold` in `apps/tot/tests/e2e.rs` pins a 2 KiB
JWT-shaped token and random tokens of 1 to 4 KiB at 0.10 or above. A value past the 4,096-byte
cap is read only up to it, so a longer token scores as its first 4 KiB do.

## What was trained

- **Data:** `datasets/secret-vs-not` version 1.1.0 (synthetic only; no real secret; see its
  datasheet). The dataset id is recorded in the model's `meta.dataset`.
- **Features:** the 54 string features of version 2 (the model's `feature_names` and
  `meta.features` record them; `tot-model` refuses a mismatch).
- **Model:** a linear model (`bias` plus `weights`, one per feature), 54 weights. The trainer's
  standardized weights are folded back to the raw feature scale, so the committed JSON needs no
  scaler at inference.
- **Hyperparameters:** full-batch logistic regression; features standardized to zero mean and unit
  variance for optimization only; Adam (`beta1` 0.9, `beta2` 0.999, `eps` 1e-8), learning rate
  0.05, 2000 epochs, L2 penalty 0.003 on the weights (not the bias; 0.01 until #108, see above); output written as `f64` with
  `margin_threshold` 0.0. The exact constants are at the top of `tools/train/secret/train.py`.
- **Not a decision:** the margin threshold and the cost ratio are [#13](https://github.com/tinkworks/tot/issues/13);
  until that is decided the model uses the default 0.0 and `tot eval` reports the full curves
  so a threshold can be chosen without retraining.

## Changing it

Changing an example, a feature value, or a hyperparameter changes the model file's id; update
this recipe's id and metric table, run `tot eval … --accept` to record the new baseline, and let
`tot gate` and review check the diff. Changing the feature set means a new `features::VERSION`
(`docs/features.md`), a retrain, and a new model id.
