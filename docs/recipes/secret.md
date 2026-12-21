# Recipe: the secret-vs-not classifier

`models/secret.json` is tot's first model ([#11](https://github.com/tinkworks/tot/issues/11)):
a small linear model over tot's string features that says whether a candidate string is a
secret (`secret` or `not_secret`). It is the first of the `model file + recipe + eval report`
triples tot ships ([#33](https://github.com/tinkworks/tot/issues/33)); nothing Python runs at
inference time — `tot eval` and `tot-model` read the committed JSON file in Rust.

| | |
| --- | --- |
| Model file | `models/secret.json` |
| Model id | `sha256:06e5a92219f7cb77ddeb7bc0172481f4ddfc5f433975b82d2474f5060be1020c` |
| Eval report / baseline | `models/secret.json.eval/report.json`, `models/secret.json.eval/baseline.json` |
| Dataset | `datasets/secret-vs-not` version 1.1.0, id `sha256:28e51d709733a6e9eaa51bddcbc26ca10ecb5b3c5866c8a99da8d87e535fc3fb` ([datasheet](../../datasets/secret-vs-not/DATASHEET.md)) |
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
# prints: wrote models/secret.json (700 examples, 691 correct at threshold 0.0, 98.714%)
#         model id: sha256:06e5a92219f7cb77ddeb7bc0172481f4ddfc5f433975b82d2474f5060be1020c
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

On the 700-example dataset (340 `secret`, 360 `not_secret`) at threshold 0:

| Metric | Value |
| --- | --- |
| precision | 0.991098 |
| recall | 0.982353 (334 of 340) |
| F1 | 0.986706 |
| ROC AUC | 0.999314 |
| PR AUC | 0.999271 |
| Brier | 0.013730 |

The per-slice report and the full metrics are committed in
`models/secret.json.eval/baseline.json` (and `report.json`); `tot gate` re-evaluates every model
with a baseline in CI, so a retrain or threshold/dataset change must be accepted with
`tot eval … --accept` (a person's review). The report is on the training dataset: it shows the
model fits what it was trained on, not performance on real traffic. erk's own corpus and eval
(erk#23, erk#28) is where the classifier is measured for its production use.

## Long values (#108) and short quoted tokens (#111)

Until #108 the dataset had no secret longer than 256 bytes, and the model scored a high-entropy
token lower the longer it was: its length and class-count weights were negative, so past about
800 bytes erk's default policy (keep at 0.10 or above) suppressed random tokens. Version 1.1.0 of
the dataset adds four long secret families and five long non-secret families (lockfile and SRI
hashes, base64 data, UUID lists, data URIs; [datasheet](../../datasets/secret-vs-not/DATASHEET.md)),
and the model was retrained on it with L2 0.003 (was 0.01).

The first retrain (`sha256:a60f0055…`) learned that a quoted value with no secret word is not a
secret: every long not-secret family sat behind a quote (`"data": "`, `const WASM = "`), and no
secret did except behind a secret word. A short random token in `const BODY: &str = "..."` fell
from main's 0.33 to 0.42 to 0.07 to 0.10, below erk's 0.10. The fix is in the data (#111), and no
feature or class weight changed:

- `quoted_token`, labeled `secret`: short random alphanumeric or base64url tokens in quoted
  literals with no secret word, and hex only after one (`let token = "`). A scrubber cannot tell
  such a token from a key, and the classifier is there to suppress only what it can tell is
  harmless.
- `quoted_hex_data`, labeled `not_secret`: hex of bytes or of text in quoted literals with no
  secret word (DER, recorded tool output), and 64-byte base64 certificate lines with no prefix.
  Without it, a first version of `quoted_token` (hex in any quote) made erk keep 534 more
  high-entropy findings than main on the trees below, almost all DER, hex dumps and certificate
  lines.
- Some long not-secrets are unquoted, a quarter have no path (erk passes none), some digests are
  quoted or upper-case, and some `public_key_pem` values are one certificate line.

L2 stays 0.003: on the same data, 0.01 missed two more held-out secrets and scored 16-byte quoted
tokens lower (0.63 against 0.68), and 0.001 differed by one held-out example but let erk suppress
1 of 200 16-byte `"value": "…"` tokens.

Precision (P) and recall (R) at threshold 0, by length bucket, for main's model
(`sha256:a9045641…`, L2 0.01, dataset 1.0.0), the first retrain and this one
(`sha256:06e5a922…`). "Held-out" is the generator run with `--seed tot-secret-vs-not-heldout-v1`
(dataset id `sha256:7abf3906…`), which shares no value with the training set (the generator checks;
26 near-duplicates, mostly short numbers; [datasheet](../../datasets/secret-vs-not/DATASHEET.md#how-it-was-built)).
Measured 2026-12-21 with `tot eval MODEL DATASET --positive secret --slice source --slice length --format json`:

| Data | Slice | Rows | main P | main R | first P | first R | this P | this R |
| --- | --- | --: | --: | --: | --: | --: | --: | --: |
| 1.1.0 | all | 700 | 0.996 | 0.735 | 0.997 | 0.935 | 0.991 | 0.982 |
| held-out | all | 700 | 0.992 | 0.741 | 0.991 | 0.935 | 0.988 | 0.982 |
| held-out | 0–63 B | 402 | 0.995 | 0.932 | 0.990 | 0.905 | 0.991 | 0.982 |
| held-out | 64–255 B | 122 | 0.952 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| held-out | 256–1023 B | 54 | 1.000 | 0.771 | 1.000 | 1.000 | 1.000 | 1.000 |
| held-out | 1024–4096 B | 122 | — | 0.000 | 0.985 | 0.985 | 0.969 | 0.969 |
| held-out | `quoted_token` | 20 | 1.000 | 0.350 | 1.000 | 0.050 | 1.000 | 0.900 |
| 1.0.0 | all | 480 | 1.000 | 0.992 | 1.000 | 0.992 | 0.996 | 0.983 |

At erk's operating point (suppress below 0.10) on the held-out set, main suppresses 69 of 340
secrets (2 of 220 under 64 bytes) and 280 of 360 non-secrets; the first retrain 13 (13 short) and
305; this one 1 (0 short) and 310. Held-out `quoted_token` values are kept 18/20 by main, 7/20 by
the first retrain and 20/20 by this one. The held-out set comes from the same generator, with new
values in the same contexts: it shows the model is not memorizing values, not that it
generalizes to data made another way. erk over real trees is that check:

| Model | All findings | high-entropy | Against main |
| --- | --: | --: | --- |
| none | 3,386 | 1,399 | |
| main (`sha256:a9045641…`) | 2,543 | 556 | |
| first retrain (`sha256:a60f0055…`) | 2,504 | 517 | 6 new, 45 gone |
| this (`sha256:06e5a922…`) | 2,644 | 657 | 114 new, 13 gone |

erk b202f08 with `--features tot-classifier`, `erk scan --diff --json` over `git diff` from the
empty tree of five public tinkworks repositories (mek, spectra, tot, erk, rust-build),
`ERK_CLASSIFIER_MODEL`/`ERK_CLASSIFIER_PIN`, 2026-12-21. The test values the first retrain
dropped (for example mek's `scrub.rs` and `daemon.rs` tokens) are kept again. Of the 114 new
findings, 70 are one 32-byte random constant repeated in spectra's Electron fixtures, 30 are
certificate lines, 11 argon2 hashes in tests, 2 a `ghp_` test key, 1 DER; the 13 gone are 8
certificate lines, erk's own example passwords and two lines of code.

The issue's table, rerun the same way (200 random tokens a length and kind in `token = "..."`,
context from `Context::around`, scored through `classify`; "suppressed" is erk's
`DecisionPolicy::DEFAULT`, a score below 0.10), measured 2026-12-21 on `m3max-shared` with
`cargo run -q --release -p tot --example length_scores -- models/secret.json 200`:

| Length | Random base64url: main | Suppressed | This | Suppressed | JWT-shaped: main | Suppressed | This | Suppressed |
| --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 256 B | 0.752 | 0/200 | 0.995 | 0/200 | 0.987 | 0/200 | 0.999 | 0/200 |
| 640 B | 0.219 | 0/200 | 0.995 | 0/200 | 0.885 | 0/200 | 1.000 | 0/200 |
| 768 B | 0.107 | 62/200 | 0.996 | 0/200 | 0.784 | 0/200 | 1.000 | 0/200 |
| 896 B | 0.051 | 200/200 | 0.996 | 0/200 | 0.641 | 0/200 | 1.000 | 0/200 |
| 1,024 B | 0.023 | 200/200 | 0.996 | 0/200 | 0.455 | 0/200 | 1.000 | 0/200 |
| 1,280 B | 0.004 | 200/200 | 0.996 | 0/200 | 0.159 | 0/200 | 1.000 | 0/200 |
| 2,048 B | 0.000 | 200/200 | 0.997 | 0/200 | 0.002 | 200/200 | 1.000 | 0/200 |
| 3,072 B | 0.000 | 200/200 | 0.997 | 0/200 | 0.000 | 200/200 | 1.000 | 0/200 |
| 4,096 B | 0.000 | 200/200 | 0.997 | 0/200 | 0.000 | 200/200 | 1.000 | 0/200 |

The same example's second table, short tokens in quoted literals with no secret word (200 a
length and line; alphanumeric for the first two, lower-case hex for the third):

| Length | `const BODY: &str = "…";` main | This | `"value": "…",` main | This | `let token = "…";` (hex) main | This |
| --: | --: | --: | --: | --: | --: | --: |
| 16 B | 0.381 (0) | 0.676 (0) | 0.382 (1) | 0.674 (0) | 0.372 (1) | 0.877 (0) |
| 20 B | 0.398 (0) | 0.721 (0) | 0.394 (0) | 0.710 (0) | 0.339 (1) | 0.848 (0) |
| 24 B | 0.410 (0) | 0.745 (0) | 0.412 (0) | 0.753 (0) | 0.339 (3) | 0.855 (0) |
| 32 B | 0.403 (0) | 0.782 (0) | 0.391 (0) | 0.767 (0) | 0.309 (0) | 0.832 (0) |
| 40 B | 0.393 (0) | 0.798 (0) | 0.401 (0) | 0.805 (0) | 0.268 (2) | 0.806 (0) |
| 48 B | 0.367 (0) | 0.789 (0) | 0.381 (0) | 0.807 (0) | 0.264 (1) | 0.809 (0) |
| 64 B | 0.334 (0) | 0.779 (0) | 0.347 (0) | 0.796 (0) | 0.246 (2) | 0.797 (0) |

Mean scores, with the count of 200 erk suppresses in brackets. The first retrain suppressed 129
to 163 of 200 in every cell of the two alphanumeric columns and 86 to 125 in the hex one. This
example's JWT-shaped tokens (`example` claims and one random field) are not the issue's, so its
main JWT column is close to the issue's, not equal.
`long_secret_shaped_tokens_score_above_erks_threshold` in `apps/tot/tests/e2e.rs` pins a 2 KiB
JWT-shaped token and random tokens of 1 to 4 KiB at 0.10 or above, and
`short_tokens_in_neutral_quoted_literals_score_above_erks_threshold` pins 168 short tokens in the
three lines above. A value past the 4,096-byte cap is read only up to it, so a longer token
scores as its first 4 KiB do.

**Known limit: real long blobs score as kept.** Real long not-secrets that the generator did not
make, over 512 bytes, from files tracked in public tinkworks repositories: 22 base64 data URIs
of PNG and ICO files score 0.22 to 0.29, gzip base64 of 26 READMEs 0.50 to 0.67, and 11 of 13
joined PEM certificate bodies 0.10 to 0.17 (scored with a line prefix only, 2026-12-21; main's
model scored all 61 under 0.05, the first retrain 0.20 to 0.57). The generated long not-secrets differ
from long secrets mostly in their context, which erk does not pass in full. erk is not affected
today: its entropy detector skips tokens over 512 bytes (`MAX_TOKEN`) except base64 of PEM text,
and skips base64 that starts with a PNG, ICO, gzip or WOFF magic number. If erk raises
`MAX_TOKEN`, it needs its own exclusions for these first.

## What was trained

- **Data:** `datasets/secret-vs-not` version 1.1.0, 700 examples (synthetic only; no real
  secret; see its datasheet). The dataset id is recorded in the model's `meta.dataset`.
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
