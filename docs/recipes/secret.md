# Recipe: the secret-vs-not classifier

`models/secret.json` is tot's first model ([#11](https://github.com/tinkworks/tot/issues/11)):
a small linear model over tot's string features that says whether a candidate string is a
secret (`secret` or `not_secret`). It is the first of the `model file + recipe + eval report`
triples tot ships ([#33](https://github.com/tinkworks/tot/issues/33)); nothing Python runs at
inference time — `tot eval` and `tot-model` read the committed JSON file in Rust.

| | |
| --- | --- |
| Model file | `models/secret.json` |
| Model id | `sha256:5c3eb4ea3c12b416f595ef0ae622ee001265e330a52f8d1e01b1ed55e5139e5a` |
| Eval report / baseline | `models/secret.json.eval/report.json`, `models/secret.json.eval/baseline.json` |
| Dataset | `datasets/secret-vs-not` version 1.1.0, id `sha256:2153a96a17568ce0d4918717114699c54b2be155044a43f75d08f23196d35896` ([datasheet](../../datasets/secret-vs-not/DATASHEET.md)) |
| Features | `tot-string-features-v2` (`docs/features.md`) |
| Format | linear model, `format: 1`, `input_precision: "f64"`, `margin_threshold: 0.0` (open policy: [#13](https://github.com/tinkworks/tot/issues/13)) |

## Reproduce it

The two offline steps need only the repository's Rust toolchain and Python 3.11+ stdlib (no
third-party packages), and run from the repository root:

```bash
# 1. The feature vectors, with the same features::extract and Context keys tot eval uses.
cargo run -q -p tot --example extract_features -- datasets/secret-vs-not > /tmp/secret-features.jsonl

# 2. Full-batch logistic regression on standardized features: Adam, lr 0.05, 2000 epochs, L2 0.001.
python3 -I tools/train/secret/train.py /tmp/secret-features.jsonl models/secret.json
# prints: wrote models/secret.json (800 examples, 776 correct at threshold 0.0, 97.000%)
#         model id: sha256:5c3eb4ea3c12b416f595ef0ae622ee001265e330a52f8d1e01b1ed55e5139e5a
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

On the 800-example dataset (400 `secret`, 400 `not_secret`) at threshold 0:

| Metric | Value |
| --- | --- |
| precision | 0.974747 |
| recall | 0.965000 (386 of 400) |
| F1 | 0.969849 |
| ROC AUC | 0.995800 |
| PR AUC | 0.995615 |
| Brier | 0.026538 |

Threshold 0 is not erk's operating point: erk keeps a finding at a score of 0.10 or more (margin
about -2.2), and at 0.10 this model suppresses none of the 400 secrets and 328 of the 400
non-secrets. The password families of #111 cost precision at threshold 0 (0.991 before them):
a linear model over these features cannot keep every symbol password and suppress every
symbol-rich harmless value, and the data favors keeping.

The per-slice report and the full metrics are committed in
`models/secret.json.eval/baseline.json` (and `report.json`); `tot gate` re-evaluates every model
with a baseline in CI, so a retrain or threshold/dataset change must be accepted with
`tot eval … --accept` (a person's review). The report is on the training dataset: it shows the
model fits what it was trained on, not performance on real traffic. [On real text](#on-real-text)
has numbers for that. erk's own corpus and eval
(erk#23, erk#28) is where the classifier is measured for its production use.

## On real text

**On strings from real repositories the shipped model does much worse than on its own data.** At erk's
threshold it finds nearly every secret, but keeps 90.9% of the harmless strings too. Models trained on real
examples tell the two apart much better (AUC up to 0.847, not 0.604), but at that threshold they miss a
quarter of the secrets or more. **And they lose private keys**, so the shipped model stays
([below](#why-the-trees-are-not-shipped)). None is near the targets of
[#126](https://github.com/tinkworks/tot/issues/126) (keep 99% of the secrets, suppress 90% of the
others).

| Model | AUC | Found at 0 | Others flagged at 0 | Found at erk's | Others flagged at erk's |
| --- | --: | --: | --: | --: | --: |
| shipped (linear, synthetic) | 0.604 (0.391) | 67.1% | 53.0% | 99.5% | 90.9% |
| linear, synthetic | 0.475 (0.235) | 30.5% | 27.9% | 66.7% | 78.2% |
| trees, synthetic | 0.581 (0.286) | 48.4% | 37.8% | 79.2% | 69.8% |
| linear, real | 0.819 (0.397) | 51.6% | 9.8% | 73.0% | 25.7% |
| trees, real | 0.847 (0.568) | 50.5% | 8.9% | 62.8% | 22.0% |
| linear, real and synthetic | 0.810 (0.464) | 52.8% | 10.5% | 75.0% | 34.4% |
| trees, real and synthetic | 0.847 (0.630) | 54.0% | 9.3% | 77.5% | 31.8% |

Each number is the mean of 16 splits, the worst AUC in brackets. "Found" is the share of secrets
kept and "others flagged" the share of harmless strings kept, at threshold 0 and at erk's (a score of
0.10). The set is [`secret-real-text`](../../datasets/secret-real-text/DATASHEET.md) 3.0.0, built
locally: 3,263 strings that erk's entropy detector flags in 65 public repositories, and 1,912 made-up
secrets planted in the same documents. 2026-12-25, on `m3max-shared`, tot at `c7726b6`:

```bash
python3 -I tools/datasets/compare_secret_real_text.py target/release/tot ~/secret-real-text ~/compare
```

What to know before using these numbers:

- **The harmless strings are the hard ones**: only what erk's detector already flags is in the set. The
  share of all strings flagged is far lower.
- **The secrets are planted from a few templates**, the same in every repository. So a split leaves out
  of training the repositories it tests on (one of four parts, with no account in two of them), one family of
  secrets, the only one it tests on, and the synthetic families most like it (`KIN` in the script). The
  harmless words in lines such as `pw …` stay in, which may hold down the models trained on the synthetic
  set. Split by repository alone, trees trained on real text reach an AUC of 0.919 to 0.988: part of that is
  the templates.
- **The shipped model has an advantage**: it was trained on the whole synthetic set, so it has seen lines
  like those of every family.
- **A kind of secret the training lacks is lost.** No model trained on real examples finds one password in
  prose at threshold 0 when that family is left out, with the synthetic set or without; the shipped model
  finds 93.2%.
- The numbers of `secret-real-text` 2.0.0, where two repositories gave 97% of the harmless strings, were
  other splits of another set: don't compare them with these.

### Why the trees are not shipped

Of the 3,263 harmless strings, 603 are full lines of a PEM block (64 base64 characters, some after a
diff's `+` or `-`), mostly of certificates in tests. A line of a private key looks the
same. In a diff that shows no header, erk has only the classifier to go by. The same command prints what
each model keeps at erk's threshold, the means of the same splits, with 1,000 made-up key lines, each alone
in a diff (2026-12-25, `m3max-shared`):

| Model | Harmless PEM lines | Other harmless strings | Made-up key lines |
| --- | --: | --: | --: |
| shipped (linear, synthetic) | 99.3% | 89.0% | 100.0% |
| linear, synthetic | 84.6% | 77.2% | 87.2% |
| trees, synthetic | 50.7% | 74.4% | 44.3% |
| linear, real | 3.6% | 30.9% | 0.7% |
| trees, real | 2.5% | 26.3% | 0.0% |
| linear, real and synthetic | 10.1% | 40.5% | 12.7% |
| trees, real and synthetic | 4.3% | 38.1% | 0.0% |

A model can keep key lines only if its training has some, and then it keeps the certificate lines as well:
the gain has to come from the other harmless strings. On version 2.0.0 trees trained with made-up key lines
gained nothing there ([#211](https://github.com/tinkworks/tot/pull/211), where they were tried and not
shipped). `secret_model_suppresses_no_erk_shape_more_than_the_model_before_108` (e2e) holds the shipped
model to keeping key lines in a diff.

## Long values (#108), short quoted tokens and passwords (#111)

Until #108 the dataset had no secret longer than 256 bytes, and the model scored a high-entropy
token lower the longer it was: its length and class-count weights were negative, so past about
800 bytes erk's default policy (keep at 0.10 or above) suppressed random tokens. Version 1.1.0 of
the dataset adds four long secret families and five long non-secret families (lockfile and SRI
hashes, base64 data, UUID lists, data URIs; [datasheet](../../datasets/secret-vs-not/DATASHEET.md)),
and the model was retrained on it with L2 0.001 (was 0.01).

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

The second fix (`sha256:06e5a922…`) kept those tokens but suppressed about half of the symbol
passwords erk sees in plain text and on command lines (`pw <pw>`, `mysql -u root -p<pw>`):
the not-secret text and code families carried symbols and random words, while every password
secret sat behind a secret word (`password: `). Nothing measured it, and each fix pass had moved
the regression to a context no test looked at. So the check came first:
`secret_model_suppresses_no_erk_shape_more_than_the_model_before_108` (e2e) draws 100 values for
each of 27 line shapes (prose, markdown, command lines, connection strings, env, YAML, JSON,
TOML, Rust, Python and JS literals with and without a secret word, and bare) and 4 kinds (symbol
passwords of 14 to 24 bytes, alphanumeric tokens of 20 to 24 and of 32 to 64 bytes, hex of 32 to
64), scores them with the context erk passes, and fails when this model suppresses (below 0.10)
more than 3 of a shape's 100 more than the model before #108 (committed as
`apps/tot/tests/models/secret-1.0.0.json`). It also requires erk's own example passwords
(erk's `entropy.rs` docs and tests) to score 0.10 or more. It failed on `sha256:06e5a922…` for
12 symbol-password shapes (for example `pw <pw>` 6 → 54 of 100, `mysql -p<pw>` 2 → 61). The data
fix, with no feature change:

- `password_in_text`, `password_on_command_line` and `password_in_url`, labeled `secret`:
  random passwords (two or more of `!#$%&*?@^~`, a fifth alphanumeric, some hex on command lines)
  after prose, chat, command-line and `scheme://user:` prefixes with no secret word, and whole
  connection strings with symbol passwords.
- `symbolic_constant` and `words_in_text`, labeled `not_secret`: 64-bit hex constants and argon2
  PHC hashes, and ordinary words after the same prefixes (`pw reset`, `message = "hello world"`),
  so neither a symbol nor a prose prefix alone makes a value a secret.

L2 is now 0.001: on this data, at erk's 0.10 on the held-out set, 0.003 and 0.01 suppress as few
secrets (2 of 400) but fewer non-secrets (312 and 270 of 400, against 326), and over the five
repositories below 0.003 kept 9 more findings (certificate lines and base64 images), none a
secret. All three pass the shape check.

Precision (P) and recall (R) at threshold 0, by length bucket, for main's model
(`sha256:a9045641…`, L2 0.01, dataset 1.0.0), the second fix (`sha256:06e5a922…`, L2 0.003,
without the password families) and this one (`sha256:5c3eb4ea…`). "Held-out" is the generator
run with `--seed tot-secret-vs-not-heldout-v1` (dataset id `sha256:c163e399…`), which shares no
value with the training set; a quarter of its values are a training template with new letters
([datasheet](../../datasets/secret-vs-not/DATASHEET.md#how-it-was-built)). Measured 2026-12-21
with `tot eval MODEL DATASET --positive secret --slice source --slice length --format json`:

| Data | Slice | Rows | main P | main R | 06e5a922 P | 06e5a922 R | this P | this R |
| --- | --- | --: | --: | --: | --: | --: | --: | --: |
| 1.1.0 | all | 800 | 0.985 | 0.672 | 0.962 | 0.875 | 0.975 | 0.965 |
| held-out | all | 800 | 0.979 | 0.688 | 0.956 | 0.870 | 0.960 | 0.960 |
| held-out | 0–63 B | 492 | 0.991 | 0.813 | 0.954 | 0.820 | 0.953 | 0.946 |
| held-out | 64–255 B | 132 | 0.846 | 1.000 | 0.880 | 1.000 | 0.917 | 1.000 |
| held-out | 256–1023 B | 54 | 1.000 | 0.771 | 1.000 | 1.000 | 1.000 | 1.000 |
| held-out | 1024–4096 B | 122 | — | 0.000 | 0.969 | 0.969 | 0.985 | 0.985 |
| held-out | `quoted_token` | 20 | 1.000 | 0.350 | 1.000 | 0.900 | 1.000 | 0.750 |
| held-out | `password_in_text` | 20 | 1.000 | 0.100 | 1.000 | 0.050 | 1.000 | 0.950 |
| held-out | `password_on_command_line` | 20 | 1.000 | 0.150 | 1.000 | 0.150 | 1.000 | 0.750 |
| held-out | `password_in_url` | 20 | 1.000 | 0.900 | 1.000 | 0.500 | 1.000 | 1.000 |
| 1.0.0 | all | 480 | 1.000 | 0.992 | 0.996 | 0.983 | 0.988 | 0.988 |

At erk's operating point (suppress below 0.10) on the held-out set, main suppresses 77 of 400
secrets (10 of 278 under 64 bytes) and 294 of 400 non-secrets; the second fix 27 (26 short) and
325; this one 2 (2 short) and 326. On dataset 1.0.0 none of the three suppresses a secret, and they
suppress 211, 212 and 219 of its 240 non-secrets. Three 1.0.0 connection strings
(`s-connection_string-05`, `-11`, `-12`) score under 0.5 since the second fix and still do, but
above 0.10, so erk keeps them (its `connection-string-password` detector reports them anyway);
`0x0005` no longer scores as a secret. The held-out set comes from the same generator, with new
values in the same contexts: it shows the model is not memorizing values, not that it
generalizes to data made another way. The shape check and erk over real trees are that check:

| Model | All findings | high-entropy | Against main |
| --- | --: | --: | --- |
| none | 3,386 | 1,399 | |
| main (`sha256:a9045641…`) | 2,543 | 556 | |
| second fix (`sha256:06e5a922…`) | 2,644 | 657 | 114 new, 13 gone |
| this (`sha256:5c3eb4ea…`) | 2,663 | 676 | 128 new, 8 gone |

erk b202f08 with `--features tot-classifier`, `erk scan --diff --json` over `git diff` from the
empty tree of five public tinkworks repositories (mek, spectra, tot, erk, rust-build),
`ERK_CLASSIFIER_MODEL`/`ERK_CLASSIFIER_PIN`, 2026-12-21. The test values the first retrain
(`sha256:a60f0055…`) dropped, such as mek's `scrub.rs` and `daemon.rs` tokens, are kept. Against
the second fix this one keeps 28 more and drops 9. Kept: erk's two example passwords (true
positives), and, as main also kept them, 8 certificate lines, a SCRAM proof in a spectra test and
a git revision (`HEAD^1`); new false positives are 5 copies of the 64-bit constant
`0xBF58_476D_1CE4_E5B9`, 10 more spans of the argon2 test hashes and one 7-byte word (cheap for erk:
they redact public bytes). Dropped: 7 base64 PNG lines of tot's own dataset and 2 certificate
lines. Of the 128 new against main, 70 are one 32-byte random constant repeated in spectra's
Electron fixtures, 25 are certificate lines, 21 argon2 hash spans, 5 the 64-bit constant, 2 a
`ghp_` test key, 1 DER, 1 a word, and 3 are lines of 5-line PKCS#8 private keys in spectra's TLS
fixtures that main suppressed: true positives, as erk raises no `private-key-block` finding on
keys that short. The 8 gone are the 7 PNG lines and one malformed argon2 test hash.

The issue's table, rerun the same way (200 random tokens a length and kind in `token = "..."`,
context from `Context::around`, scored through `classify`; "suppressed" is erk's
`DecisionPolicy::DEFAULT`, a score below 0.10), measured 2026-12-21 on `m3max-shared` with
`cargo run -q --release -p tot --example length_scores -- models/secret.json 200`:

| Length | Random base64url: main | Suppressed | This | Suppressed | JWT-shaped: main | Suppressed | This | Suppressed |
| --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 256 B | 0.752 | 0/200 | 0.797 | 0/200 | 0.987 | 0/200 | 0.988 | 0/200 |
| 640 B | 0.219 | 0/200 | 0.863 | 0/200 | 0.885 | 0/200 | 0.993 | 0/200 |
| 768 B | 0.107 | 62/200 | 0.874 | 0/200 | 0.784 | 0/200 | 0.995 | 0/200 |
| 896 B | 0.051 | 200/200 | 0.890 | 0/200 | 0.641 | 0/200 | 0.996 | 0/200 |
| 1,024 B | 0.023 | 200/200 | 0.902 | 0/200 | 0.455 | 0/200 | 0.997 | 0/200 |
| 1,280 B | 0.004 | 200/200 | 0.922 | 0/200 | 0.159 | 0/200 | 0.998 | 0/200 |
| 2,048 B | 0.000 | 200/200 | 0.960 | 0/200 | 0.002 | 200/200 | 0.999 | 0/200 |
| 3,072 B | 0.000 | 200/200 | 0.982 | 0/200 | 0.000 | 200/200 | 1.000 | 0/200 |
| 4,096 B | 0.000 | 200/200 | 0.991 | 0/200 | 0.000 | 200/200 | 1.000 | 0/200 |

The same example's second table, short tokens in quoted literals with no secret word (200 a
length and line; alphanumeric for the first two, lower-case hex for the third):

| Length | `const BODY: &str = "…";` main | This | `"value": "…",` main | This | `let token = "…";` (hex) main | This |
| --: | --: | --: | --: | --: | --: | --: |
| 16 B | 0.381 (0) | 0.817 (0) | 0.382 (1) | 0.812 (1) | 0.372 (1) | 0.799 (2) |
| 20 B | 0.398 (0) | 0.793 (0) | 0.394 (0) | 0.804 (0) | 0.339 (1) | 0.736 (3) |
| 24 B | 0.410 (0) | 0.745 (0) | 0.412 (0) | 0.773 (0) | 0.339 (3) | 0.736 (0) |
| 32 B | 0.403 (0) | 0.687 (0) | 0.391 (0) | 0.674 (0) | 0.309 (0) | 0.674 (0) |
| 40 B | 0.393 (0) | 0.620 (0) | 0.401 (0) | 0.636 (0) | 0.268 (2) | 0.602 (3) |
| 48 B | 0.367 (0) | 0.537 (0) | 0.381 (0) | 0.565 (0) | 0.264 (1) | 0.614 (0) |
| 64 B | 0.334 (0) | 0.440 (0) | 0.347 (0) | 0.468 (0) | 0.246 (2) | 0.555 (1) |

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
of PNG and ICO files score 0.07 to 0.33 (11 of 22 kept), gzip base64 of 26 READMEs 0.10 to 0.64
(all kept), and 13 joined PEM certificate bodies 0.03 to 0.09 (none kept), scored with a line
prefix only, 2026-12-21, with this model; main's model scored all 61 under 0.05, the first
retrain 0.20 to 0.57. The generated long not-secrets differ
from long secrets mostly in their context, which erk does not pass in full. erk is not affected
today: its entropy detector skips tokens over 512 bytes (`MAX_TOKEN`) except base64 of PEM text,
and skips base64 that starts with a PNG, ICO, gzip or WOFF magic number. If erk raises
`MAX_TOKEN`, it needs its own exclusions for these first.

## What was trained

- **Data:** `datasets/secret-vs-not` version 1.1.0, 800 examples (synthetic only; no real
  secret; see its datasheet). The dataset id is recorded in the model's `meta.dataset`.
- **Features:** the 54 string features of version 2 (the model's `feature_names` and
  `meta.features` record them; `tot-model` refuses a mismatch).
- **Model:** a linear model (`bias` plus `weights`, one per feature), 54 weights. The trainer's
  standardized weights are folded back to the raw feature scale, so the committed JSON needs no
  scaler at inference.
- **Hyperparameters:** full-batch logistic regression; features standardized to zero mean and unit
  variance for optimization only; Adam (`beta1` 0.9, `beta2` 0.999, `eps` 1e-8), learning rate
  0.05, 2000 epochs, L2 penalty 0.001 on the weights (not the bias; 0.01 until #108, see above); output written as `f64` with
  `margin_threshold` 0.0. The exact constants are at the top of `tools/train/secret/train.py`.
- **Not a decision:** the margin threshold and the cost ratio are [#13](https://github.com/tinkworks/tot/issues/13);
  until that is decided the model uses the default 0.0 and `tot eval` reports the full curves
  so a threshold can be chosen without retraining.

## Changing it

Changing an example, a feature value, or a hyperparameter changes the model file's id; update
this recipe's id and metric table, run `tot eval … --accept` to record the new baseline, and let
`tot gate` and review check the diff. Changing the feature set means a new `features::VERSION`
(`docs/features.md`), a retrain, and a new model id.
