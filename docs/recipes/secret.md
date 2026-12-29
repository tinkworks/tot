# Recipe: the secret-vs-not classifier

`models/secret.json` is tot's first model ([#11](https://github.com/tinkworks/tot/issues/11)): 100
small trees over tot's string features that say whether a candidate string is a secret (`secret` or
`not_secret`). Until 2026-12-25 it was a linear model trained on synthetic examples alone, now
`apps/tot/tests/models/secret-1.1.0.json` ("the linear model" below). It is the first of the `model
file + recipe + eval report` triples tot ships ([#33](https://github.com/tinkworks/tot/issues/33));
nothing Python runs at inference time.

| | |
| --- | --- |
| Model file | `models/secret.json` |
| Model id | `sha256:3438e87fd98098bb0afb29af4ae05d41bf19b73f86d35d249b66c710ef348499` |
| Recipe | [`models/recipes/secret-real-trees.json`](../../models/recipes/secret-real-trees.json) |
| Trained on | `secret-train` 1.2.0, id `sha256:2ea4e95f7315a7796a8f661009d3cb5bcec544d8bd605b181dc0b8a55d45e797`, built locally: real public text and synthetic examples ([below](#what-was-trained)) |
| Eval report / baseline | `models/secret.json.eval/report.json`, `models/secret.json.eval/baseline.json`, on `datasets/secret-vs-not` 1.1.0 ([datasheet](../../datasets/secret-vs-not/DATASHEET.md)) |
| Features | `tot-string-features-v4` (`docs/features.md`) |
| Format | trees, `format: 1`, `input_precision: "f64"`, `margin_threshold: 0.0` (open policy: [#13](https://github.com/tinkworks/tot/issues/13)) |

## Reproduce it

Real text is never committed, so CI can't rebuild this model. It is trained on `secret-real-text` 3.0.0, and
`gen_secret_train.py` refuses any other version. The script at `4f8b5bf` builds that one, once its `MAX_REPO_KIB`
is raised to `384 << 10` (one repository has outgrown it on GitHub; the bytes stay the same). With it built as the
[datasheet](../../datasets/secret-real-text/DATASHEET.md#rebuilding-it) says, outside every repository:

```bash
python3 -I tools/datasets/gen_secret_train.py ~/secret-real-text ~/secret-train
# 9794 examples, sha256:2ea4e95f7315a7796a8f661009d3cb5bcec544d8bd605b181dc0b8a55d45e797
tot train models/recipes/secret-real-trees.json ~/secret-train --out ~/secret.json --allow-real
# model id: sha256:3438e87fd98098bb0afb29af4ae05d41bf19b73f86d35d249b66c710ef348499
```

The same recipe and data give the same bytes on every platform. The model may be committed, though its
data may not: it holds feature names, thresholds and leaves, never a piece of a string, which a test
(e2e) checks. The CI logs `secret-real-text` reads are gone by 2027-03-22; after that the set, and so this
model, can only be rebuilt from a kept copy.

The linear model is still rebuilt in CI, from the committed dataset (`scripts/ci/check-generated.sh`, also
`make generated`):

```bash
cargo run -q -p tot --example extract_features -- --features tot-string-features-v2 datasets/secret-vs-not > /tmp/secret-features.jsonl
python3 -I tools/train/secret/train.py /tmp/secret-features.jsonl /tmp/secret-1.1.0.json
```

## What was trained

`tools/datasets/gen_secret_train.py` puts together, with the same bytes every time:

- **`secret-real-text` 3.0.0**, all 5,175 examples: strings that erk's entropy detector flags in public
  repositories, and made-up secrets planted in the same documents.
- **`secret-vs-not`** as erk would show it, with no name and no path (800), and once more, with them, the
  711 examples that have one, or the model would never read a name or a path.
- **3,108 made-up examples** where the real ones alone teach the wrong thing:
  - Lines of private keys (1,180), as a line of a certificate looks the same: random ones of 64, 70 and 76
    base64 characters, and those that hold the private part in seven layouts of key file (`ssh-keygen`'s and
    openssl's), which also hold names, lengths and zeros.
  - Long tokens and passwords (760), of 65 to 512 and 25 to 100 bytes, on 16 kinds of line. The planted
    secrets of the real set end at 65 bytes and its harmless strings do not, so without these the model
    learns that any longer value is harmless.
  - Other keys, tokens and passwords alone on a line (360), passwords with symbols in literals with no secret
    word (160), long passwords after `mysql -p` (56), and hex (20).
  - Tokens after a word for a digest or a version, of no digest's length (240). In the real text only digests
    come after one, so without these the word alone makes a token harmless.
  - Passwords with `-`, `_`, `.` and the like (160), which also join the words of a harmless name or path.
  - Secrets that hold pieces of words (172), which in the real text only harmless strings do: passwords of two or
    three words (60), random tokens after the name of what they are for (64), credentials in base64 (24) and
    tokens after ids in a path (24). Without these, version 4's `value_letters_per_token` loses such secrets.

## Evaluate it

```bash
cargo run -q -p tot -- eval models/secret.json datasets/secret-vs-not \
    --positive secret --slice source --slice length --format text
```

Secrets found and harmless strings flagged, of 400 each, on 2026-12-26. "Held out" is the same generator
with another seed (`--seed tot-secret-vs-not-heldout-v1`), which no model was trained on. "As erk shows
them" leaves out the name and the path, which erk doesn't pass.

| Data | Threshold | Linear: found | Linear: flagged | Trees: found | Trees: flagged |
| --- | --- | --: | --: | --: | --: |
| `secret-vs-not` | 0 | 386 | 10 | 397 | 17 |
| `secret-vs-not` | erk's | 400 | 72 | 400 | 70 |
| held out | 0 | 384 | 16 | 394 | 26 |
| held out | erk's | 398 | 74 | 397 | 77 |
| held out, as erk shows them | 0 | 359 | 42 | 385 | 49 |
| held out, as erk shows them | erk's | 387 | 196 | 397 | 156 |

erk's threshold is a score of 0.10 (margin about -2.2): it keeps a finding at or above that. On the
line shapes erk scans ([below](#long-values-108-short-quoted-tokens-and-passwords-111)) the linear model
suppresses 2,856 of 14,700 made-up secrets there, and the trees 716. All but 1 of those 716 are hex. Of 2,900
tokens of 65 to 512 bytes the linear model suppresses 1,611, and the trees none.

At threshold 0 the trees flag more: on the held-out set 5 of `quoted_hex_data`, 7 of `public_key_pem` (none
before) and 8 of `symbolic_constant` (2 before). `tot gate` evaluates
every model with a baseline in CI, so a new model, threshold or dataset must be accepted with
`tot eval … --accept` (a person's review). The baseline is on examples the model was trained on: it shows that
the model fits them, not how it does on real text.
erk's own corpus and eval (erk#23, erk#28) is where the classifier is measured for its production use.

## On real text

**On 52 repositories no model was trained on, the trees keep 67% of the harmless strings at erk's threshold,
and the linear model 97%.** Both find nearly every planted secret. The repositories are
[`unseen.tsv`](../../datasets/secret-real-text/unseen.tsv): the next two by stars for each language and license
of `sources.tsv`. 37 of them gave 2,201 harmless strings, with 1,457 planted secrets (2026-12-26, `m3max-shared`):

| Model | Threshold | Secrets found, of 1,457 | Harmless kept, of 2,201 | ROC AUC |
| --- | --- | --: | --: | --: |
| linear | erk's | 1,435 (98.5%) | 2,133 (96.9%) | 0.597 |
| trees | erk's | 1,454 (99.8%) | 1,475 (67.0%) | 0.939 |
| linear | 0 | 970 (66.6%) | 1,176 (53.4%) | |
| trees | 0 | 1,446 (99.2%) | 880 (40.0%) | |

The set and the numbers above are from the script as it was at 3.0.0: run the command below on a checkout of
`4f8b5bf`. A later version leaves more values out and gives another id.

```bash
python3 -I tools/datasets/gen_secret_real_text.py --work ~/tot-real-text-work \
    --sources datasets/secret-real-text/unseen.tsv ~/unseen
# 3658 examples, sha256:8013a7ba64bc5ecf753c605284374109b98144a1b5b5a359f1e5336b63b7cd89
tot eval models/secret.json ~/unseen --positive secret --allow-real --threshold=-2.1972245773362196
```

The first trees shipped, on version 2 of the features, kept 85% (1,872), and those on version 3 68% (1,506): most
of that gain was in two accounts, one of them a file with a SHA-512 on each line.

Version 4 is more about secrets than about harmless strings. The trees suppress 135 strings that those before kept,
and keep 104 that those before suppressed. The mean of the 37 accounts went from 59% to 57%: 12 keep fewer of their
strings, 13 the same and 12 more. That is little more than chance: trained five times on a random 90% of the examples,
the recipe before kept 69.2% (standard deviation 0.7) and this one 67.0% (1.3). The same examples without the new feature kept
72.6% (1.3): the made-up secrets with words cost harmless strings, and the feature pays for them. What they bring, as the share of
400 made-up secrets a kind that the trees keep at erk's threshold, with a seed not looked at before:

| Secrets | Trees before | These trees |
| --- | --: | --: |
| password of words, no secret word on its line | 73% | 100% |
| the same with digits and signs for letters | 81% | 84% |
| passphrase, no secret word on its line | 34% | 67% |
| token a person chose, no secret word on its line | 7% | 34% |
| random token after a prefix of words | 93% | 99% |
| random token of letters alone | 79% | 99% |
| JSON with a password, in base64 | 73% | 86% |

Beside a secret word both keep all of the first four. No kind of the 25 tried was kept less often. How many
made-up examples to add was chosen with other seeds of the same kinds.

**On 104 more repositories, looked at once after the model was finished, the gain in harmless strings is chance.**
[`fresh.tsv`](../../datasets/secret-real-text/fresh.tsv) has the next four by stars for each language and license; 75 accounts
gave 2,195 harmless strings, with 1,277 planted secrets (2026-12-26, `m3max-shared`):

| Model | Threshold | Secrets found, of 1,277 | Harmless kept, of 2,195 | ROC AUC |
| --- | --- | --: | --: | --: |
| trees before | erk's | 1,277 | 1,430 (65.1%) | 0.955 |
| these trees | erk's | 1,277 | 1,409 (64.2%) | 0.955 |
| trees before | 0 | 1,268 | 701 (31.9%) | |
| these trees | 0 | 1,269 | 753 (34.3%) | |

At erk's threshold 18 accounts keep fewer of their strings, 40 the same and 17 more. With the accounts drawn again at
random, 95% of the draws keep 53% to 75%. The set was built with the command above in 75 parts and then joined, so its id is not
one that a single run gives.

**The secrets found there say little**: they are planted from the templates the trees were trained on. The
comparison below leaves the template out as well, and there the trees find 99.2% and the linear model 99.5%.
So the targets of [#126](https://github.com/tinkworks/tot/issues/126) (keep 99% of the secrets, suppress 90% of
the others) are still far. The trees keep 98% of the 548 lines of 64 base64 characters,
mostly of certificates, on purpose, and 57% of the other harmless strings.

### Context did not help

**In this trial, the line's key name, the file's kind, whether the value repeats in the file and digests nearby did
not lower the harmless strings kept without losing secrets** ([#127](https://github.com/tinkworks/tot/issues/127)).
So the model reads none of them from erk, and erk passes no name and no path.

Kept and found are at erk's threshold. "Found in the same places" is random secrets put where the harmless strings
of the 52 repositories stood, with all of their context. "New kind" is secrets of a family left out of training, on
the 16 splits below, with the worst single run in brackets. Unlike below, the secrets tested there repeat as often
as harmless strings do, which matters only to the rows that read repeats.

| Model | Harmless kept, 52 repositories | Harmless kept, 104 fresh | Found in the same places | New kind found |
| --- | --: | --: | --: | --: |
| **this recipe** | 67.0% | 64.2% | 100% | 99.2% (97%) |
| trees, no context, strict examples | 65.4% | 65.0% | 100% | 99.9% (99%) |
| trees, all context, as the data comes | 13.4% | 15.0% | 27.8% | 54.9% (40%) |
| trees, all context, lent | 64.2% | 64.4% | 99.9% | 91.5% (27%) |
| trees, all context, strict | 65.6% | 66.2% | 100% | 99.8% (99%) |
| ... key name alone, strict | 66.4% | 65.3% | 100% | 99.8% (98%) |
| ... file kind alone, no test or doc path, strict | 65.7% | 65.8% | 100% | 99.8% (99%) |
| ... repeats alone, strict | 65.7% | 65.0% | 100% | 99.8% (98%) |
| ... digests nearby alone, strict | 65.4% | 65.3% | 100% | 99.8% (99%) |
| linear, no context, strict examples | 70.3% | 72.4% | 100% | 99.9% (99%) |
| linear, all context, strict | 71.4% | 72.1% | 99.9% | 99.8% (98%) |

- **As the data comes, context looks like the answer and is a trap.** 46% of the harmless strings of all three sets
  repeat in their document, and no planted secret does, since each was made up once. The trees learn that, and then
  lose 72% of the secrets that stand where a harmless string stood, and 96% of random key lines put where a PEM line
  stood.
- **Lent**: planted secrets repeat as often as harmless strings do, and half of the made-up examples get the path,
  repeats and digests of a harmless string. Almost all of the gain is gone, and the trees lose kinds of secret they
  have not seen.
- **Strict**: also 1,000 random secrets where harmless strings of the training repositories stood. This says that a
  secret may be anywhere, which by design leaves context little to say; "lent" is the fairer test of it. Trees with
  and without context then keep the same share, to within a point or two.
- Lent and strict also hide the path, repeats and digests of a random 30% of the real rows.
- **The main limit**: every secret here is made up. Where real secrets stand, and how often they repeat, was not
  measured.
- **Test and documentation paths** never clear a string by themselves (owner's decision, 2026-12-26). In the strict
  trees with all context a test path alone lost 0.5% of the secrets, and in the linear model 1.8%. So those two
  would have to stay out of any model that reads the file's kind.

2026-12-27, on `m3max-shared`. The path, the repeats and the digests (within 2 KiB) come from the whole document,
the name from the line. This was a trial, and its scripts are not in this repository, nor are the features for
repeats, digests and four of the file kinds (certificate, data, generated, checksum). The trees are from a copy of
tot's trainer that gives this recipe's counts on both sets exactly; the linear models are from scikit-learn. Each
row but the first is the mean of three draws of its examples. The fresh set has now been looked at twice.

### By repository and by kind of secret

| Model | AUC | Found at 0 | Others flagged at 0 | Found at erk's | Others flagged at erk's |
| --- | --: | --: | --: | --: | --: |
| the linear model shipped before | 0.604 (0.391) | 67.1% | 53.0% | 99.5% | 90.9% |
| linear, synthetic | 0.475 (0.235) | 30.5% | 27.9% | 66.7% | 78.2% |
| trees, synthetic | 0.581 (0.286) | 48.4% | 37.8% | 79.2% | 69.8% |
| linear, real | 0.819 (0.397) | 51.6% | 9.8% | 73.0% | 25.7% |
| trees, real | 0.847 (0.568) | 50.5% | 8.9% | 62.8% | 22.0% |
| linear, real and synthetic | 0.810 (0.464) | 52.8% | 10.5% | 75.0% | 34.4% |
| trees, real and synthetic | 0.847 (0.630) | 54.0% | 9.3% | 77.5% | 31.8% |
| **this recipe** | 0.817 (0.508) | 78.4% | 37.0% | 99.2% | 58.4% |

Each number is the mean of 16 splits, the worst AUC in brackets. "Found" is the share of secrets
kept and "others flagged" the share of harmless strings kept, at threshold 0 and at erk's. The set is
[`secret-real-text`](../../datasets/secret-real-text/DATASHEET.md) 3.0.0, built locally: 3,263 strings that
erk's entropy detector flags in 65 public repositories, and 1,912 made-up secrets planted in the same
documents. "Synthetic" is `secret-vs-not` as erk shows it. 2026-12-25 (this recipe 2026-12-26), on `m3max-shared`:

```bash
python3 -I tools/datasets/compare_secret_real_text.py target/release/tot ~/secret-real-text ~/compare
```

What to know before using these numbers:

- **The harmless strings are the hard ones**: only what erk's detector already flags is in the set. The
  share of all strings flagged is far lower.
- **The secrets are planted from a few templates**, the same in every repository. So a split leaves out
  of training the repositories it tests on (one of four parts, with no account in two of them), one family of
  secrets, the only one it tests on, and the synthetic families most like it (`KIN` and `MADE_UP_KIN` in the
  script). The harmless words in lines such as `pw …` stay in, which may hold down the models trained on the
  synthetic set. Split by repository alone, trees trained on real text reach an AUC of 0.919 to 0.988: part of
  that is the templates.
- **These are not the shipped model**: each is trained by its recipe on part of the data.
- **The linear model shipped before has an advantage**: it was trained on the whole synthetic set, so it has
  seen lines like those of every family.
- **The mix was chosen with these splits**, from about 30 variants, so its row is a little too good. The unseen
  repositories were looked at for the last ten. Four without the long values and key files kept 62% to 64% of the
  harmless strings, but lost most secrets over 70 bytes, among them private keys as `ssh-keygen` wraps them ([#215](https://github.com/tinkworks/tot/pull/215)). The six with them kept 80% to 85%.
  The features of version 3 were chosen the same way, from about 30 variants, so 68% is a little too good too. Two
  were left out for the secrets they lost: how many lines nearby are base64 (keeps 39%, but loses 15% of the lines of
  real key files shown whole) and whether the value repeats nearby (loses 20% of secrets that do).
  The feature of version 4, its list and its examples were chosen the same way, from about 25 variants.
- **A kind of secret the training lacks is found less often.** With literals that have no secret word left out,
  this recipe finds 55.6% of them at threshold 0; the linear model, which was trained on such lines, 69.9%.

### Private keys

Of the 3,263 harmless strings, 603 are full lines of a PEM block (64 base64 characters, some after a
diff's `+` or `-`), mostly of certificates in tests. A line of a private key looks the
same. In a diff that shows no header, erk has only the classifier to go by. A first tree model lost most such
lines and was not shipped ([#211](https://github.com/tinkworks/tot/pull/211)). The same command prints what
each model keeps at erk's threshold, the means of the same splits, with 1,002 made-up key lines of 64, 70
and 76 characters, each alone in a diff:

| Model | Harmless PEM lines | Other harmless strings | Made-up key lines |
| --- | --: | --: | --: |
| the linear model shipped before | 99.3% | 89.0% | 98.7% |
| linear, synthetic | 84.6% | 77.2% | 80.6% |
| trees, synthetic | 50.7% | 74.4% | 37.2% |
| linear, real | 3.6% | 30.9% | 2.3% |
| trees, real | 2.5% | 26.3% | 0.5% |
| linear, real and synthetic | 10.1% | 40.5% | 9.8% |
| trees, real and synthetic | 4.3% | 38.1% | 0.5% |
| **this recipe** | 99.3% | 46.8% | 100.0% |

A model keeps key lines only if its training has some, and then it keeps the certificate lines as well: the
gain is in the other harmless strings. The shipped trees keep all 1,002 key lines, and the linear model 989.
`secret_model_suppresses_no_erk_shape_more_than_the_model_before_108` (e2e) holds the model to keeping them.

Key files are not all random. Of the lines that hold the private part of 60 made-up files a layout (Ed25519,
ECDSA P-256 and RSA by `ssh-keygen`; SEC1 and PKCS#8 by openssl), each alone and among its neighbors, the trees
keep every one, and the linear model loses 1.6% to 2.2% of RSA's.
What the trees lose of real files is the last line, when the key has a short comment or none. Of 90 RSA keys of
2,048 to 4,096 bits by OpenSSH 10.3 `ssh-keygen` (2026-12-26), each line counted twice, after `+` and after `-`, they lose 6 of the 30 last
lines with no comment (20 to 24 characters, 8 to 12 bytes of one prime), 6 of the 90 with one of 1 to 6 characters, and
none of the 60 with one of 9 or 14; the default is `user@host`. They keep all 6,120 full lines after the first,
and the linear model keeps every last line.

Hex alone on a line of a diff reads as a digest: of 392 made-up values of 33 to 63 digits, of no digest's length, the trees keep 96%
(those before 59%). Hex longer than 72 digits with no secret word on its line both suppress most of the time.

## Long values (#108), short quoted tokens and passwords (#111)

This section is about the linear models, up to the one shipped until 2026-12-25; "this" and "this model"
are that one. The tests named here pass with the trees too.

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

## How the linear model was trained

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
  until that is decided both models use the default 0.0 and `tot eval` reports the full curves
  so a threshold can be chosen without retraining.

## Changing it

Changing an example, a feature value, or a hyperparameter changes the model file's id; update
this recipe's id and metric table, run `tot eval … --accept` to record the new baseline, and let
`tot gate` and review check the diff. Changing the feature set means a new `features::VERSION`
(`docs/features.md`), a retrain, and a new model id.
