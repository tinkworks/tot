# Decisions and explanations

Every tot model answers with a decision that explains itself: the features, the score and the
threshold (a rule in [AGENTS.md](../AGENTS.md)). This page says what a decision and its explanation
contain. The `Model` trait and these types are in `crates/tot-model` (`src/decision.rs`), from
[#4](https://github.com/tinkworks/tot/issues/4); the arithmetic they describe is
[model-format.md](model-format.md#evaluation).

## The `Model` trait

A model takes typed features and returns a `Decision`, or an `EvalError` when it cannot decide the
input:

```rust
pub trait Model {
    type Input: ?Sized;
    fn decide(&self, input: &Self::Input) -> Result<Decision, EvalError>;
}
```

- A loaded tot-format file, `LoadedModel`, takes `[f64]`: one value per feature, NaN for a missing
  value.
- A model with named features takes its own struct and maps each field to the file's features, in
  their order, before it calls the `LoadedModel` inside (the toy model below).

Every implementation follows two rules:

- **Deterministic.** The same model and input give the same decision, bit for bit, on every
  platform: no clock, no randomness, no state between calls, one fixed order of addition, no fused
  multiply-add. That is the rule for linear and tree models, the only kinds there are today. An
  embedding or language model will give the same decision on one machine and build
  ([decision 0002](decisions/0002-language-models.md)).
- **Never panics.** An input the model cannot decide is an `EvalError`: a wrong number of
  features, an infinity (or, under `input_precision` `"f32"`, a value that rounds to one), a
  missing value given to a linear model, or a margin that overflows.

`LoadedModel::margin` gives the raw margin alone, with no allocation, for hot paths and benchmarks.
It is a score, not a decision, and is not part of the trait.

## What a decision contains

| Accessor | What it is |
| --- | --- |
| `margin()` | The raw margin: the explanation summed in its order. |
| `margin_threshold()` | The threshold it was compared with (the file's `margin_threshold`). |
| `positive()` | `margin >= margin_threshold`. |
| `explanation()` | Every term the margin was summed from. |
| `drivers(k)` | The `k` features that drove the decision most. |

A `Decision` has no public fields and one constructor, `Decision::new(explanation, threshold)`,
which computes the margin from the explanation. So a decision always has an explanation, and the
explanation always adds up to the margin bit for bit. `Decision::new` refuses an explanation with no
terms, a threshold that is not finite, and terms whose sum is not finite.

## What an explanation contains

The explanation keeps every term; nothing is dropped or rounded.

- **Linear:** the bias, and each feature's contribution `weights[i] * x[i]`, with `x[i]` read at the
  input precision, exactly as it was added. The bias plus the contributions, in feature order, is
  the margin.
- **Trees:** the base score, and for each tree, in file order, its path: each split taken (its
  node, feature, threshold, the input's value as compared, and the side it went), then the leaf it
  ended at and the leaf's value. The base score plus each tree's leaf value, in tree order, is the
  margin.

- **Retrieval** (not built yet, [decision 0002](decisions/0002-language-models.md)): a decision made
  with retrieval will also show the past decisions it used and the similarity of each to the input.
  They can hold private text, which tot's rules keep out of logs.

Feature names are the file's `feature_names`, by index (`LoadedModel::feature_name`).

## Drivers

`drivers(k)` ranks the features that drove a decision, most first:

- **Linear:** each feature with a nonzero contribution, by the contribution's size (its absolute
  value), with its signed contribution.
- **Trees:** each feature tested on the paths taken, by how many splits tested it. Trees store no
  value on internal nodes, so this ranks by split count, which is exact and cheap. `Classifier` divides
  the margin among the features instead, with a value it works out for each node
  ([classifier-api.md](classifier-api.md)).

Ties go to the lower feature index, so the ranking is deterministic.

A text model's features are its vocabulary ([features.md](features.md#text)), so its drivers are
the words, character n-grams, hosts and marks that moved the score, by name (`h:example.com`,
`w:free`, `c:fre`), each with its signed contribution. Terms the text lacks contribute 0 and are not
drivers.

`k` comes from the caller's config, `ExplainConfig { drivers }`, which defaults to 8. Eight is
enough to show what dominated a decision and short enough for one log line or one row of a UI; the
full explanation is still there for a reader who wants every term. `k` bounds only what is shown:
the explanation itself is bounded by the model's size, which the loader limits
([model-format.md](model-format.md#what-the-loader-refuses)).

A record that keeps one decision — its input id, model, features, score, threshold and these
drivers — for a person to read and appeal is a [`DecisionRecord`](decision-log.md).

## `tot score`

`tot score MODEL [INPUTS]` prints a model's decision on each input, so that a program in any language
can use a model. It reads one JSON object per line, from a file or standard input, and answers each
line before it reads the next.

```bash
echo '{"id":"a1","input":"hunter2","meta":{"name":"password"}}' | tot score models/secret.json --drivers 3
```

`--kind linear --kind trees` refuses a model of any other kind
([model-format.md](model-format.md#asking-for-a-kind)).

An input has `input` (the text) or, for a record model, `record`, and optionally `id` and `meta`. With
a string model `meta` gives the context (`name`, `prefix`, `path`, `surrounding`,
[features.md](features.md)). An example of a dataset is an input too; its label is not looked at. A
record model needs `--schema`, the manifest with its record schema.

An answer has the names of a [decision record](decision-log.md):

| Field | Meaning |
| --- | --- |
| `input_id` | The input's `id`, or `line N` without one |
| `model` | The model's id |
| `positive`, `score`, `threshold` | The decision: `score >= threshold` |
| `probability` | The logistic function of the score. It is a probability only as far as the model is calibrated ([evals.md](evals.md)) |
| `drivers` | The features that drove it, at most `--drivers` (8) |
| `undecided` | In place of the four above when the model can't tell: why, such as a text with no word it knows |

A program that sends many inputs reads the answers as it goes: once the pipe is full of answers nobody
reads, `tot score` waits.

The input itself is in no answer and no error. The drivers can say what is in it, though: a text
model's are words of the text, and a record model's can name the value of a category (`os=linux`) or
a prefix that one of its paths has. `--drivers 0` leaves them out. A line that is not an input, or a
record that doesn't fit the schema, ends the run with an error that names the line.

## The toy model

`crates/tot-model/tests/golden/toy.json` is a linear model over three features, hand-written and
trained on nothing: a token's length, its entropy in bits per character, and whether it has a known
prefix. The test module `src/toy.rs` wraps it as a `Model` whose `Input` is a `Token` struct, and
pins its id, its decisions bit for bit, and its drivers by name.
