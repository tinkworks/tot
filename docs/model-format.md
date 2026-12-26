# The model format

A tot model is one JSON file holding a linear model or a tree ensemble, read by `tot-model`
(`crates/tot-model`). The format was chosen in [decision 0001](decisions/0001-model-format.md)
(answers 1, 3 and 5): canonical JSON, tot's own evaluator, bit-for-bit results everywhere, and a
file pinned by hash like a dataset ([#5](https://github.com/tinkworks/tot/issues/5)). Exporters from XGBoost and
LightGBM are [exporters.md](exporters.md). A loaded file is a `LoadedModel`, which implements the
`Model` trait; what its decisions and explanations contain is [explanations.md](explanations.md)
([#4](https://github.com/tinkworks/tot/issues/4)).

## An example

```json
{
  "format": 1,
  "features": 2,
  "input_precision": "f32",
  "feature_names": ["entropy", "length"],
  "margin_threshold": 0.25,
  "meta": {"dataset": "sha256:61ae…", "recipe": "gbdt depth 4"},
  "model": {"trees": {"base_score": 0.1, "trees": [
    {"nodes": [
      {"split": {"feature": 0, "threshold": 3.5, "left": 1, "right": 2, "missing": "right"}},
      {"leaf": 0.2},
      {"leaf": -0.4}
    ]}
  ]}}
}
```

A linear model has `"model": {"linear": {"bias": 0.5, "weights": [1.0, -2.0]}}` instead. A text
model is format 2 and adds a `text` block ([Text models](#text-models)).

## Fields

| Field | Type | Meaning |
| --- | --- | --- |
| `format` | integer | The format version: `1`, or `2` for a model with a `text` block. |
| `features` | integer, 1 or more | How many values an input holds. |
| `input_precision` | `"f32"` or `"f64"`, required | How each input value is read: rounded to the nearest `f32`, or as given ([Input precision](#input-precision)). |
| `feature_names` | array of strings, optional | One unique, non-empty name per feature, for explanations. |
| `margin_threshold` | number | The decision threshold, on the raw margin: positive when `margin >= margin_threshold`. |
| `meta` | object of strings, optional | Free-form notes: the training dataset's id, the recipe, the exporter. No key twice. A model of tot's string or record features names them under `features` (and a record model its fields under `record_fields`, [features.md](features.md#versions-1)). |
| `text` | object, format 2 only | A text model's IDF weights ([Text models](#text-models)). |
| `text.idf` | array of numbers | One inverse document frequency per feature, from 1e-6 to 1e6. |
| `model` | object | Exactly one of `linear` or `trees`. |
| `model.linear.bias` | number | Where the margin starts. |
| `model.linear.weights` | array of numbers | One weight per feature. |
| `model.trees.base_score` | number | Where the margin starts, as a margin (not a probability). |
| `model.trees.trees` | array, 1 or more | The trees, in the order they are added. |
| `…trees[t].nodes` | array, 1 or more | The tree's nodes; node 0 is the root. |
| `{"split": …}.feature` | integer | Which input value the split reads, below `features`. |
| `{"split": …}.threshold` | number | Go left when `x[feature] < threshold`, right when not. An `f32` value when `input_precision` is `"f32"`. |
| `{"split": …}.left`, `.right` | integer | Indexes of the children in the same `nodes`. |
| `{"split": …}.missing` | `"left"` or `"right"` | Where a missing value (NaN) goes. |
| `{"leaf": v}` | number | What the tree adds to the margin. |

Every number is finite. Integers are written without a fraction or exponent.

## Evaluation

The input is one `f64` per feature: a finite number, or NaN for a missing value. Infinities are
refused (under `f32`, so is a finite value that rounds to one, see below), and so is a missing
value for a linear model, which has no rule for one.

Each value is first read at the model's `input_precision` (below); `x[i]` here is the value as
read.

- **Linear:** `margin = bias`, then `margin += weights[i] * x[i]` for `i = 0, 1, …`.
- **Trees:** `margin = base_score`, then for each tree in order, walk from node 0 (left when
  `x[feature] < threshold`, right when not, the `missing` side when `x[feature]` is NaN) to a leaf
  and add its value.

All arithmetic is `f64` at either precision, every product is rounded before it is added (no fused
multiply-add), and the order above is the only order, so the same model and input give the same
bits on every platform ([#45](https://github.com/tinkworks/tot/issues/45) checks x86 against ARM). A margin that
overflows is an error, not an infinity. The decision compares the raw margin with
`margin_threshold`; no probability is computed, because `exp` is not the same in every math
library. An exporter that trained with a probability threshold `p` writes `ln(p / (1 - p))`.

Evaluation returns the margin, the threshold, the decision and an explanation:

- **Linear:** the bias and each feature's contribution `weights[i] * x[i]`, exactly as added.
- **Trees:** the base score and, per tree, the path: each split taken (node, feature, threshold,
  the input's value as read, the side it went) and the leaf with its value.

Summing an explanation in its order gives the margin bit for bit. A per-feature attribution for
trees (Saabas or SHAP) needs a value on every internal node, which this version doesn't store;
`Classifier` takes the mean of the node's two children ([classifier-api.md](classifier-api.md)).
[explanations.md](explanations.md) says what a decision and its explanation contain, and how the
top drivers are ranked.

### Asking for a kind

A model is of the kind its `model` field names, `linear` or `trees` (`LoadedModel::kind`). A caller
that relies on what a kind promises, such as "no language model"
([decision 0002](decisions/0002-language-models.md)) or the same bits on every platform, lists the
kinds it allows:

```rust
model.require_kind(&[Kind::Linear, Kind::Trees])?;   // Err(OtherKind) for a model of any other kind
```

`tot score MODEL --kind linear --kind trees` does the same. The list says what is allowed, so a kind
added later is refused until the caller adds it. Without a list, every kind this version reads is
accepted; today those are the two above.

A language model or an embedding model will be a new kind in a new format version
([Versions](#versions)), with its weights and its retrieval index in files of their own, each pinned
by hash. That format is not defined yet. What this page promises about bits holds for linear and tree
models; a new kind gives the same answer on one machine and build.

### Input precision

`input_precision` is required; there is no default, so an exporter has to say which it means.

- **`"f64"`:** each value is used as given.
- **`"f32"`:** each value is first rounded to the nearest `f32` (round to nearest, ties to even:
  Rust's `x as f32`) and widened back to `f64`. That is what XGBoost does before it compares a
  value with a split, so an `f64` input just below an `f32` threshold `t`, which rounds up to `t`,
  goes right in both, where an `f64` reading would send it left. A finite value that rounds to an
  infinity as an `f32` (anything from `f32::MAX` plus half an `f32` step up, such as `1e300`) is
  refused as an infinite input, in trees and linear models alike, naming the feature. XGBoost
  refuses it too when it builds a `DMatrix` ("Input data contains `inf` or a value too large");
  only its `inplace_predict` skips that check. `f32::MAX` itself is accepted. NaN stays NaN, a
  missing value.

The rule is the same for both kinds of model: round each input, then compute in `f64` exactly as
above. For a linear model that means `f64` products of the rounded inputs, not `f32` arithmetic.
Only the inputs are rounded; weights, biases, leaves and the base score are used as written.

When `input_precision` is `"f32"`, every split's `threshold` must be an `f32` value (one that
widens from an `f32` exactly), as XGBoost stores them; the loader refuses any other, so an exporter
that mangled a threshold fails loudly instead of routing differently. With `"f64"`, any finite
threshold is accepted.

Converters ([exporters.md](exporters.md)): XGBoost goes left on `x < threshold` and its
`default_left` is `missing`; its exporter writes `"input_precision": "f32"` and widens each
threshold to `f64` exactly. LightGBM goes left on `x <= threshold` in doubles, so its exporter writes
`"f64"` and the next `f64` above each threshold, keeping `<` (or an edge of LightGBM's zero band,
where it reads tiny inputs as 0). A model tot trains may use either.

## Text models

A text model reads a text as a TF-IDF vector ([features.md](features.md#text)). Its vocabulary is
its `feature_names`, one term per feature (`w:free`, `c:fre`, `h:example.com`, `m:url`), so an
explanation names each term's contribution with no other table; its IDF weights are `text.idf`,
one per feature, in the same order:

```json
{
  "format": 2,
  "features": 2,
  "input_precision": "f64",
  "feature_names": ["c:fre", "w:free"],
  "margin_threshold": 0.0,
  "meta": {"features": "tot-text-features-v1"},
  "text": {"idf": [1.29, 1.22]},
  "model": {"linear": {"bias": -0.5, "weights": [0.45, 0.55]}}
}
```

- `format` is `2` exactly when there is a `text` block: the block is a new field, which a
  version-1 reader refuses, so a text model says so in its version and is refused by an older
  reader as `format 2 is not supported`. A model without one stays format 1, with the id it had.
- With a `text` block, `feature_names` is required (it is the vocabulary), `text.idf` has one value
  per feature, each from 1e-6 to 1e6 (`MIN_IDF`, `MAX_IDF`: far from where a square or a sum of
  squares could underflow or overflow), and the vocabulary has at most `max_vocabulary` terms.
- The evaluation is the one above: the IDFs only make the input (`tot_model::text`), and the
  model's arithmetic is unchanged.
- The loader checks the block's shape; `text::fits` checks the rest of the text features' rules
  (each name a term of the version that the `meta` tag names, `input_precision` `"f64"`).

## What the loader refuses

The loader never panics and stops at the first problem, saying where it is
(`model.trees.trees[3].nodes[5]: child 2 does not come after its parent`). It refuses:

- **A version it doesn't read.** `format` is read first, so a newer file says
  `format 3 is not supported` instead of failing on a field this code doesn't know. A missing
  `format` is refused too.
- **An unknown field**, anywhere, and a field or `meta` key given twice.
- **A wrong type or an out-of-range number:** a negative or fractional index, a number too large for
  an `f64`, `NaN` or `Infinity` spelled out, an `input_precision` other than `"f32"` or `"f64"`, text
  after the JSON value.
- **Counts that don't agree:** `weights` or `feature_names` not one per feature, an empty name, a
  name used twice.
- **An out-of-range feature:** a split whose `feature` is not below `features`.
- **A tree that is not a tree.** Each child must come after its parent and have exactly one parent,
  and every node but the root must be reached. That rules out cycles (a back edge, a node that is
  its own child), shared subtrees, children past the end, and unreachable nodes. An empty tree or
  an empty ensemble is refused too.
- **A non-finite number:** every weight, bias, threshold, leaf, base score and the
  `margin_threshold` must be finite.
- **A threshold that is not an `f32` value** when `input_precision` is `"f32"`.
- **A `text` block that breaks its rules** ([Text models](#text-models)): in a format-1 file, missing
  from a format-2 file, without `feature_names`, with a count of IDFs that is not the feature count,
  or with an IDF outside 1e-6 to 1e6.
- **Anything over a limit:**

| Limit | Default | Why |
| --- | --- | --- |
| File size | 32 MiB | Parsing can peak at about 12 times the file size (a 32 MiB file of short names or `meta` keys peaked near 390 MB): the counts below are checked after the lists are built. |
| Features | 65,536 | An input this wide is a mistake. |
| Trees | 10,000 | Evaluation is one walk per tree. |
| Nodes, all trees together | 1,000,000 | Bounds memory and load time. |
| Depth (splits on a path) | 64 | A walk takes at most 64 steps a tree; XGBoost's default is 6. |
| Vocabulary (features of a text model) | 32,768 | A decision holds one contribution per term: 256 KiB at this size. A spam vocabulary of 10,000 to 30,000 terms fits. |
| `meta` entries | 64 | Notes, not data. |
| A name, `meta` key or value | 1,024 bytes | The same. |

A caller can lower or raise each one (`tot_model::Limits`). JSON nesting is bounded by the parser
(128 levels), so deep brackets can't exhaust the stack, and a tree walk is a loop, not recursion.

## Versions

`format` is a single integer. A reader accepts only the versions it knows; today that is `1` and
`2` (version 1 plus the `text` block). Any
change a version-1 reader would misread is a new version: a new field (unknown fields are refused,
so even an optional one is), a new node or model kind, a change to evaluation. Notes that don't
change the evaluation go in `meta`, which needs no new version. A new reader may read older
versions; it never guesses at newer ones.

## Identity: the canonical form and the id

A model's id is `sha256:` and 64 lowercase hex digits: the SHA-256 of three things, in order. A
dataset's id ([#40](https://github.com/tinkworks/tot/issues/40), `docs/datasets.md`) also starts with
a domain tag line and is written `sha256:` and hex, but it hashes a header line and then one line
per example, where this one hashes a single line. The byte rules differ too (this one escapes
strings with its own printer, not serde_json), so only the tag line and the id's form are shared:

1. the domain tag `tot-model-v1` and `\n`, so a model's id can't equal a hash of the same bytes made
   for another purpose (a dataset's tag is `tot-dataset-v1`);
2. the **canonical form** of the file: one line of JSON, defined below;
3. `\n`.

The canonical form is written from the parsed model, so whitespace, key order and how a number is
spelled (`0.5`, `5e-1`, `0.50`) don't change the id, and any change to a value does:

- no whitespace;
- fields in the order of the table above (`format`, `features`, `input_precision`,
  `feature_names`, `margin_threshold`, `meta`, `text`, `model`; `idf`; `bias`, `weights`; `base_score`, `trees`; `nodes`;
  `feature`, `threshold`, `left`, `right`, `missing`); `feature_names` and `text` left out when absent,
  `meta` when empty; `meta` keys sorted by their UTF-8 bytes;
- integers in decimal;
- every other number as its **exact decimal value** in scientific notation with no trailing zeros:
  one nonzero digit, `.` and the remaining digits if there are any, `e`, and the exponent with `-`
  only when negative. `0.5` is `5e-1`, `1.0` is `1e0`, zero is `0e0` or `-0e0`, and `0.1` is
  `1.000000000000000055511151231257827021181583404541015625e-1`. Every `f64` has exactly one such
  spelling; a shortest-digits printer would not do, because printers break ties differently
  (Rust's `{:e}` and Python's `repr` end one `f32` threshold of the golden model in `…563` and
  `…562`);
- strings with `"` and `\` escaped by a backslash, U+0000 to U+001F as `\u00xx` in lowercase hex,
  and everything else as its UTF-8.

The canonical form is itself a valid model file with the same id. The rule is implemented twice,
in `crates/tot-model/src/id.rs` and in `crates/tot-model/tests/golden/convert.py`, and the golden
tests check that both give the same id. `convert.py` writes only format-1 models; the `text` block
is written by `id.rs` alone, and a test checks that a text model's canonical form loads under the
same id.

## Pinning

A model is used only against a recorded id. `tot_model::id_of(bytes)` checks a file and returns its
id, the value to record; `tot_model::load(bytes, &pin)` (or `load_file`) checks it again and returns
a `LoadedModel` only if its id equals the pin. Nothing else makes a `LoadedModel`, and its fields
are private, so holding one proves the file passed every check and matched its pin. Any spelling of the same
model loads under the same pin.

## Golden models

`crates/tot-model/tests/golden/` holds the runtime benchmark's toy models
([bench/runtimes](../bench/runtimes/README.md)): a linear model over 32 features read at `"f64"`
and 100 trees of depth 4 read at `"f32"`, converted by `convert.py`, with 16 test rows. Odd trees
send a missing value right, even ones left (the benchmark records no direction). `convert.py` says
how to regenerate them, and computes each row's margin in Python in the order above, with its own
`f32` rounding; the evaluator must match every one bit for bit, and agree with the benchmark's own
probability to within 1e-5. Eight extra rows have no benchmark probability: four with missing
values, which the trees route both ways and the linear model refuses, and four off the `f32` grid
with a value just below an `f32` threshold, which the trees' `f32` reading sends right.

`toy.json` beside them is the toy model of [explanations.md](explanations.md#the-toy-model): three
hand-written weights over a typed input, trained on nothing.
