# Training

`tot train` trains a linear or tree model from a [dataset](datasets.md) and writes it in
[tot's model format](model-format.md), in Rust, with nothing else installed:

```bash
tot train models/recipes/secret.json datasets/secret-vs-not --out model.json
tot eval model.json datasets/secret-vs-not --positive secret
```

A tree model trained elsewhere can still be exported to the format ([exporters.md](exporters.md)).

## The recipe

A JSON file. An unknown field is refused.

```json
{
  "format": 1,
  "features": "tot-text-features-v1",
  "positive": "unwanted",
  "linear": {"l2": 0.001},
  "text": {"max_terms": 32768, "min_texts": 2}
}
```

| Field | Meaning |
| --- | --- |
| `format` | 1 |
| `features` | The tag of the [features](features.md) to read: `tot-string-features-v2`, `tot-text-features-v1`, or the tag of the dataset's record schema. A recipe for another version, or for another kind than the dataset holds, is refused. |
| `positive` | The label a higher score stands for. Every other label is negative. |
| `linear` | For a linear model. A recipe has this or `trees`. |
| `linear.l2` | The penalty on the squared weights, from 1e-6 to 1e3. A larger one gives smaller weights: a model that is less sure, and that fits its examples less closely. |
| `trees` | For a tree model, over string or record features, with all of the fields below. |
| `trees.rounds` | How many trees, 1 to 10,000. Fewer are made when no split helps any more. |
| `trees.depth` | The most splits from a root to a leaf, 1 to 12. |
| `trees.learning_rate` | The share of each tree's step that is taken, 0.001 to 1. |
| `trees.l2` | The penalty on the squared leaves, 1e-6 to 1e3. |
| `trees.min_weight` | The least weight, the sum of `p * (1 - p)` over the examples, on each side of a split, 0 to 1e6. |
| `text` | For text features, and only for them: the vocabulary is the `max_terms` terms (at most 32,768) that are in the most texts, each in at least `min_texts`. Of terms in as many texts, those first in byte order are kept. |
| `margin_threshold` | Optional, 0 if left out: the model's threshold. |
| `dataset` | Optional: the id of the dataset the recipe is for. Another is refused. |

## What it does

1. **Features.** Each example's features come from the code that scores it at run time, so a model is
   never trained on other numbers than it will read. For a text model that means a model with the
   vocabulary and IDFs (`ln((1 + texts) / (1 + texts with the term)) + 1`) is made first, and the
   weights are fitted on the vectors it gives. A text with no term of the vocabulary is left out, as
   the model refuses to score it.
2. **Scale** (linear). String and record features are put on one scale, mean 0 and standard deviation 1, for the
   fit; the weights that are written are turned back to the features' own scale. A text's vector
   already has norm 1.
3. **Fit** (linear). Logistic regression: the least mean log loss plus `l2 / 2` times the sum of the squared
   weights, the bias one of them. Gradient descent with Nesterov's momentum, until no part of the
   gradient is above 1e-6; a fit that doesn't get there is an error, not a model.
   **Fit** (trees). Gradient boosting on the log loss, as XGBoost's exact method does it: each round
   adds one tree, grown level by level, that splits where the second-order estimate of the loss falls
   the most, over every feature and every place between two of its values. A missing value goes to the
   side that is better, or right if that makes no difference. Of splits as good as each other the first
   is kept: the lowest feature, then the lowest threshold.
4. **Check.** The file's bytes are read as `tot eval` reads them before they are written.

There is no seed, because nothing is random. The same recipe and dataset give the same bytes on every
platform: one thread, sums in a fixed order, and tot's own `exp` and `ln`. CI checks the ids of
a linear and a tree model on each platform it tests.

It prints how many of its own examples the model gets right. That says it learned them, not that it is
good: evaluate it on a dataset it was not trained on.

A linear record model needs a default for every field of the schema, since it can't score a missing
value. A tree model doesn't.

## Real data

`--allow-real` trains on a dataset marked `synthetic: false`, on the terms of
[`tot eval --allow-real`](evals.md#real-datasets). A text model's vocabulary holds words of the texts,
so `--out` must be outside every git work tree and jj workspace too.

## Why its own trainers

[#146](https://github.com/tinkworks/tot/issues/146) asked to use crates that exist, for example
`linfa`. The solver here is one short function (`apps/tot/src/cmd/train/fit.rs`) with no dependency, for
two reasons:

- **Text is sparse.** `linfa-logistic` fits a dense matrix, and 10,000 texts by 32,768 terms would be
  2.6 GB of one, nearly all zeros.
- **The same bits everywhere** need tot's own `exp`: the platform's differs in the last bit between
  systems.

The tree trainer (`apps/tot/src/cmd/train/boost.rs`) is about 200 lines for the second reason too. Of
the crates on 2026-12-25, `gbdt` was at 0.1.3, `perpetual` 3 a release candidate, and `forust-ml` had no
license on crates.io.

## Trees or linear, for secrets?

All trained on `datasets/secret-vs-not` and scored on a set neither had seen: the same generator with
another seed, 800 examples of the same families with no value in common (2026-12-25, threshold 0):

| | Secrets found, of 400 | Others flagged, of 400 | ROC AUC | Brier |
| --- | --- | --- | --- | --- |
| `models/secret.json`, shipped | 384 | 16 | 0.9914 | 0.0335 |
| `models/recipes/secret.json` | 385 | 16 | 0.9914 | 0.0337 |
| `models/recipes/secret-trees.json` | 383 | 6 | 0.9964 | 0.0222 |

```bash
python3 -I tools/datasets/gen_secret_vs_not.py --seed tot-secret-vs-not-heldout-v1 /tmp/heldout
tot train models/recipes/secret-trees.json datasets/secret-vs-not --out trees.json
tot eval trees.json /tmp/heldout --positive secret
```

The trees flag fewer than half as many harmless strings. The set is synthetic and comes from the same
templates, so this says little about real code; the shipped model stays linear until a comparison on
other data.

## Parity with the shipped secret model

`tools/train/secret/train.py` trained `models/secret.json` ([recipe](recipes/secret.md)). `tot train`,
on the same dataset, features and penalty, at threshold 0 (2026-12-25, the commands above):

| | Shipped | `tot train` |
| --- | --- | --- |
| Secrets found, of 400 | 386 | 385 |
| Others flagged, of 400 | 10 | 10 |
| ROC AUC | 0.995800 | 0.995806 |

They differ because the Python one doesn't penalize the bias and takes a fixed number of steps. A test
(e2e) holds precision and recall to within 0.01 of the shipped model's and ROC AUC to within 0.001. The
shipped model stays as it is. How long training takes: [T1 and T2](benchmarks.md#training).

## Does training on text work?

`datasets/moderation` is for evals, not training, so no model of it is kept. To see whether the method
works, models were trained on parts of it and scored on the rest (2026-12-25, by a Python script with the
same method: on the whole set its weights were within 5e-15 of `tot train`'s):

| | Ordinary texts flagged, of 240 | Unwanted texts caught, of 160 |
| --- | --- | --- |
| `models/moderation.example.json`, a word list with weights set by hand | 20 | 107 |
| Trained, on sentences it had not seen (5 folds) | 2 | 111 |
| Trained, on families it had not seen (20 folds) | 9 | 75 |

The last row is the nearest to real use: a training set needs many more kinds of spam and abuse than
this one has.
