# Exporting XGBoost and LightGBM models

[Decision 0001](decisions/0001-model-format.md) (answers 4 and 5) lets a model be trained in Python,
offline, and converted to [tot's model format](model-format.md) at export. The exporters are
`tools/export/tot_export.py`. Python is never needed to evaluate a model: tot reads the exported
JSON file in Rust. Each export has a parity test (below).

## Setup

Python 3.11 or later, and the pinned dependencies, installed with their hashes into a virtual
environment that is not part of the repository:

```bash
python3 -m venv ~/.venvs/tot-export
~/.venvs/tot-export/bin/pip install --require-hashes -r tools/export/requirements.txt
```

`requirements.txt` pins every package with its hashes for Linux, macOS and Windows. It is generated
from `requirements.in` by the `uv pip compile` command written at the top of that file, with uv
0.13.15 exactly (`pip install uv==0.13.15`; another version can write the file differently). On Linux and
Windows it installs `xgboost-cpu`, which avoids NVIDIA's NCCL. That package has no macOS build, so
macOS gets `xgboost`. Both provide the `xgboost` module. LightGBM on macOS also needs OpenMP
(`brew install libomp`).

## Exporting

```bash
python3 -I tools/export/tot_export.py xgboost model.ubj out.json --dataset sha256:<hex>
python3 -I tools/export/tot_export.py lightgbm model.txt out.json --dataset sha256:<hex> --probability-threshold 0.7
```

The model is any file the library loads (`Booster.save_model`). `--dataset` is required: the id of
the data the model was trained on, recorded in `meta.dataset`. Give either `--margin-threshold m`
(default 0) or `--probability-threshold p`, which is written as `ln(p / (1 - p))` because tot
compares raw margins. The command writes the file and prints its id, which is the pin to record
([Pinning](model-format.md#pinning)). It exports every tree in the model. If you used early stopping,
cut the model to its best iteration first.

`meta` records `dataset`, `exporter`, `library` (the library and the version that did the
export), `model_version` (the version the library stored in the file) and `objective`. The same
functions can be called from a training script: `export_xgboost` and `export_lightgbm` return the
model as a dict.

## Precision and splits, per library

| | XGBoost | LightGBM |
| --- | --- | --- |
| `input_precision` | `"f32"` | `"f64"` |
| Library's split | left when `float32(x) < t` | left when `x <= t`, in doubles |
| tot threshold | `t`, the f32 widened exactly | the next double above `t`, or an edge of the zero band (below) |
| Missing value | `default_left` | `missing_type` and `default_left` (below) |
| Margin starts at | `base_score`, turned into a margin as XGBoost does | 0: LightGBM adds its starting score to the first tree's leaves |
| Sum | XGBoost adds in f32, tot in f64 | both add doubles in tree order |

**XGBoost** stores its thresholds, leaves and base score as f32 values and rounds each input to f32
before comparing it (`GetDecision` in `src/predictor/predict_fn.h`: `fvalue < SplitCond`). That is
the format's `"f32"` input precision, and every number is widened to f64 exactly. XGBoost's JSON
writes each f32 as its shortest decimal, and the exporter checks that each decimal names exactly
the f32 it reads as. The base score is stored in the objective's own space and converted the way
XGBoost does it (`ProbToMargin` in `src/objective/regression_loss.h`). For `binary:logistic` and
`reg:logistic`, that is `-logf(1.0f / p - 1.0f)` in f32 after clamping `p` to `[1e-6, 1 - 1e-6]`.
For `binary:logitraw` and `reg:squarederror`, the value is used as stored.

**LightGBM needs `"f64"`.** It does not round its inputs to f32. Its thresholds are doubles
(midpoints between bins, printed with 17 digits), and `Tree::NumericalDecision`
(`include/LightGBM/tree.h`) compares `double fval <= threshold_`. The Python package passes a
float64 array through as doubles. Reading inputs as f32 would move values across a threshold, and
most of LightGBM's thresholds are not f32 values, so the loader would refuse the file anyway. Each
`<=` becomes a `<` on the next double up (`math.nextafter(t, inf)`), which is the same split for
every double.

The **zero band** is the one subtlety. Before the trees run, LightGBM's C API drops any input with
`|x| <= Z`, where `Z = 1e-35f` (its `kZeroThreshold`, about 1.0000000180025095e-35), so that input
reads as 0. Its dense-row reader in `src/c_api.cpp` keeps a value only when
`fabs(x) > kZeroThreshold` or it is NaN. LightGBM puts thresholds at
`-Z` and `Z` itself. If `-Z <= t < Z`, a plain `nextafter` would send an input of exactly `-Z`
the wrong way. The exporter therefore works out which side the band goes to and picks the threshold
that matches: `-Z` when the band goes right, the double after `Z` when it goes left.

Missing values, per LightGBM's `missing_type`:

- `NaN`: NaN goes to the `default_left` side.
- `None`: NaN is read as 0, so it goes wherever 0 goes. The exporter writes that side as `missing`.
- `Zero`: NaN and the zero band go to the `default_left` side. When that side is not one interval
  together with the threshold's side (default left with a threshold below the band, or default right
  with one above it), no single tot split can match, and the exporter refuses the model. One case
  is an interval after all: a threshold exactly at the band's upper edge (`Z`) that defaults right
  sends only `x < -Z` left, so it exports as `-Z`.

LightGBM writes `Zero` splits only for `zero_as_missing=true` models, and **most such models are
refused**: in searches over small `zero_as_missing` models, roughly a quarter to two fifths of the
splits were of the refused kinds, and since a model is refused if any one split is, well over half
of the models were refused. The figures vary with the search; it isn't committed. The searches found
every allowed shape (a threshold below the band that defaults right, one above it that defaults
left, and one inside it), but no split at `Z` that defaults right: LightGBM does not train one.
The parity goldens cover both:

- `lightgbm-zero`: a trained `zero_as_missing` model (3 trees, 9 splits) of which every split is
  exportable: five thresholds above the band that default left, three below it that default
  right, and one inside it (at `-Z`, defaulting right). Its rows put the band's edges and inside at every split.
- `lightgbm-zero-edge`: one trained tree whose root is edited, in the saved model text, to a
  threshold of `Z` that defaults right. LightGBM loads and runs it, so its margins and leaves are
  the proof that `-Z` is equivalent.

## What is refused

The exporter refuses anything it can't represent exactly, rather than approximate it:

- categorical splits (XGBoost `split_type`, LightGBM `num_cat`);
- multiclass and multi-target models, and XGBoost's vector leaves;
- XGBoost `dart` and `gblinear`; LightGBM `dart`, under every spelling (`boosting`,
  `boosting_type`, `boost`: the exporter reads the parameters saved in the model file, where
  LightGBM writes them as `boosting`, and also the spellings if given); and LightGBM random forest
  mode (`rf`, `average_output`). LightGBM rescales its `dart` trees while training, so a plain sum of
  them would be right, but they are refused all the same, the conservative choice, as with
  XGBoost's `dart`. `rf` averages the trees;
- LightGBM linear trees (`linear_tree`);
- XGBoost objectives other than `binary:logistic`, `reg:logistic`, `binary:logitraw` and
  `reg:squarederror`, whose base score would need another link;
- LightGBM `missing_type` `Zero` splits that are not one interval (above);
- a threshold with no next double, or a value that is not finite;
- a `--dataset` that is not `sha256:` and 64 hex digits.

`tools/export/parity.py` trains one small model for each refused case (except the last three) and
fails if any of them exports. LightGBM `dart` is tried under each spelling, in memory and saved to a
file and read back, which is how the command line sees it.

## Parity tests

`tools/export/parity.py` trains a tiny model with each library from fixed seeds on one thread: 8
trees, depth 3 or 8 leaves, on 400 synthetic rows from numpy's legacy `RandomState(44)`, whose
stream numpy keeps stable. It exports both models and writes them to
`crates/tot-model/tests/golden/exported/`, about 90 KB in all. The training data's id is
`sha256:` over the tag line `tot-export-synthetic-v1`, then the features (row-major) and the labels
as little-endian doubles. Numeric training data has no tot dataset format yet
([datasets.md](datasets.md) holds text), so this hash pins those exact values.

The test rows are 24 training rows, a row of all missing values and a row of zeros. For every split,
the script also takes a row that reaches the split by its thresholds and sets the split's feature
to each of these:

- the threshold;
- the values just around it (for XGBoost, the f32 neighbors, plus the double just below the
  threshold, which rounds up to the threshold and so goes right);
- missing;
- for LightGBM thresholds near zero, the zero band's edges and values inside it.

For each row, the library's raw margin (`output_margin=True`, `raw_score=True`) and the leaf each
tree reached (`pred_leaf=True`, mapped to the exported node) go in `<library>-parity.json`.

The Rust tests in `crates/tot-model/src/exported.rs` run in CI without Python. They load each
export against its pin and evaluate every row. They fail if any tree reaches a different leaf than
the library or any decision at the margin threshold flips. They also check the margin: LightGBM's
must match bit for bit, XGBoost's must be within 1e-6, because XGBoost adds in f32. With the pinned
versions:

| Library | Rows | Splits tried at their threshold | Max \|margin − library\| | Leaves differing | Decisions flipped |
| --- | --- | --- | --- | --- | --- |
| XGBoost 3.2.0 | 223 | 53 of 53 | 2.1e-7 | 0 | 0 |
| LightGBM 4.7.0 | 302 | 56 of 56 | 0 | 0 | 0 |
| LightGBM 4.7.0, `zero_as_missing` | 82 | 9 of 9 | 0 | 0 | 0 |
| LightGBM 4.7.0, band edge | 53 | 3 of 3 | 0 | 0 | 0 |

Run them with `cargo test -p tot-model exported -- --nocapture`, which prints the same report.
`parity.py` checks the same things in Python before it writes the files. If it is made wrong on
purpose, it fails:

- LightGBM thresholds exported without `nextafter`: 178 leaves differ, 11 decisions flip;
- the zero band ignored: 8 leaves differ (in the first LightGBM model);
- the XGBoost export read at `"f64"`: 173 leaves differ, 19 decisions flip.

To regenerate after a version bump, install the new pins and run:

```bash
python3 -I tools/export/parity.py crates/tot-model/tests/golden/exported
```

Then update the four pins in `exported.rs` to the ids it prints, this table, and `BITS_SHA256`
(`bit_exact.rs` explains how to print `bits.json`). No CI job runs
Python. The goldens are the contract, and a library upgrade is checked when someone regenerates them.
