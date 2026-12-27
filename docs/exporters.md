# Exporting XGBoost models

[Decision 0001](decisions/0001-model-format.md) (answers 4 and 5) lets a model be trained in Python,
offline, and converted to [tot's model format](model-format.md) at export. The exporter is
`tools/export/tot_export.py`. Python is never needed to evaluate a model: tot reads the exported
JSON file in Rust. The export has a parity test (below).

There is no LightGBM exporter any more; its test files stay ([below](#the-frozen-lightgbm-files)).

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
macOS gets `xgboost`. Both provide the `xgboost` module. On macOS it needs OpenMP
(`brew install libomp`).

## Exporting

```bash
python3 -I tools/export/tot_export.py xgboost model.ubj out.json --dataset sha256:<hex> --probability-threshold 0.7
```

The model is any file XGBoost loads (`Booster.save_model`). `--dataset` is required: the id of
the data the model was trained on, recorded in `meta.dataset`. Give either `--margin-threshold m`
(default 0) or `--probability-threshold p`, which is written as `ln(p / (1 - p))` because tot
compares raw margins. The command writes the file and prints its id, which is the pin to record
([Pinning](model-format.md#pinning)). It exports every tree in the model. If you used early stopping,
cut the model to its best iteration first.

`meta` records `dataset`, `exporter`, `library` (the library and the version that did the
export), `model_version` (the version the library stored in the file) and `objective`. A
training script can call `export_xgboost` itself: it returns the model as a dict, and a map from
XGBoost's node ids to tot's.

## Precision and splits

| | XGBoost export |
| --- | --- |
| `input_precision` | `"f32"` |
| Library's split | left when `float32(x) < t` |
| tot threshold | `t`, the f32 widened exactly |
| Missing value | `default_left` |
| Margin starts at | `base_score`, turned into a margin as XGBoost does |
| Sum | XGBoost adds in f32, tot in f64 |

**XGBoost** stores its thresholds, leaves and base score as f32 values and rounds each input to f32
before comparing it (`GetDecision` in `src/predictor/predict_fn.h`: `fvalue < SplitCond`). That is
the format's `"f32"` input precision, and every number is widened to f64 exactly. XGBoost's JSON
writes each f32 as its shortest decimal, and the exporter checks that each decimal names exactly
the f32 it reads as. The base score is stored in the objective's own space and converted the way
XGBoost does it (`ProbToMargin` in `src/objective/regression_loss.h`). For `binary:logistic` and
`reg:logistic`, that is `-logf(1.0f / p - 1.0f)` in f32 after clamping `p` to `[1e-6, 1 - 1e-6]`.
For `binary:logitraw` and `reg:squarederror`, the value is used as stored.

## What is refused

The exporter refuses anything it can't represent exactly, rather than approximate it:

- categorical splits (`split_type`);
- multiclass and multi-target models, and vector leaves;
- the `dart` and `gblinear` boosters;
- objectives other than `binary:logistic`, `reg:logistic`, `binary:logitraw` and
  `reg:squarederror`, whose base score would need another link;
- a value that is not a finite f32;
- a `--dataset` that is not `sha256:` and 64 hex digits.

`tools/export/parity.py` trains one small model for each refused case (except multi-target
models, vector leaves and the last two) and fails if any of them exports.

## Parity tests

`tools/export/parity.py` trains a tiny model from fixed seeds on one thread: 8 trees of depth 3, on
400 synthetic rows from numpy's legacy `RandomState(44)`, whose stream numpy keeps stable. It
exports the model and writes it to `crates/tot-model/tests/golden/exported/`. The training data's
id is `sha256:` over the tag line `tot-export-synthetic-v1`, then the features (row-major) and the
labels as little-endian doubles. Numeric training data has no tot dataset format yet
([datasets.md](datasets.md) holds text), so this hash pins those exact values.

The test rows are 24 training rows, a row of all missing values and a row of zeros. For every split,
the script also takes a row that reaches the split by its thresholds and sets the split's feature
to each of these:

- the threshold;
- the values just around it: the f32 neighbors, plus the double just below the threshold, which
  rounds up to the threshold and so goes right;
- missing.

For each row, the library's raw margin (`output_margin=True`) and the leaf each tree reached
(`pred_leaf=True`, mapped to the exported node) go in `xgboost-parity.json`.

The Rust tests in `crates/tot-model/src/exported.rs` run in CI without Python. They load each
export, the frozen LightGBM ones included, against its pin and evaluate every row. They fail if any
tree reaches a different leaf than the library or any decision at the margin threshold flips. They
also check the margin: LightGBM's must match bit for bit, XGBoost's must be within 1e-6, because
XGBoost adds in f32. With the versions that wrote them:

| Library | Rows | Splits tried at their threshold | Max \|margin − library\| | Leaves differing | Decisions flipped |
| --- | --- | --- | --- | --- | --- |
| XGBoost 3.2.0 | 223 | 53 of 53 | 2.1e-7 | 0 | 0 |
| LightGBM 4.7.0 | 302 | 56 of 56 | 0 | 0 | 0 |
| LightGBM 4.7.0, `zero_as_missing` | 82 | 9 of 9 | 0 | 0 | 0 |
| LightGBM 4.7.0, band edge | 53 | 3 of 3 | 0 | 0 | 0 |

Run them with `cargo test -p tot-model exported -- --nocapture`, which prints the same report.
`parity.py` checks the XGBoost row in Python before it writes the files. If the export is made wrong
on purpose (read at `"f64"`), it fails, because rows reach other leaves than the library's.

To regenerate after a version bump, install the new pins and run:

```bash
python3 -I tools/export/parity.py crates/tot-model/tests/golden/exported
```

Then update `XGBOOST_ID` in `exported.rs` to the id it prints, this table, and `BITS_SHA256`
(`bit_exact.rs` explains how to print `bits.json`). No CI job runs
Python. The goldens are the contract, and a library upgrade is checked when someone regenerates them.

## The frozen LightGBM files

tot had a LightGBM exporter until 2026-12-27. No shipped model came from it, and LightGBM up to
4.7.0 has an advisory with no fixed release
([GHSA-fhjh-xqqj-cjf5](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5)), so the exporter and its
dependency are gone. The three models it exported stay as test files, with LightGBM 4.7.0's own
margins and leaves for each row. They are the tests' only exported trees read at `"f64"`. In
`crates/tot-model/tests/golden/exported/`, each with its `-parity.json`:

- `lightgbm.json`: 8 trees of up to 8 leaves, trained on the same data as the XGBoost model.
- `lightgbm-zero.json`: 3 trees trained with `zero_as_missing`.
- `lightgbm-zero-edge.json`: one trained tree whose root was edited to split exactly at the edge of
  the band around zero that LightGBM reads as 0.

Nothing regenerates them, so don't edit them; their pins in `exported.rs` catch a change. LightGBM
goes left on `x <= t` in doubles, which is `x < t'` with `t'` the next double up, so the format can
still hold such a model (but not most `zero_as_missing` ones). The exporter, with every rule for that
band and for missing values, is in the history at commit
[`cab7eb8`](https://github.com/tinkworks/tot/blob/cab7eb8/docs/exporters.md). To bring it back,
start there, with a fixed LightGBM release.
