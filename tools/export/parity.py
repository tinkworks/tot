#!/usr/bin/env python3
"""Trains one tiny XGBoost model and one tiny LightGBM model, exports both, and writes the parity
goldens that `crates/tot-model/src/exported.rs` checks in Rust (so CI needs no Python):

    python3 -I tools/export/parity.py crates/tot-model/tests/golden/exported

Everything is fixed: the synthetic data (numpy's legacy RandomState, whose stream numpy keeps
stable), the seeds, one thread, so the same pinned versions (requirements.txt) write the same files.

For each library it writes `<library>.json`, the exported model, and `<library>-parity.json`: the
model's id, test rows (a missing value is null) and, per row, the library's own raw margin
(`output_margin=True` / `raw_score=True`) and the leaf each tree reached (`pred_leaf=True`), as a
node index of the exported tree. The rows are training rows plus, for every split, rows built to
reach that split with its feature at the threshold and its neighbors (and, for LightGBM, the zero
band's edges) and missing. Before writing, it walks the exported model here too and fails on any
leaf or decision that differs; the Rust test repeats that on the real evaluator.

It also writes two more LightGBM goldens for `zero_as_missing` models, whose `Zero`-type splits
treat the zero band as missing: `lightgbm-zero*.json`, a trained model whose every split is
exportable and has the band's three shapes, and `lightgbm-zero-edge*.json`, one trained tree whose
root is edited to the one case LightGBM never trains, a split at the band's upper edge that defaults
right (docs/exporters.md). Their rows add the band's edges and inside to every split.

It also checks that the exporters refuse what they can't represent, printing each refusal.
"""

import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tot_export as tx  # noqa: E402

SEED = 44
ROWS = 400
FEATURES = 6
NAMES = ["a", "b", "c", "d", "e", "f"]
BASE_ROWS = 24
ROUNDS = 8
ZERO_SEED = 966
ZERO_ROWS = 300
ZERO_NAMES = ["a", "b", "c"]
ZERO_ROUNDS = 3


def dataset():
    """Synthetic only (docs/datasets.md). b has missing values, d is small integers (repeated
    values), e is zero a third of the time and matters only by being nonzero (so LightGBM splits at
    both edges of its zero band), f is uniform."""
    rng = np.random.RandomState(SEED)
    x = np.empty((ROWS, FEATURES))
    x[:, 0] = rng.normal(size=ROWS)
    x[:, 1] = rng.normal(size=ROWS)
    x[:, 2] = rng.normal(scale=3.0, size=ROWS)
    x[:, 3] = rng.randint(0, 5, size=ROWS)
    e = rng.normal(size=ROWS)
    x[:, 4] = np.where(rng.rand(ROWS) < 1 / 3, 0.0, e)
    x[:, 5] = rng.rand(ROWS)
    score = x[:, 0] - 0.7 * np.nan_to_num(x[:, 1]) + 0.2 * x[:, 2] - 0.3 * x[:, 3] + 1.5 * (x[:, 4] != 0) + rng.normal(scale=0.5, size=ROWS)
    y = (score > 0).astype(np.float64)
    x[rng.rand(ROWS) < 0.15, 1] = np.nan
    return x, y


def zero_dataset():
    """The `Zero` models' data (synthetic): three normal features, 40% of the values exactly 0.
    The seed was picked so that all of the trained model's splits are exportable."""
    rng = np.random.RandomState(ZERO_SEED)
    x = rng.normal(size=(ZERO_ROWS, 3))
    x[rng.rand(ZERO_ROWS, 3) < 0.4] = 0.0
    score = x[:, 0] + 0.8 * (x[:, 1] != 0) - 0.5 * x[:, 2] + rng.normal(scale=0.7, size=ZERO_ROWS)
    return x, (score > 0.3).astype(np.float64)


def dataset_id(x, y):
    """The id recorded in each model's meta: SHA-256 over a tag line, then the features (row-major)
    and the labels as little-endian doubles. Numeric training data has no tot dataset format yet;
    this hash pins these exact values."""
    h = hashlib.sha256(b"tot-export-synthetic-v1\n")
    h.update(np.ascontiguousarray(x, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(y, dtype="<f8").tobytes())
    return "sha256:" + h.hexdigest()


def train_xgboost(x, y):
    import xgboost as xgb

    params = {"objective": "binary:logistic", "max_depth": 3, "eta": 0.3, "seed": 0, "nthread": 1, "tree_method": "hist"}
    return xgb.train(params, xgb.DMatrix(x, y, feature_names=NAMES), ROUNDS)


def train_lightgbm(x, y, names=NAMES, rounds=ROUNDS, **extra):
    import lightgbm as lgb

    params = {
        "objective": "binary",
        "num_leaves": 8,
        "learning_rate": 0.3,
        "min_data_in_leaf": 5,
        "seed": 0,
        "num_threads": 1,
        "deterministic": True,
        "force_row_wise": True,
        "verbose": -1,
    }
    params.update(extra)
    return lgb.train(params, lgb.Dataset(x, y, feature_name=names), rounds)


def export_xgboost(booster, ds):
    import xgboost as xgb

    raw = json.loads(bytes(booster.save_raw("json")), parse_float=str)
    return tx.export_xgboost(raw, ds, 0.0, xgb.__version__)


def export_lightgbm(booster, ds):
    import lightgbm as lgb

    saved = tx.lgbm_saved_parameters(booster.model_to_string())
    return tx.export_lightgbm(booster.dump_model(num_iteration=-1), saved, ds, 0.0, lgb.__version__)


def train_zero(x, y):
    return train_lightgbm(x, y, names=ZERO_NAMES, rounds=ZERO_ROUNDS, num_leaves=4, min_data_in_leaf=10, zero_as_missing=True)


def edge_booster(x, y):
    """One trained `Zero` tree (num_leaves 4) whose root is edited into a split at the band's upper
    edge that defaults right: `threshold = Z`, `decision_type` 4 (missing_type Zero, not default
    left). LightGBM never trains that split (hundreds of thousands of trained `Zero` splits had none), but it
    loads and runs it. `tree_sizes` is the tree's byte length, which the edit changes."""
    import lightgbm as lgb

    text = train_lightgbm(x, y, names=ZERO_NAMES, rounds=1, num_leaves=4, min_data_in_leaf=10, zero_as_missing=True).model_to_string()
    lines = text.split("\n")
    grew = 0
    for i, line in enumerate(lines):
        if line.startswith("threshold="):
            old = line.split("=", 1)[1].split(" ")
            new = [repr(tx.LGBM_ZERO)] + old[1:]
            grew = len(repr(tx.LGBM_ZERO)) - len(old[0])
            lines[i] = "threshold=" + " ".join(new)
        elif line.startswith("decision_type="):
            kinds = line.split("=", 1)[1].split(" ")
            assert kinds[0] == "6", kinds  # Zero, default left
            lines[i] = "decision_type=" + " ".join(["4"] + kinds[1:])
        elif line.startswith("tree_sizes="):
            size = i
    lines[size] = f"tree_sizes={int(lines[size].split('=')[1]) + grew}"
    return lgb.Booster(model_str="\n".join(lines))


def read(model, v):
    return tx.f32(v) if model["input_precision"] == "f32" and not math.isnan(v) else v


def walk(model, tree, x):
    """tot's walk of one tree (docs/model-format.md): the leaf's index and the splits passed."""
    nodes, i, path = tree["nodes"], 0, []
    while "split" in nodes[i]:
        s = nodes[i]["split"]
        path.append(i)
        v = read(model, x[s["feature"]])
        i = s[s["missing"]] if math.isnan(v) else s["left"] if v < s["threshold"] else s["right"]
    return i, path


def reach(model, tree, target, base):
    """A row from `base` that reaches node `target` of `tree` by its thresholds (not by missing),
    or None. Each feature keeps an interval [lo, hi) of read values; a base value outside it is
    moved to lo, or just under hi."""
    parents = {}
    for i, n in enumerate(tree["nodes"]):
        if "split" in n:
            parents[n["split"]["left"]] = (i, "left")
            parents[n["split"]["right"]] = (i, "right")
    lo, hi = {}, {}
    n = target
    while n in parents:
        p, side = parents[n]
        s = tree["nodes"][p]["split"]
        f, t = s["feature"], s["threshold"]
        if side == "left":
            hi[f] = min(hi.get(f, math.inf), t)
        else:
            lo[f] = max(lo.get(f, -math.inf), t)
        n = p
    x = list(base)
    for f in set(lo) | set(hi):
        a, b = lo.get(f, -math.inf), hi.get(f, math.inf)
        if not a < b:
            return None
        v = read(model, x[f])
        if math.isnan(v) or not a <= v < b:
            if math.isfinite(a):
                x[f] = a
            elif model["input_precision"] == "f32":
                x[f] = tx.next_f32(b, -1)
            else:
                x[f] = math.nextafter(b, -math.inf)
    return x if target in walk(model, tree, x)[1] else None


def edges(model, t, band=False):
    """Values at and around the threshold t of a split, as the library sees them."""
    if model["input_precision"] == "f32":
        # t, the f32 neighbors, and the double just below t: it reads as t, so it goes right.
        return [t, tx.next_f32(t, -1), tx.next_f32(t, 1), math.nextafter(t, -math.inf), math.nan]
    # The double t' is the library's threshold's successor (or a band edge): around it and the
    # library's own threshold, and the zero band's edges and inside.
    z = tx.LGBM_ZERO
    below = math.nextafter(t, -math.inf)
    out = [t, below, math.nextafter(below, -math.inf), math.nextafter(t, math.inf), math.nan]
    if band or abs(t) <= 2 * z:
        out += [-z, z, 0.0, -0.0, z / 2, -z / 2, math.nextafter(-z, -math.inf), math.nextafter(z, math.inf)]
    return out


def test_rows(model, x, band=False):
    features = x.shape[1]
    rows = [list(r) for r in x[:BASE_ROWS]]
    rows += [[math.nan] * features, [0.0] * features]
    reached = total = 0
    for tree in model["model"]["trees"]["trees"]:
        for i, node in enumerate(tree["nodes"]):
            if "split" not in node:
                continue
            total += 1
            s = node["split"]
            found = None
            for base in x[:BASE_ROWS]:
                found = reach(model, tree, i, base)
                if found is not None:
                    break
            if found is None:
                continue
            reached += 1
            for v in edges(model, s["threshold"], band):
                r = list(found)
                r[s["feature"]] = v
                rows.append(r)
    seen, out = set(), []
    for r in rows:
        key = tuple("nan" if math.isnan(v) else v.hex() for v in r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out, reached, total


def tot_margin(model, x):
    trees = model["model"]["trees"]
    m = trees["base_score"]
    leaves = []
    for tree in trees["trees"]:
        leaf, _ = walk(model, tree, x)
        leaves.append(leaf)
        m = m + tree["nodes"][leaf]["leaf"]
    return m, leaves


def library_outputs(library, booster, rows):
    a = np.array(rows, dtype=np.float64)
    if library == "xgboost":
        import xgboost as xgb

        d = xgb.DMatrix(a, feature_names=NAMES)
        rng = (0, booster.num_boosted_rounds())
        margin = booster.predict(d, output_margin=True, iteration_range=rng)
        leaves = booster.predict(d, pred_leaf=True, iteration_range=rng)
    else:
        margin = booster.predict(a, raw_score=True, num_iteration=-1)
        leaves = booster.predict(a, pred_leaf=True, num_iteration=-1)
    return [float(m) for m in margin], [[int(v) for v in r] for r in np.atleast_2d(leaves)]


def nulls(xs):
    return [None if math.isnan(v) else v for v in xs]


def write(out, name, booster, model, maps, x, library=None, band=False):
    rows, reached, total = test_rows(model, x, band)
    margins, lib_leaves = library_outputs(library or name, booster, rows)
    leaves = [[maps[t][v] for t, v in enumerate(r)] for r in lib_leaves]
    threshold = model["margin_threshold"]
    max_diff, routed, flips = 0.0, 0, 0
    for x, want, want_leaves in zip(rows, margins, leaves):
        got, got_leaves = tot_margin(model, x)
        max_diff = max(max_diff, abs(got - want))
        routed += sum(a != b for a, b in zip(got_leaves, want_leaves))
        flips += (got >= threshold) != (want >= threshold)
    print(
        f"{name}: {len(rows)} rows, splits reached by a row and tried at their threshold {reached}/{total}, "
        f"max |margin - library| {max_diff:.3e}, leaves differing {routed}, decisions flipped {flips}"
    )
    assert routed == 0 and flips == 0, name
    pin = tx.model_id(model)
    (out / f"{name}.json").write_text(tx.dump(model))
    parity = {"id": pin, "rows": [nulls(r) for r in rows], "margin": margins, "leaves": leaves}
    (out / f"{name}-parity.json").write_text(json.dumps(parity, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"{name}: {pin}")


def refusals(x, y, ds):
    """Each case must be refused, never exported approximately. Prints each refusal."""
    import xgboost as xgb

    cls = x[:, 3] % 3

    def xgb_case(params, label=y, **dm):
        params = {"max_depth": 2, "seed": 0, "nthread": 1, **params}
        return lambda: export_xgboost(xgb.train(params, xgb.DMatrix(x, label, **dm), 2), ds)

    def lgb_case(label=y, categorical=None, **params):
        import lightgbm as lgb

        params = {"num_leaves": 4, "seed": 0, "num_threads": 1, "deterministic": True, "verbose": -1, **params}
        data = lgb.Dataset(x, label, categorical_feature=categorical or "auto")
        return lambda: export_lightgbm(lgb.train(params, data, 2), ds)

    def lgb_file_case(**params):
        """The command line's route: the model is saved and read back, so the exporter sees only the
        parameters LightGBM saved with it, not the training call's."""
        import lightgbm as lgb

        def export():
            params_ = {"objective": "binary", "num_leaves": 4, "seed": 0, "num_threads": 1, "deterministic": True, "verbose": -1, **params}
            booster = lgb.train(params_, lgb.Dataset(x, y), 2)
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "model.txt"
                booster.save_model(path)
                dumped, saved, version = tx.load_lightgbm(path)
            return tx.export_lightgbm(dumped, saved, ds, 0.0, version)

        return export

    categorical = ["q", "q", "q", "c", "q", "q"]
    cases = [
        ("xgboost categorical split", xgb_case({"objective": "binary:logistic", "max_cat_to_onehot": 1}, label=x[:, 3] % 2, feature_types=categorical, enable_categorical=True)),
        ("xgboost multiclass", xgb_case({"objective": "multi:softprob", "num_class": 3}, label=cls)),
        ("xgboost dart", xgb_case({"objective": "binary:logistic", "booster": "dart"})),
        ("xgboost gblinear", xgb_case({"objective": "binary:logistic", "booster": "gblinear"})),
        ("xgboost count:poisson", xgb_case({"objective": "count:poisson"}, label=x[:, 3])),
        ("lightgbm categorical split", lgb_case(label=x[:, 3] % 2, objective="binary", categorical=[3], min_data_per_group=1, cat_smooth=0)),
        ("lightgbm multiclass", lgb_case(label=cls, objective="multiclass", num_class=3)),
        ("lightgbm dart (boosting)", lgb_case(objective="binary", boosting="dart")),
        ("lightgbm dart (boosting_type)", lgb_case(objective="binary", boosting_type="dart")),
        ("lightgbm dart (boost)", lgb_case(objective="binary", boost="dart")),
        ("lightgbm dart (boosting, saved model)", lgb_file_case(boosting="dart")),
        ("lightgbm dart (boosting_type, saved model)", lgb_file_case(boosting_type="dart")),
        ("lightgbm dart (boost, saved model)", lgb_file_case(boost="dart")),
        ("lightgbm random forest", lgb_case(objective="binary", boosting="rf", bagging_fraction=0.5, bagging_freq=1)),
        ("lightgbm linear tree", lgb_case(objective="binary", linear_tree=True)),
    ]
    for label, export in cases:
        try:
            export()
        except tx.ExportError as e:
            print(f"refused, {label}: {e}")
            continue
        raise AssertionError(f"{label}: exported, not refused")


def main():
    out = Path(sys.argv[1])
    x, y = dataset()
    ds = dataset_id(x, y)
    print(f"dataset {ds}")
    xb = train_xgboost(x, y)
    model, maps = export_xgboost(xb, ds)
    write(out, "xgboost", xb, model, maps, x)
    lb = train_lightgbm(x, y)
    model, maps = export_lightgbm(lb, ds)
    write(out, "lightgbm", lb, model, maps, x)
    zx, zy = zero_dataset()
    zds = dataset_id(zx, zy)
    print(f"zero dataset {zds}")
    zb = train_zero(zx, zy)
    model, maps = export_lightgbm(zb, zds)
    write(out, "lightgbm-zero", zb, model, maps, zx, library="lightgbm", band=True)
    eb = edge_booster(zx, zy)
    model, maps = export_lightgbm(eb, zds)
    # The root is the split at the band's upper edge that defaults right: it exports as -Z.
    root = model["model"]["trees"]["trees"][0]["nodes"][0]["split"]
    assert root["threshold"] == -tx.LGBM_ZERO and root["missing"] == "right", root
    write(out, "lightgbm-zero-edge", eb, model, maps, zx, library="lightgbm", band=True)
    refusals(x, y, ds)


if __name__ == "__main__":
    main()
