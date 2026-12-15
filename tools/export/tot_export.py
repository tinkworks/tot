#!/usr/bin/env python3
"""Exports an XGBoost or a LightGBM model to tot's model format (docs/model-format.md).

Offline only: training and export may use Python (decision 0001, answer 4); nothing here runs when
tot evaluates a model. See docs/exporters.md for the setup, what is refused and why each library
gets the input precision it does.

    python3 -I tools/export/tot_export.py xgboost MODEL.json --dataset sha256:... OUT.json
    python3 -I tools/export/tot_export.py lightgbm MODEL.txt --dataset sha256:... OUT.json

It prints the exported model's id, the pin to record. The library is imported only to read the
model file and to record its version.

XGBoost goes left on `float32(x) < threshold`, with f32 thresholds, leaves and base score, so the
export is `"input_precision": "f32"` with every number widened exactly. LightGBM goes left on
`x <= threshold` in doubles, after zeroing any |x| <= 1e-35f, so the export is `"f64"` with each
threshold moved to the next double up (or to the edge of that zero band), which is the same split
under `<`.
"""

import argparse
import decimal
import importlib.util
import math
import re
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _convert():
    """The canonical form and id, from the golden converter, so the rule has one Python copy."""
    path = REPO / "crates/tot-model/tests/golden/convert.py"
    spec = importlib.util.spec_from_file_location("tot_convert", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert = _convert()
model_id = convert.model_id
dump = convert.dump

DATASET_ID = re.compile(r"^sha256:[0-9a-f]{64}$")
# LightGBM's kZeroThreshold (include/LightGBM/meta.h): `const double kZeroThreshold = 1e-35f;`.
LGBM_ZERO = struct.unpack("<f", struct.pack("<f", 1e-35))[0]


class ExportError(Exception):
    """A model this format can't represent exactly. The exporter refuses it rather than approximate."""


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def is_f32(v):
    return math.isfinite(v) and f32(v) == v


def next_f32(v, direction):
    """The next f32 from the f32 value v towards +inf (direction 1) or -inf (-1)."""
    if v == 0:
        tiny = struct.unpack("<f", struct.pack("<I", 1))[0]
        return tiny if direction > 0 else -tiny
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    bits += direction if v > 0 else -direction
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def f32_from_text(text, where):
    """The f32 a decimal names, checked exactly: XGBoost writes the shortest decimal that reads back
    as its f32, and going through a double first could in principle round twice."""
    d = decimal.Decimal(text)
    v = f32(float(text))
    if not math.isfinite(v):
        raise ExportError(f"{where}: {text} is not a finite f32")
    for n in (next_f32(v, -1), next_f32(v, 1)):
        if math.isfinite(n) and abs(decimal.Decimal(n) - d) < abs(decimal.Decimal(v) - d):
            raise ExportError(f"{where}: {text} does not name the f32 {v!r}")
    return v


def margin_threshold(args):
    if args.probability_threshold is not None:
        p = args.probability_threshold
        if not 0.0 < p < 1.0:
            raise ExportError(f"--probability-threshold {p} is not in (0, 1)")
        return math.log(p / (1.0 - p))
    return args.margin_threshold


def finish(features, precision, names, threshold, meta, base_score, trees):
    model = {"format": 1, "features": features, "input_precision": precision}
    if names and len(set(names)) == len(names) == features and all(names):
        model["feature_names"] = list(names)
    model["margin_threshold"] = float(threshold)
    model["meta"] = dict(sorted(meta.items()))
    model["model"] = {"trees": {"base_score": float(base_score), "trees": trees}}
    return model


def check_dataset(dataset):
    if not DATASET_ID.match(dataset or ""):
        raise ExportError(f"--dataset must be a dataset id, sha256: and 64 hex digits, not {dataset!r}")


# XGBoost -----------------------------------------------------------------------------------------

# How each objective turns base_score (stored in its own space) into a margin
# (src/objective/regression_loss.h, ProbToMargin). Any other objective is refused.
_XGB_IDENTITY = {"reg:squarederror", "binary:logitraw"}
_XGB_LOGIT = {"binary:logistic", "reg:logistic"}


def xgb_base_margin(objective, base_score):
    """The margin XGBoost starts from, as the f32 it computes: logit in float for the logistic
    objectives, `-logf(1.0f / x - 1.0f)` after clamping x to [1e-6f, 1 - 1e-6f], else as stored."""
    if objective in _XGB_IDENTITY:
        return base_score
    import numpy as np

    one = np.float32(1.0)
    eps = np.float32(1e-6)
    x = min(max(np.float32(base_score), eps), one - eps)
    return float(-np.log(one / x - one))


def xgb_tree(tree, t, features):
    """One XGBoost tree, renumbered in preorder (root 0, children after their parent), with only the
    nodes the root reaches. Returns the nodes and XGBoost's node id -> tot's."""
    where = f"trees[{t}]"
    for key in ("split_type", "categories_nodes"):
        if any(tree.get(key, [])):
            raise ExportError(f"{where}: categorical splits are not supported")
    size = int(tree["tree_param"].get("size_leaf_vector", "1"))
    if size > 1:
        raise ExportError(f"{where}: vector leaves (multi-target trees) are not supported")
    left, right = tree["left_children"], tree["right_children"]
    feature, cond, default_left = tree["split_indices"], tree["split_conditions"], tree["default_left"]
    nodes, ids = [], {}
    stack = [0]
    while stack:
        n = stack.pop()
        if n in ids or not 0 <= n < len(left):
            raise ExportError(f"{where}: node {n} is reached twice or does not exist")
        ids[n] = len(nodes)
        if left[n] == -1:
            nodes.append({"leaf": f32_from_text(cond[n], f"{where}.nodes[{n}] leaf")})
            continue
        if not 0 <= int(feature[n]) < features:
            raise ExportError(f"{where}.nodes[{n}]: feature {feature[n]} is out of range")
        split = {
            "feature": int(feature[n]),
            "threshold": f32_from_text(cond[n], f"{where}.nodes[{n}] threshold"),
            "left": None,
            "right": None,
            "missing": "left" if default_left[n] else "right",
        }
        nodes.append({"split": split})
        split["_children"] = (left[n], right[n])
        stack.extend((right[n], left[n]))  # left first: preorder
    for node in nodes:
        if "split" in node:
            l, r = node["split"].pop("_children")
            node["split"]["left"], node["split"]["right"] = ids[l], ids[r]
    return nodes, ids


def export_xgboost(raw, dataset, threshold, library_version):
    """`raw` is the model as XGBoost's JSON (`Booster.save_raw("json")`, parsed with
    `parse_float=str` so each f32 is read exactly). Returns the tot model and, per tree, XGBoost's
    node id -> tot's (what the parity test needs for `pred_leaf`)."""
    check_dataset(dataset)
    learner = raw["learner"]
    booster = learner["gradient_booster"]
    if booster["name"] != "gbtree":
        raise ExportError(f"booster {booster['name']!r} is not supported, only gbtree (dart and gblinear are not)")
    param = learner["learner_model_param"]
    if int(param.get("num_class", "0")) > 1 or int(param.get("num_target", "1")) != 1:
        raise ExportError("multiclass and multi-target models are not supported")
    objective = learner["objective"]["name"]
    if objective not in _XGB_IDENTITY | _XGB_LOGIT:
        raise ExportError(f"objective {objective!r} is not supported")
    base = param["base_score"].strip("[]").split(",")
    if len(base) != 1:
        raise ExportError(f"base_score {param['base_score']!r} has more than one value")
    base_score = f32_from_text(base[0], "base_score")
    features = int(param["num_feature"])
    model = booster["model"]
    if any(int(g) != 0 for g in model["tree_info"]):
        raise ExportError("trees in more than one output group are not supported")
    trees, maps = [], []
    for t, tree in enumerate(model["trees"]):
        nodes, ids = xgb_tree(tree, t, features)
        trees.append({"nodes": nodes})
        maps.append(ids)
    if not trees:
        raise ExportError("the model has no trees")
    meta = {
        "dataset": dataset,
        "exporter": "tools/export/tot_export.py xgboost",
        "library": f"xgboost {library_version}",
        "model_version": ".".join(str(v) for v in raw.get("version", [])),
        "objective": objective,
    }
    names = learner.get("feature_names") or None
    return finish(features, "f32", names, threshold, meta, xgb_base_margin(objective, base_score), trees), maps


# LightGBM ----------------------------------------------------------------------------------------


def lgbm_threshold(t, missing_type, default_left, where):
    """The tot split equal to LightGBM's on every input. LightGBM sends x left when x <= t, after
    zeroing any |x| <= Z (Z = 1e-35f, its kZeroThreshold) and, unless missing_type is NaN, NaN too.
    missing_type Zero sends that zero band to the default side instead. tot sends x left when
    x < t'. Returns (t', side of NaN), or refuses a split no single t' matches."""
    if not math.isfinite(t):
        raise ExportError(f"{where}: threshold {t} is not finite")
    z = LGBM_ZERO
    band_left = default_left if missing_type == "Zero" else 0.0 <= t
    nan_left = default_left if missing_type in ("NaN", "Zero") else 0.0 <= t
    missing = "left" if nan_left else "right"
    if t < -z:
        # Below the band: left is x <= t, the band itself must go right.
        if band_left:
            raise ExportError(f"{where}: missing_type Zero with default left below the zero band is not one split")
        return math.nextafter(t, math.inf), missing
    if t >= z:
        # Above the band: left is x <= t, everything below with it, so the band must go left too.
        if not band_left:
            if t == z:
                # At the band's upper edge the band goes right, so left is x < -Z: x <= Z minus
                # the band, and NaN goes right too. LightGBM never trains this split, but it loads.
                return -z, missing
            raise ExportError(f"{where}: missing_type Zero with default right above the zero band is not one split")
        up = math.nextafter(t, math.inf)
        if not math.isfinite(up):
            raise ExportError(f"{where}: threshold {t} has no next double")
        return up, missing
    # Inside the band, t only decides where the band goes: left is x < -Z, plus the band.
    return (math.nextafter(z, math.inf) if band_left else -z), missing


def lgbm_tree(info, t, features):
    where = f"tree_info[{t}]"
    if info.get("num_cat", 0):
        raise ExportError(f"{where}: categorical splits are not supported")
    nodes, leaf_ids = [], {}

    def walk(node, path):
        if "leaf_value" in node or "split_index" not in node:
            extra = set(node) - {"leaf_index", "leaf_value", "leaf_weight", "leaf_count"}
            if extra:
                raise ExportError(f"{where}{path}: a leaf with {sorted(extra)} (a linear tree?) is not supported")
            leaf_ids[node.get("leaf_index", 0)] = len(nodes)
            nodes.append({"leaf": float(node["leaf_value"])})
            return len(nodes) - 1
        if node["decision_type"] != "<=":
            raise ExportError(f"{where}{path}: decision type {node['decision_type']!r} is not supported")
        f = int(node["split_feature"])
        if not 0 <= f < features:
            raise ExportError(f"{where}{path}: feature {f} is out of range")
        if node["missing_type"] not in ("None", "NaN", "Zero"):
            raise ExportError(f"{where}{path}: missing_type {node['missing_type']!r} is not supported")
        threshold, missing = lgbm_threshold(float(node["threshold"]), node["missing_type"], node["default_left"], where + path)
        split = {"feature": f, "threshold": threshold, "left": None, "right": None, "missing": missing}
        i = len(nodes)
        nodes.append({"split": split})
        split["left"] = walk(node["left_child"], path + ".left_child")
        split["right"] = walk(node["right_child"], path + ".right_child")
        return i

    walk(info["tree_structure"], ".tree_structure")
    return nodes, leaf_ids


# LightGBM's spellings of the `boosting` parameter (its aliases, `config.h`). A model file saves it
# under the first, whatever the training call used.
LGBM_BOOSTING = ("boosting", "boosting_type", "boost")


def lgbm_saved_parameters(model_string):
    """The parameters LightGBM saved with a model, from the `parameters:` block of its text format
    (`[name: value]` lines), as strings. A booster's `params` is only its training call's, and is
    empty for a model read from a file."""
    saved, inside = {}, False
    for line in model_string.splitlines():
        if line == "parameters:":
            inside = True
        elif line == "end of parameters":
            break
        elif inside and line.startswith("[") and line.endswith("]") and ": " in line:
            name, value = line[1:-1].split(": ", 1)
            saved[name] = value
    return saved


def export_lightgbm(dumped, params, dataset, threshold, library_version):
    """`dumped` is `Booster.dump_model(num_iteration=-1)` (thresholds and leaves as 17-digit
    decimals, so each double reads back exactly) and `params` the parameters saved with the model
    (`lgbm_saved_parameters`). Returns the
    tot model and, per tree, LightGBM's leaf index -> tot node (for `pred_leaf`)."""
    check_dataset(dataset)
    if dumped.get("num_class", 1) != 1 or dumped.get("num_tree_per_iteration", 1) != 1:
        raise ExportError("multiclass models are not supported")
    if dumped.get("average_output"):
        raise ExportError("random forest mode (average_output) is not supported")
    for key in LGBM_BOOSTING:
        if params.get(key, "gbdt") not in ("gbdt", "gbrt"):
            raise ExportError(f"{key} {params[key]!r} is not supported, only gbdt")
    if params.get("linear_tree") in (True, "true", "1", 1):
        raise ExportError("linear trees are not supported")
    features = int(dumped["max_feature_idx"]) + 1
    trees, maps = [], []
    for t, info in enumerate(dumped["tree_info"]):
        nodes, ids = lgbm_tree(info, t, features)
        trees.append({"nodes": nodes})
        maps.append(ids)
    if not trees:
        raise ExportError("the model has no trees")
    meta = {
        "dataset": dataset,
        "exporter": "tools/export/tot_export.py lightgbm",
        "library": f"lightgbm {library_version}",
        "model_version": str(dumped.get("version", "")),
        "objective": str(dumped.get("objective", "")),
    }
    # LightGBM folds its starting score into the first tree's leaves: the sum starts at zero.
    return finish(features, "f64", dumped.get("feature_names"), threshold, meta, 0.0, trees), maps


# Command line ------------------------------------------------------------------------------------


def load_xgboost(path):
    import json

    import xgboost

    booster = xgboost.Booster(model_file=str(path))
    return json.loads(bytes(booster.save_raw("json")), parse_float=str), xgboost.__version__


def load_lightgbm(path):
    import lightgbm

    booster = lightgbm.Booster(model_file=str(path))
    return booster.dump_model(num_iteration=-1), lgbm_saved_parameters(booster.model_to_string()), lightgbm.__version__


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("library", choices=("xgboost", "lightgbm"))
    parser.add_argument("model", type=Path, help="the library's saved model (any format it loads)")
    parser.add_argument("out", type=Path, help="where to write the tot model")
    parser.add_argument("--dataset", required=True, help="the training dataset's id, sha256:<hex>")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--margin-threshold", type=float, default=0.0, help="the decision threshold on the raw margin (default 0)")
    group.add_argument("--probability-threshold", type=float, help="a probability threshold p, written as ln(p / (1 - p))")
    args = parser.parse_args(argv)
    try:
        threshold = margin_threshold(args)
        check_dataset(args.dataset)
        if args.library == "xgboost":
            raw, version = load_xgboost(args.model)
            model, _ = export_xgboost(raw, args.dataset, threshold, version)
        else:
            dumped, params, version = load_lightgbm(args.model)
            model, _ = export_lightgbm(dumped, params, args.dataset, threshold, version)
    except ExportError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    args.out.write_text(dump(model))
    print(model_id(model))
    return 0


if __name__ == "__main__":
    sys.exit(main())
