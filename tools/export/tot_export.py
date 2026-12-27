#!/usr/bin/env python3
"""Exports an XGBoost model to tot's model format (docs/model-format.md).

Offline only: training and export may use Python (decision 0001, answer 4); nothing here runs when
tot evaluates a model. See docs/exporters.md for the setup, what is refused and why the
export reads its inputs at f32.

    python3 -I tools/export/tot_export.py xgboost MODEL.json --dataset sha256:... OUT.json

It prints the exported model's id, the pin to record. The library is imported only to read the
model file and to record its version.

XGBoost goes left on `float32(x) < threshold`, with f32 thresholds, leaves and base score, so the
export is `"input_precision": "f32"` with every number widened exactly.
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


# Command line ------------------------------------------------------------------------------------


def load_xgboost(path):
    import json

    import xgboost

    booster = xgboost.Booster(model_file=str(path))
    return json.loads(bytes(booster.save_raw("json")), parse_float=str), xgboost.__version__


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("library", choices=("xgboost",))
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
        raw, version = load_xgboost(args.model)
        model, _ = export_xgboost(raw, args.dataset, threshold, version)
    except ExportError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    args.out.write_text(dump(model))
    print(model_id(model))
    return 0


if __name__ == "__main__":
    sys.exit(main())
