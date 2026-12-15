#!/usr/bin/env python3
"""Trains the first secret-vs-not model (`models/secret.json`, issue #11) from feature rows.

    cargo run -q -p tot --example extract_features -- datasets/secret-vs-not > /tmp/secret-features.jsonl
    python3 -I tools/train/secret/train.py /tmp/secret-features.jsonl models/secret.json

The feature rows come from `apps/tot/examples/extract_features.rs`, which calls the same
`tot_model::features::extract` and `Context` keys `tot eval` uses, so training sees exactly the
features inference computes. The trainer is pure Python (stdlib only): deterministic full-batch
logistic regression on standardized features with the Adam optimizer, then converted back to the
raw feature scale for the model file. The model is a linear model in tot's format
(docs/model-format.md), input precision f64, margin threshold 0.0 (the threshold policy is #13).

The output is written with sorted `meta` keys so `convert.model_id` (reused from the golden
converter, as the exporters do) gives the same id the Rust loader computes; it is printed.
"""

import argparse
import importlib.util
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RECIPE = (
    "logistic regression on standardized features, Adam lr=0.05, 2000 epochs, L2=0.01; "
    "pure Python, deterministic; tools/train/secret/train.py"
)
EPOCHS = 2000
LEARNING_RATE = 0.05
L2 = 0.01
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
THRESHOLD = 0.0


def converter():
    path = REPO / "crates/tot-model/tests/golden/convert.py"
    spec = importlib.util.spec_from_file_location("tot_convert", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def read_rows(path):
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(row)
    if not rows:
        raise SystemExit(f"{path}: no feature rows")
    names = [f["name"] for f in rows[0]["features"]]
    dataset = rows[0].get("dataset")
    tag = rows[0].get("feature_tag")
    if not isinstance(dataset, str) or not isinstance(tag, str):
        raise SystemExit(f"{path}: rows lack dataset id or feature tag (re-run extract_features)")
    for row in rows:
        if [f["name"] for f in row["features"]] != names:
            raise SystemExit(f"{path}: row {row.get('id')} has different feature names or order")
        if row.get("dataset") != dataset or row.get("feature_tag") != tag:
            raise SystemExit(f"{path}: row {row.get('id')} is from another dataset or feature set")
    return names, dataset, tag, rows


def train(names, rows, positive):
    xs = [[float(f["value"]) for f in row["features"]] for row in rows]
    ys = [1.0 if row["label"] == positive else 0.0 for row in rows]
    n, d = len(xs), len(names)
    if not any(y == 1.0 for y in ys) or not any(y == 0.0 for y in ys):
        raise SystemExit("need both labels")
    mean = [sum(x[j] for x in xs) / n for j in range(d)]
    scale = []
    for j in range(d):
        var = sum((x[j] - mean[j]) ** 2 for x in xs) / n
        scale.append(math.sqrt(var) if var > 1e-24 else 1.0)
    zs = [[(x[j] - mean[j]) / scale[j] for j in range(d)] for x in xs]
    w = [0.0] * d
    b = 0.0
    m_w, v_w = [0.0] * d, [0.0] * d
    m_b = v_b = 0.0
    for step in range(1, EPOCHS + 1):
        grad_w = [0.0] * d
        grad_b = 0.0
        loss = 0.0
        for x, y in zip(zs, ys):
            z = b + sum(w[j] * x[j] for j in range(d))
            p = sigmoid(z)
            loss += -math.log(p) if y == 1.0 else -math.log(max(1.0 - p, 1e-300))
            err = p - y
            grad_b += err
            for j in range(d):
                grad_w[j] += err * x[j]
        grad_b /= n
        for j in range(d):
            grad_w[j] = grad_w[j] / n + L2 * w[j]
        m_b = BETA1 * m_b + (1.0 - BETA1) * grad_b
        v_b = BETA2 * v_b + (1.0 - BETA2) * grad_b * grad_b
        b -= LEARNING_RATE * (m_b / (1.0 - BETA1**step)) / (math.sqrt(v_b / (1.0 - BETA2**step)) + EPS)
        for j in range(d):
            m_w[j] = BETA1 * m_w[j] + (1.0 - BETA1) * grad_w[j]
            v_w[j] = BETA2 * v_w[j] + (1.0 - BETA2) * grad_w[j] * grad_w[j]
            w[j] -= LEARNING_RATE * (m_w[j] / (1.0 - BETA1**step)) / (math.sqrt(v_w[j] / (1.0 - BETA2**step)) + EPS)
    # Standardized weights are w_j * (x_j - mean_j) / scale_j; fold them back to the raw scale.
    raw_weights = [w[j] / scale[j] for j in range(d)]
    raw_bias = b - sum(w[j] * mean[j] / scale[j] for j in range(d))
    # Re-evaluate on the raw scale for the printed training accuracy.
    correct = sum(1 for x, y in zip(xs, ys) if (raw_bias + sum(raw_weights[j] * x[j] for j in range(d)) >= THRESHOLD) == (y == 1.0))
    return raw_bias, raw_weights, correct, n


def build(names, dataset, tag, bias, weights):
    return {
        "format": 1,
        "features": len(names),
        "input_precision": "f64",
        "feature_names": names,
        "margin_threshold": THRESHOLD,
        "meta": {"dataset": dataset, "features": tag, "recipe": RECIPE},
        "model": {"linear": {"bias": bias, "weights": weights}},
    }


def main():
    parser = argparse.ArgumentParser(description="Train models/secret.json from extract_features rows.")
    parser.add_argument("features", type=Path)
    parser.add_argument("out", nargs="?", type=Path, default=REPO / "models/secret.json")
    parser.add_argument("--positive", default="secret")
    args = parser.parse_args()
    names, dataset, tag, rows = read_rows(args.features)
    bias, weights, correct, n = train(names, rows, args.positive)
    model = build(names, dataset, tag, bias, weights)
    convert = converter()
    model_id = convert.model_id(model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=2) + "\n")
    print(f"wrote {args.out} ({n} examples, {correct} correct at threshold {THRESHOLD}, {correct / n:.3%})")
    print(f"model id: {model_id}")


if __name__ == "__main__":
    main()
