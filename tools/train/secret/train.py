#!/usr/bin/env python3
"""Trains the linear secret-vs-not model from feature rows: the one shipped until 2026-12-25 (issue #11).

    cargo run -q -p tot --example extract_features -- --features tot-string-features-v2 datasets/secret-vs-not > /tmp/secret-features.jsonl
    python3 -I tools/train/secret/train.py /tmp/secret-features.jsonl apps/tot/tests/models/secret-1.1.0.json

The feature rows come from `apps/tot/examples/extract_features.rs`, which calls the same
`tot_model::features::extract` and `Context` keys `tot eval` uses, so training sees exactly the
features inference computes. The trainer is pure Python (stdlib only): deterministic full-batch
logistic regression on standardized features with the Adam optimizer, then converted back to the
raw feature scale for the model file. The model is a linear model in tot's format
(docs/model-format.md), input precision f64, margin threshold 0.0 (the threshold policy is #13).

The output is written with sorted `meta` keys so `convert.model_id` (reused from the golden
converter, as the exporter does) gives the same id the Rust loader computes; it is printed.
"""

import argparse
import importlib.util
import json
import math
import struct
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RECIPE = (
    "logistic regression on standardized features, Adam lr=0.05, 2000 epochs, L2=0.001; "
    "pure Python, deterministic; tools/train/secret/train.py"
)
EPOCHS = 2000
LEARNING_RATE = 0.05
L2 = 0.001
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
THRESHOLD = 0.0
# The most feature rows the trainer reads: a bound on its memory and time (about 1 KiB a row).
MAX_ROWS = 100_000


def converter():
    path = REPO / "crates/tot-model/tests/golden/convert.py"
    spec = importlib.util.spec_from_file_location("tot_convert", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _from_bits(bits):
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


# tot_model::math::exp: fdlibm's e_exp.c, ported so training's arithmetic is the same bits on
# every platform (the platform math.exp differs in the last bit between macOS and Linux).
_LN2 = _from_bits(0x3FE62E42FEFA39EF)
_LN2_HI = _from_bits(0x3FE62E42FEE00000)
_LN2_LO = _from_bits(0x3DEA39EF35793C76)
_INV_LN2 = _from_bits(0x3FF71547652B82FE)
_HALF_LN2 = 0.5 * _LN2
_THREE_HALVES_LN2 = 1.5 * _LN2
_OVERFLOW = _from_bits(0x40862E42FEFA39EF)
_UNDERFLOW = _from_bits(0xC0874910D52D3051)
_P = [_from_bits(b) for b in (0x3FC555555555553E, 0xBF66C16C16BEBD93, 0x3F11566AAF25DE2C, 0xBEBBBD41C5D26BF1, 0x3E66376972BEA4D0)]


def _scale(y, n):
    def pow2(e):
        return _from_bits((e + 1023) << 52)
    if n > 1023:
        y *= pow2(1023)
        n -= 1023
        if n > 1023:
            y *= pow2(1023)
            n = min(n - 1023, 1023)
    elif n < -1022:
        y *= pow2(-1022) * pow2(53)
        n += 1022 - 53
        if n < -1022:
            y *= pow2(-1022) * pow2(53)
            n = max(n + 1022 - 53, -1022)
    return y * pow2(n)


def tot_exp(x):
    if math.isnan(x):
        return x
    if x > _OVERFLOW:
        return math.inf
    if x < _UNDERFLOW:
        return 0.0
    if abs(x) > _HALF_LN2:
        if abs(x) >= _THREE_HALVES_LN2:
            k = int(_INV_LN2 * x + (-0.5 if x < 0.0 else 0.5))
        elif x < 0.0:
            k = -1
        else:
            k = 1
        kf = float(k)
        hi, lo = x - kf * _LN2_HI, kf * _LN2_LO
    elif abs(x) > _from_bits(0x3E30000000000000):
        hi, lo, k = x, 0.0, 0
    else:
        return 1.0 + x
    r = hi - lo
    rr = r * r
    c = r - rr * (_P[0] + rr * (_P[1] + rr * (_P[2] + rr * (_P[3] + rr * _P[4]))))
    y = 1.0 + (r * c / (2.0 - c) - lo + hi)
    return y if k == 0 else _scale(y, k)


def sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + tot_exp(-z))
    e = tot_exp(z)
    return e / (1.0 + e)


def read_rows(path):
    rows = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        if len(rows) == MAX_ROWS:
            raise SystemExit(f"{path}: more than {MAX_ROWS} feature rows")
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


def _sum(values):
    # Sequential left-to-right addition: Python 3.12's built-in sum() uses compensated
    # summation for floats while older Pythons do not, and CI's Python differs from macOS's.
    total = 0.0
    for value in values:
        total += value
    return total


def train(names, rows, positive):
    xs = [[float(f["value"]) for f in row["features"]] for row in rows]
    ys = [1.0 if row["label"] == positive else 0.0 for row in rows]
    n, d = len(xs), len(names)
    if not any(y == 1.0 for y in ys) or not any(y == 0.0 for y in ys):
        raise SystemExit("need both labels")
    mean = [_sum([x[j] for x in xs]) / n for j in range(d)]
    scale = []
    for j in range(d):
        var = _sum([(x[j] - mean[j]) ** 2 for x in xs]) / n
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
            z = b + _sum([w[j] * x[j] for j in range(d)])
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
    raw_bias = b - _sum([w[j] * mean[j] / scale[j] for j in range(d)])
    # Re-evaluate on the raw scale for the printed training accuracy.
    correct = sum(1 for x, y in zip(xs, ys) if (raw_bias + _sum([raw_weights[j] * x[j] for j in range(d)]) >= THRESHOLD) == (y == 1.0))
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
