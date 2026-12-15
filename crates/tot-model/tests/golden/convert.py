#!/usr/bin/env python3
"""Regenerates the golden models and rows from the runtime benchmark's toy models (bench/runtimes).

    (cd bench/runtimes && cargo build --release --locked -p rt-gen)
    bench/runtimes/target/release/rt-gen OUT
    python3 crates/tot-model/tests/golden/convert.py OUT crates/tot-model/tests/golden

rt-gen trains from a fixed seed, so the same toolchain writes the same files. This script converts
its linear model and its 100 trees (a subset of XGBoost's JSON layout, f32 values) to tot's model
format, prints each model's id (computed here from its own canonical form, an independent check of
the Rust one), and writes the first ROWS test rows with two expectations for each:

- `margin`: the raw margin, computed here in Python's IEEE doubles in the format's fixed order
  (bias or base score first, then each term; each product rounded before it is added). The
  evaluator must match it bit for bit: an independent implementation of the same rule.
- `reference`: rt-gen's own probability (an f32). sigmoid(margin) must agree to within 1e-5; the
  base score went through a probability printed to 6 digits, so it is close, not exact.
"""

import decimal
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

FEATURES = 32
ROWS = 16


def f32(v):
    """The f32 nearest v, widened to a double: the value rt-gen meant."""
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def read_f32s(path, count):
    data = Path(path).read_bytes()[: 4 * count]
    return list(struct.unpack(f"<{count}f", data))


def number(v):
    """A float in the canonical form (docs/model-format.md): its exact decimal value, in scientific
    notation with no trailing zeros: one digit, then "." and the rest if any, then "e" and the
    exponent. 1e0, -2.5e-7, 0e0, and 0.1 is 1.000000000000000055511151231257827021181583404541015625e-1."""
    if not math.isfinite(v):
        raise ValueError(v)
    if v == 0:
        return "-0e0" if math.copysign(1.0, v) < 0 else "0e0"
    sign, digits, exp = decimal.Decimal(v).as_tuple()  # exact; no context rounding
    d = "".join(map(str, digits)).rstrip("0")
    exp += len(digits) - len(d)
    mantissa = d[0] + ("." + d[1:] if len(d) > 1 else "")
    return ("-" if sign else "") + mantissa + "e" + str(len(d) - 1 + exp)


def string(s):
    """A string in the canonical form: " and \\ escaped, U+0000 to U+001F as \\u00xx."""
    out = []
    for c in s:
        if c in '"\\':
            out.append("\\" + c)
        elif ord(c) < 0x20:
            out.append(f"\\u{ord(c):04x}")
        else:
            out.append(c)
    return '"' + "".join(out) + '"'


def canonical(obj):
    """Compact JSON, keys in the order given (the converter builds them in the format's order)."""
    if isinstance(obj, bool) or obj is None:
        raise TypeError(obj)
    if isinstance(obj, float):
        return number(obj)
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, str):
        return string(obj)
    if isinstance(obj, list):
        return "[" + ",".join(canonical(v) for v in obj) + "]"
    return "{" + ",".join(string(k) + ":" + canonical(v) for k, v in obj.items()) + "}"


def dump(obj):
    """Readable JSON (Python's shortest repr for numbers): any spelling loads the same model."""
    return json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"


def model_id(model):
    """The id: SHA-256 of the domain tag, a newline, and the canonical form with its final newline."""
    return "sha256:" + hashlib.sha256(b"tot-model-v1\n" + (canonical(model) + "\n").encode()).hexdigest()


def linear(src):
    m = json.loads(Path(src, "linear.json").read_text())
    return {
        "format": 1,
        "features": FEATURES,
        "margin_threshold": 0.0,
        "meta": {"source": "bench/runtimes rt-gen linear.json"},
        "model": {"linear": {"bias": f32(m["bias"]), "weights": [f32(w) for w in m["weights"]]}},
    }


def trees(src):
    learner = json.loads(Path(src, "gbdt.json").read_text())["learner"]
    p = f32(float(learner["learner_model_param"]["base_score"]))
    out = []
    for t in learner["gradient_booster"]["model"]["trees"]:
        nodes = []
        for lc, rc, si, sc in zip(t["left_children"], t["right_children"], t["split_indices"], t["split_conditions"]):
            if lc < 0:
                nodes.append({"leaf": f32(sc)})
            else:
                nodes.append({"split": {"feature": si, "threshold": f32(sc), "left": lc, "right": rc, "missing": "left"}})
        out.append({"nodes": nodes})
    return {
        "format": 1,
        "features": FEATURES,
        "margin_threshold": 0.0,
        "meta": {"source": "bench/runtimes rt-gen gbdt.json"},
        "model": {"trees": {"base_score": math.log(p / (1.0 - p)), "trees": out}},
    }


def margin(model, x):
    body = model["model"]
    if "linear" in body:
        m = body["linear"]["bias"]
        for w, v in zip(body["linear"]["weights"], x):
            product = w * v
            m = m + product
        return m
    m = body["trees"]["base_score"]
    for tree in body["trees"]["trees"]:
        i = 0
        while "split" in tree["nodes"][i]:
            s = tree["nodes"][i]["split"]
            i = s["left"] if x[s["feature"]] < s["threshold"] else s["right"]
        m = m + tree["nodes"][i]["leaf"]
    return m


def main():
    src, dst = sys.argv[1], Path(sys.argv[2])
    xs = read_f32s(Path(src, "test-x.f32"), ROWS * FEATURES)
    rows = [xs[i * FEATURES : (i + 1) * FEATURES] for i in range(ROWS)]
    golden = {"rows": rows}
    for name, model in (("linear", linear(src)), ("gbdt", trees(src))):
        (dst / f"{name}.json").write_text(dump(model))
        print(f"{name}: {model_id(model)}")
        ref = read_f32s(Path(src, f"ref-{name}.f32"), ROWS)
        margins = [margin(model, x) for x in rows]
        for m, r in zip(margins, ref):
            assert abs(1.0 / (1.0 + math.exp(-m)) - r) < 1e-5, (name, m, r)
        golden[name] = {"margin": margins, "reference": ref}
    (dst / "rows.json").write_text(dump(golden))


if __name__ == "__main__":
    main()
