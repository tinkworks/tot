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

The trees are read at input_precision "f32", as XGBoost reads its inputs, and the linear model at
"f64", so the golden tests cover both. rt-gen trains without missing values and records no default
direction, so odd-numbered trees send a missing value right and even-numbered ones left.

It also writes EXTRA rows that rt-gen did not make, with a `margin` each and no reference: even ones
have some features missing (NaN, written as null), which the trees route by `missing` and the linear
model refuses (its margin is null); odd ones are off the f32 grid, with one feature set to the f64
just below an f32 threshold, which rounds up to the threshold under "f32" and so goes right where an
f64 reading would go left.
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
EXTRA = 8


def f32(v):
    """The f32 nearest v (round to nearest, ties to even), widened to a double: the value rt-gen
    meant, and how an "f32" model reads an input. Past the f32 range it is an infinity, as Rust's
    `x as f32` gives (struct refuses to pack it); NaN stays NaN."""
    try:
        return struct.unpack("<f", struct.pack("<f", float(v)))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


def read(precision, v):
    """An input value as a model of this input_precision reads it."""
    return f32(v) if precision == "f32" else v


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
        "input_precision": "f64",
        "margin_threshold": 0.0,
        "meta": {"source": "bench/runtimes rt-gen linear.json"},
        "model": {"linear": {"bias": f32(m["bias"]), "weights": [f32(w) for w in m["weights"]]}},
    }


def trees(src):
    learner = json.loads(Path(src, "gbdt.json").read_text())["learner"]
    p = f32(float(learner["learner_model_param"]["base_score"]))
    out = []
    for n, t in enumerate(learner["gradient_booster"]["model"]["trees"]):
        missing = "right" if n % 2 else "left"
        nodes = []
        for lc, rc, si, sc in zip(t["left_children"], t["right_children"], t["split_indices"], t["split_conditions"]):
            if lc < 0:
                nodes.append({"leaf": f32(sc)})
            else:
                nodes.append({"split": {"feature": si, "threshold": f32(sc), "left": lc, "right": rc, "missing": missing}})
        out.append({"nodes": nodes})
    return {
        "format": 1,
        "features": FEATURES,
        "input_precision": "f32",
        "margin_threshold": 0.0,
        "meta": {"source": "bench/runtimes rt-gen gbdt.json"},
        "model": {"trees": {"base_score": math.log(p / (1.0 - p)), "trees": out}},
    }


def margin(model, x, sides=None):
    """The raw margin, or None where the format refuses the input (a missing value for a linear
    model). Each input is read at the model's input_precision first. `sides`, if given, counts
    which side each missing value went."""
    precision = model["input_precision"]
    body = model["model"]
    if "linear" in body:
        if any(math.isnan(v) for v in x):
            return None
        m = body["linear"]["bias"]
        for w, v in zip(body["linear"]["weights"], x):
            product = w * read(precision, v)
            m = m + product
        return m
    m = body["trees"]["base_score"]
    for tree in body["trees"]["trees"]:
        i = 0
        while "split" in tree["nodes"][i]:
            s = tree["nodes"][i]["split"]
            if precision == "f32":
                assert f32(s["threshold"]) == s["threshold"], s
            v = read(precision, x[s["feature"]])
            if math.isnan(v):
                side = s["missing"]
                if sides is not None:
                    sides[side] = sides.get(side, 0) + 1
            else:
                side = "left" if v < s["threshold"] else "right"
            i = s[side]
        m = m + tree["nodes"][i]["leaf"]
    return m


def extra_rows(rows, gbdt):
    """EXTRA rows from the first ones: even ones with features missing, odd ones off the f32 grid
    with one value the f64 just below an f32 threshold of the trees."""
    out = []
    trees = gbdt["model"]["trees"]["trees"]
    for j in range(EXTRA):
        x = list(rows[j])
        if j % 2 == 0:
            for f in (0, j + 1, (j + 7) % FEATURES, (j + 13) % FEATURES, (j + 21) % FEATURES):
                x[f] = math.nan
        else:
            x = [v + v * 2.0**-35 for v in x]
            root = trees[j]["nodes"][0]["split"]
            x[root["feature"]] = math.nextafter(root["threshold"], -math.inf)
        out.append(x)
    return out


def nulls(xs):
    """JSON has no NaN: a missing value is written as null."""
    return [None if v is not None and math.isnan(v) else v for v in xs]


def main():
    src, dst = sys.argv[1], Path(sys.argv[2])
    xs = read_f32s(Path(src, "test-x.f32"), ROWS * FEATURES)
    rows = [xs[i * FEATURES : (i + 1) * FEATURES] for i in range(ROWS)]
    models = (("linear", linear(src)), ("gbdt", trees(src)))
    extra = extra_rows(rows, models[1][1])
    golden = {"rows": rows, "extra_rows": [nulls(x) for x in extra]}
    for name, model in models:
        (dst / f"{name}.json").write_text(dump(model))
        print(f"{name}: {model_id(model)}")
        ref = read_f32s(Path(src, f"ref-{name}.f32"), ROWS)
        margins = [margin(model, x) for x in rows]
        for m, r in zip(margins, ref):
            assert abs(1.0 / (1.0 + math.exp(-m)) - r) < 1e-5, (name, m, r)
        sides = {}
        extra_margins = [margin(model, x, sides) for x in extra]
        if name == "gbdt":
            # The extra rows send missing values both ways, and the f32 reading changes a margin.
            assert sides.get("left", 0) > 0 and sides.get("right", 0) > 0, sides
            as_f64 = dict(model, input_precision="f64")
            changed = [j for j, x in enumerate(extra) if margin(as_f64, x) != extra_margins[j]]
            assert any(j % 2 for j in changed), changed
            print(f"gbdt: missing values went {sides}; f32 reading changed extra rows {changed}")
        golden[name] = {"margin": margins, "reference": ref, "extra_margin": extra_margins}
    (dst / "rows.json").write_text(dump(golden))


if __name__ == "__main__":
    main()
