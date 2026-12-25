#!/usr/bin/env python3
"""Trains a text model (docs/features.md, "Text"): TF-IDF over a vocabulary, logistic regression (#170).

    cargo build -q --release -p tot --example extract_text_features
    extract=target/release/examples/extract_text_features
    $extract terms DATASET > terms.jsonl
    python3 -I tools/train/text/train.py vocabulary terms.jsonl untrained.json
    $extract vectors untrained.json DATASET > vectors.jsonl
    python3 -I tools/train/text/train.py weights vectors.jsonl untrained.json MODEL.json --positive LABEL

`vocabulary` picks the terms, works out their IDFs and writes a model file whose weights are 0.
`weights` fits the weights on the vectors Rust gives for that file and writes the file with them. So
the trainer never works out a term or a TF-IDF value: it reads the ones the model is scored on. Each
row says which dataset and which model file it came from, and rows of another one are refused.

The fit is logistic regression with L2, the bias included: it minimizes the mean log loss plus L2/2
times the sum of the squared weights. A vector has norm 1, so with the bias the mean loss curves by
at most 1/2, and gradient descent with Nesterov's momentum reaches the only minimum in fixed steps.

Pure Python (stdlib only), and the same bytes on every platform and Python version: sums are
`math.fsum`, which rounds the exact sum once, logarithms are `decimal`'s, and `exp` is the port of
tot's own in tools/train/secret/train.py.
"""

import argparse
import decimal
import importlib.util
import json
import math
from array import array
from operator import itemgetter, mul
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TAG = "tot-text-features-v1"
# The loader's largest vocabulary (docs/model-format.md).
MAX_TERMS = 32_768
# A term of one text alone says nothing about the next one.
MIN_TEXTS = 2
L2 = 0.001
# The fit is done when no part of the gradient is larger than this.
TOLERANCE = 1e-6
MAX_STEPS = 20_000
# The most rows and vector values read: a bound on memory (16 bytes a value, held twice) and time.
MAX_ROWS = 100_000
MAX_VALUES = 50_000_000
THRESHOLD = 0.0


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows_of(path):
    """The rows of a JSON-lines file, one at a time, all of one dataset and of these text features."""
    dataset, count = None, 0
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            count += 1
            if count > MAX_ROWS:
                raise SystemExit(f"{path}: more than {MAX_ROWS} rows")
            if row.get("feature_tag") != TAG:
                raise SystemExit(f"{path}: row {row.get('id')} has the features {row.get('feature_tag')!r}, not {TAG!r}")
            dataset = dataset or row["dataset"]
            if row["dataset"] != dataset:
                raise SystemExit(f"{path}: row {row['id']} is from another dataset")
            yield row
    if not count:
        raise SystemExit(f"{path}: no rows")


def ln(numerator, denominator):
    """The logarithm of a fraction, worked out to 40 digits: the same float on every platform."""
    with decimal.localcontext(decimal.Context(prec=40)):
        return float((decimal.Decimal(numerator) / decimal.Decimal(denominator)).ln())


def vocabulary(rows, max_terms, min_texts):
    """The dataset, the terms that are in the most texts, in byte order, and their IDFs.

    Of terms in as many texts, those first in byte order are kept (Python compares strings by code
    point, which is the order of their UTF-8 bytes)."""
    texts, dataset, counts = 0, None, {}
    for row in rows:
        texts += 1
        dataset = row["dataset"]
        for term in row["terms"]:
            counts[term] = counts.get(term, 0) + 1
    kept = sorted((-n, term) for term, n in counts.items() if n >= min_texts)[:max_terms]
    if not kept:
        raise SystemExit(f"no term is in {min_texts} texts or more")
    terms = sorted((term, -n) for n, term in kept)
    idf_of = {n: 1.0 + ln(1 + texts, 1 + n) for n in {n for _, n in terms}}
    return dataset, [term for term, _ in terms], [idf_of[n] for _, n in terms]


def untrained(dataset, terms, idf):
    return {
        "format": 2,
        "features": len(terms),
        "input_precision": "f64",
        "feature_names": terms,
        "margin_threshold": THRESHOLD,
        "meta": {"dataset": dataset, "features": TAG, "recipe": "untrained; tools/train/text/train.py"},
        "text": {"idf": idf},
        "model": {"linear": {"bias": 0.0, "weights": [0.0] * len(terms)}},
    }


def picker(indexes):
    """What gives the values of a list at `indexes`, as a sequence."""
    if len(indexes) == 1:
        only = indexes[0]
        return lambda values: (values[only],)
    return itemgetter(*indexes)


def margin(bias, weights, indexes, values):
    return bias + math.fsum(map(mul, values, picker(indexes)(weights)))


def fit(vectors, wanted, features, l2, sigmoid):
    """The bias and weights that minimize the loss, and the steps it took.

    `vectors` has the indexes and the values of each text, `wanted` its label as 1.0 or 0.0."""
    texts = len(vectors)
    columns = [(array("L"), array("d")) for _ in range(features)]
    for text, (indexes, values) in enumerate(vectors):
        for i, v in zip(indexes, values):
            columns[i][0].append(text)
            columns[i][1].append(v)
    by_text = [(picker(indexes), values) for indexes, values in vectors]
    # A term of no text here keeps the weight 0, where its penalty is least.
    by_term = [(i, picker(at), values) for i, (at, values) in enumerate(columns) if at]
    # The loss curves by at most `most` (a quarter of the squared norm, the bias counted) and by at
    # least `l2`.
    most = 0.25 * 2.0 + l2
    root = math.sqrt(l2 / most)
    momentum = (1.0 - root) / (1.0 + root)
    weights, bias = [0.0] * features, 0.0
    ahead, bias_ahead = weights[:], bias
    for step in range(1, MAX_STEPS + 1):
        errors = [sigmoid(bias_ahead + math.fsum(map(mul, values, pick(ahead)))) - y for (pick, values), y in zip(by_text, wanted)]
        slope = math.fsum(errors) / texts + l2 * bias_ahead
        steepest = abs(slope)
        new = bias_ahead - slope / most
        bias_ahead, bias = new + momentum * (new - bias), new
        for i, pick, values in by_term:
            at = ahead[i]
            slope = math.fsum(map(mul, values, pick(errors))) / texts + l2 * at
            steepest = max(steepest, abs(slope))
            new = at - slope / most
            ahead[i] = new + momentum * (new - weights[i])
            weights[i] = new
        if steepest <= TOLERANCE:
            return bias, weights, step
    raise SystemExit(f"the gradient is still {steepest:g} after {MAX_STEPS} steps; raise --l2 (now {l2:g})")


def read_vectors(rows, model, model_id, positive):
    """The vectors and labels to fit, and how many texts have no term of the vocabulary: the model
    refuses to score those, so they are left out."""
    vectors, wanted, left_out, held = [], [], 0, 0
    for row in rows:
        if row["dataset"] != model["meta"]["dataset"]:
            raise SystemExit(f"row {row['id']} is from another dataset than the vocabulary")
        if row.get("model") != model_id:
            raise SystemExit(f"row {row['id']} has the vector of the model {row.get('model')}, not of this one, {model_id}")
        if not row["matched"]:
            left_out += 1
            continue
        held += len(row["values"])
        if held > MAX_VALUES:
            raise SystemExit(f"more than {MAX_VALUES} values; use fewer terms (--max-terms)")
        vectors.append((array("L", [i for i, _ in row["values"]]), array("d", [v for _, v in row["values"]])))
        wanted.append(1.0 if row["label"] == positive else 0.0)
    if 1.0 not in wanted or 0.0 not in wanted:
        raise SystemExit(f"need texts labeled {positive!r} and texts labeled otherwise")
    return vectors, wanted, left_out


def write(path, model, model_id):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"model id: {model_id}")


def main():
    parser = argparse.ArgumentParser(description="Trains a text model from extract_text_features rows.")
    steps = parser.add_subparsers(dest="step", required=True)
    v = steps.add_parser("vocabulary", help="write a model file with the terms, their IDFs and weights of 0")
    v.add_argument("terms", type=Path)
    v.add_argument("out", type=Path)
    v.add_argument("--max-terms", type=int, default=MAX_TERMS)
    v.add_argument("--min-texts", type=int, default=MIN_TEXTS, help="leave out a term that is in fewer texts")
    w = steps.add_parser("weights", help="fit the weights and write the model file with them")
    w.add_argument("vectors", type=Path)
    w.add_argument("untrained", type=Path)
    w.add_argument("out", type=Path)
    w.add_argument("--positive", required=True, help="the label a higher score stands for")
    w.add_argument("--l2", type=float, default=L2)
    args = parser.parse_args()
    convert = load_module("tot_convert", "crates/tot-model/tests/golden/convert.py")
    if args.step == "vocabulary":
        if not 1 <= args.max_terms <= MAX_TERMS or args.min_texts < 1:
            parser.error(f"--max-terms is from 1 to {MAX_TERMS} and --min-texts at least 1")
        dataset, terms, idf = vocabulary(rows_of(args.terms), args.max_terms, args.min_texts)
        model = untrained(dataset, terms, idf)
        print(f"wrote {args.out}: {len(terms)} terms, no weights yet")
        write(args.out, model, convert.model_id(model))
        return
    if not 1e-6 <= args.l2 <= 1e3:
        parser.error("--l2 is from 1e-6 to 1e3")
    model = json.loads(args.untrained.read_text(encoding="utf-8"))
    vectors, wanted, left_out = read_vectors(rows_of(args.vectors), model, convert.model_id(model), args.positive)
    sigmoid = load_module("tot_train_secret", "tools/train/secret/train.py").sigmoid
    bias, weights, took = fit(vectors, wanted, model["features"], args.l2, sigmoid)
    model["model"]["linear"] = {"bias": bias, "weights": weights}
    model["meta"]["recipe"] = (
        f"TF-IDF, logistic regression for {args.positive!r}, L2={args.l2:g} with the bias; pure Python, "
        "deterministic; tools/train/text/train.py"
    )
    right = sum((margin(bias, weights, *x) >= THRESHOLD) == (y == 1.0) for x, y in zip(vectors, wanted))
    print(f"wrote {args.out}: {took} steps, {right} right of the {len(wanted)} texts it was fitted on, {left_out} left out")
    write(args.out, model, convert.model_id(model))


if __name__ == "__main__":
    main()
