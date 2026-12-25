#!/usr/bin/env bash
# Tests for tools/train/text/train.py without Rust: which terms make the vocabulary, their IDFs, that
# the fit is the loss's minimum, that a second run writes the same bytes, and what is refused. The
# rows are made here; scripts/ci/check-generated.sh runs the trainer on the ones Rust gives.
# Run: bash scripts/ci/train-text.test.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)

python3 -I - "$here/../../tools/train/text/train.py" <<'E'
import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

path = sys.argv.pop(1)
spec = importlib.util.spec_from_file_location("train", path)
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
convert = train.load_module("convert", "crates/tot-model/tests/golden/convert.py")
sigmoid = train.load_module("secret", "tools/train/secret/train.py").sigmoid


def terms_row(name, terms, **over):
    return dict({"id": name, "label": "ham", "dataset": "sha256:d", "feature_tag": train.TAG, "terms": dict.fromkeys(terms, 1)}, **over)


def run(*args):
    """What the script prints when run with `args`; raises SystemExit where it refuses."""
    out, argv = io.StringIO(), sys.argv
    sys.argv = ["train.py", *map(str, args)]
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            train.main()
    finally:
        sys.argv = argv
    return out.getvalue()


class Vocabulary(unittest.TestCase):
    rows = [terms_row("a", ["w:b", "w:é", "w:z"]), terms_row("b", ["w:b", "w:é", "w:a"]), terms_row("c", ["w:b", "w:a", "w:once"])]

    def test_terms_of_enough_texts_in_byte_order_with_their_idfs(self):
        dataset, terms, idf = train.vocabulary(self.rows, 10, 2)
        self.assertEqual((dataset, terms), ("sha256:d", ["w:a", "w:b", "w:é"]))
        # 1 + ln((1 + 3) / (1 + n)): "w:b" is in every text.
        self.assertEqual(idf[1], 1.0)
        self.assertAlmostEqual(idf[0], 1.0 + math.log(4 / 3), places=15)
        self.assertEqual(idf[0], idf[2])

    def test_the_terms_of_most_texts_are_kept_and_ties_go_by_bytes(self):
        self.assertEqual(train.vocabulary(self.rows, 2, 1)[1], ["w:a", "w:b"])

    def test_no_term_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "no term is in 4 texts"):
            train.vocabulary(self.rows, 10, 4)


class Fit(unittest.TestCase):
    half = math.sqrt(0.5)
    vectors = [
        (array("L", [0]), array("d", [1.0])),
        (array("L", [0, 1]), array("d", [half, half])),
        (array("L", [1, 2]), array("d", [half, half])),
        (array("L", [2]), array("d", [1.0])),
        (array("L", [1]), array("d", [1.0])),
    ]
    wanted = [1.0, 1.0, 0.0, 0.0, 1.0]

    def loss(self, bias, weights, l2):
        total = 0.0
        for (indexes, values), y in zip(self.vectors, self.wanted):
            m = train.margin(bias, weights, indexes, values)
            total += math.log1p(math.exp(-m if y else m))
        return total / len(self.wanted) + l2 / 2 * (bias * bias + sum(w * w for w in weights))

    def test_no_step_away_from_the_fit_lowers_the_loss(self):
        for l2 in (0.001, 0.1):
            bias, weights, _ = train.fit(self.vectors, self.wanted, 4, l2, sigmoid)
            least = self.loss(bias, weights, l2)
            for i in range(-1, 4):
                for by in (-0.01, 0.01):
                    moved = [w + (by if j == i else 0.0) for j, w in enumerate(weights)]
                    self.assertGreater(self.loss(bias + (by if i < 0 else 0.0), moved, l2), least, (l2, i, by))
            self.assertEqual(weights[3], 0.0, "a term of no text")
            self.assertGreater(weights[0], 0.0)
            self.assertLess(weights[2], 0.0)

    def test_a_fit_that_does_not_end_is_refused(self):
        steps, train.MAX_STEPS = train.MAX_STEPS, 3
        try:
            with self.assertRaisesRegex(SystemExit, "raise --l2"):
                train.fit(self.vectors, self.wanted, 4, 0.001, sigmoid)
        finally:
            train.MAX_STEPS = steps


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.terms, self.vectors = self.dir / "terms.jsonl", self.dir / "vectors.jsonl"
        self.untrained, self.out = self.dir / "untrained.json", self.dir / "model.json"
        self.jsonl(self.terms, [terms_row("a", ["w:b", "w:a"]), terms_row("b", ["w:b", "w:a"])])
        run("vocabulary", self.terms, self.untrained)
        self.id = convert.model_id(json.loads(self.untrained.read_text()))
        self.rows = [self.row("a", "spam", [[0, 1.0]]), self.row("b", "ham", [[1, 1.0]]), self.row("c", "ham", [])]

    def jsonl(self, path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def row(self, name, label, values, **over):
        row = {"id": name, "label": label, "dataset": "sha256:d", "feature_tag": train.TAG, "model": self.id}
        return dict(row, matched=len(values), values=values, **over)

    def weights(self, rows, *more):
        self.jsonl(self.vectors, rows)
        return run("weights", self.vectors, self.untrained, self.out, "--positive", "spam", *more)

    def test_the_file_keeps_its_vocabulary_and_gets_weights(self):
        said = self.weights(self.rows)
        self.assertIn("2 right of the 2 texts it was fitted on, 1 left out", said)
        before, after = json.loads(self.untrained.read_text()), json.loads(self.out.read_text())
        self.assertIn(convert.model_id(after), said)
        self.assertGreater(after["model"]["linear"]["weights"][0], 0.0)
        self.assertLess(after["model"]["linear"]["weights"][1], 0.0)
        for model in (before, after):
            del model["model"], model["meta"]["recipe"]
        self.assertEqual(before, after)
        first = self.out.read_bytes()
        self.weights(self.rows)
        self.assertEqual(self.out.read_bytes(), first)

    def test_rows_that_do_not_belong_are_refused(self):
        other = dict(self.rows[1])
        for change, why in [
            ({"model": "sha256:other"}, "not of this one"),
            ({"dataset": "sha256:other"}, "another dataset"),
            ({"feature_tag": "tot-text-features-v0"}, "has the features"),
        ]:
            with self.assertRaisesRegex(SystemExit, why):
                self.weights([self.rows[0], dict(other, **change)])
        with self.assertRaisesRegex(SystemExit, "from another dataset than the vocabulary"):
            self.weights([dict(r, dataset="sha256:other") for r in self.rows])
        with self.assertRaisesRegex(SystemExit, "need texts labeled 'spam'"):
            self.weights(self.rows[1:])
        with self.assertRaisesRegex(SystemExit, "no rows"):
            self.weights([])
        self.assertFalse(self.out.exists())


result = unittest.main(argv=["train-text"], exit=False, verbosity=0).result
sys.exit(0 if result.wasSuccessful() else 1)
E
echo "train-text.test.sh: ok"
