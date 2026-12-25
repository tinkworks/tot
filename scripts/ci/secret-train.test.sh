#!/usr/bin/env bash
# Tests for tools/datasets/gen_secret_train.py on a stand-in for the real text: two builds write the same
# bytes, each part is in, and a wrong set or a folder in a repository is refused.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)

python3 -I - "$here/../../tools/datasets/gen_secret_train.py" <<'E'
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

path = sys.argv.pop(1)
spec = importlib.util.spec_from_file_location("gen", path)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


class Build(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="tot-test-")
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name).resolve()
        manifest = {"format": 1, "name": "stand-in", "provenance": {"license": "MIT"}}
        self.real = {"id": "r", "input": "a\u2028b", "label": "not_secret", "meta": {"prefix": "x "}}
        gen.write(manifest, self.tmp / "set", [self.real])
        self.pinned = gen.REAL_ID
        gen.REAL_ID = json.loads((self.tmp / "set/manifest.json").read_text("utf-8"))["examples"]["id"]

    def tearDown(self):
        gen.REAL_ID = self.pinned

    def build(self, out):
        sys.argv = ["gen", str(self.tmp / "set"), str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            gen.main()
        return (out / "manifest.json").read_bytes(), (out / "examples.jsonl").read_bytes()

    def test_two_builds_write_the_same_bytes(self):
        self.assertEqual(self.build(self.tmp / "a"), self.build(self.tmp / "b"))

    def test_every_part_is_in_once(self):
        self.build(self.tmp / "a")
        examples = gen.rows(self.tmp / "a")
        self.assertEqual(examples[0], self.real)
        ids = [e["id"] for e in examples]
        self.assertEqual(len(ids), len(set(ids)))
        parts = {p: [e for e in examples if e["id"].startswith(p + "-")] for p in ("synthetic", "named")}
        self.assertEqual({p: len(e) for p, e in parts.items()}, {"synthetic": 1846, "named": 711})
        for e in parts["synthetic"]:
            self.assertLessEqual(set(e.get("meta", {})), {"prefix", "surrounding"}, "as erk shows it")
        self.assertTrue(all({"name", "path"} & set(e["meta"]) for e in parts["named"]))

    def test_a_family_left_out_is_in_neither_part(self):
        for family, there in (("password_value", 39), ("hex_token", 10)):
            count = lambda without: sum(f"-{family}-" in e["id"] for e in gen.synthetic(without))
            self.assertEqual((count([]), count([family])), (there, 0), family)

    def test_the_made_up_passwords_reach_the_length_of_a_certificate_line(self):
        lengths = {len(e["input"]) for e in gen.made_up() if e["meta"]["source"] == "command_line_long_65"}
        self.assertEqual(lengths, {65})

    def test_lines_of_a_private_key_are_kept_on_their_own_in_a_diff_and_in_a_block(self):
        lines = [e for e in gen.made_up() if e["meta"]["source"] == "alone_key_line"]
        self.assertEqual({(e["input"][0] if len(e["input"]) == 65 else "", len(e["input"])) for e in lines}, {("", 64), ("+", 65), ("-", 65)})
        self.assertEqual({e["label"] for e in lines}, {"secret"})
        self.assertEqual({e["meta"]["surrounding"].count("\n") for e in lines}, {0, 4})

    def test_another_set_is_refused(self):
        gen.REAL_ID = self.pinned
        with self.assertRaisesRegex(SystemExit, "^SET is sha256:.*, not sha256:"):
            self.build(self.tmp / "a")
        self.assertFalse((self.tmp / "a").exists())

    def test_a_folder_in_a_repository_is_refused(self):
        for entry in (".git", ".jj"):
            (self.tmp / f"in{entry}" / entry).mkdir(parents=True)
            with self.assertRaisesRegex(SystemExit, "inside a repository"):
                self.build(self.tmp / f"in{entry}" / "deep/out")


result = unittest.main(argv=["secret-train"], exit=False, verbosity=0).result
sys.exit(0 if result.wasSuccessful() else 1)
E
echo "gen_secret_train.py: ok"
