#!/usr/bin/env bash
# Tests for tools/datasets/gen_secret_train.py on a stand-in for the real text: two builds write the same
# bytes, each part is in, and a wrong set or a folder in a repository is refused.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)

python3 -I - "$here/../../tools/datasets/gen_secret_train.py" <<'E'
import base64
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
        self.assertEqual({p: len(e) for p, e in parts.items()}, {"synthetic": 3908, "named": 711})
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

    def test_no_kind_of_value_ends_where_the_harmless_ones_go_on(self):
        lengths = {}
        for e in gen.made_up():
            lengths.setdefault(e["meta"]["source"], []).append(len(e["input"]))
        self.assertEqual({n - 1 for n in lengths["alone_key_line_long"]} & {70, 76}, {70, 76})
        self.assertLessEqual(max(lengths["long_token"]), 512, "erk's maximum")
        for low in (65, 130, 260):
            self.assertGreater(sum(low <= n < 2 * low for n in lengths["long_token"]), 100, low)

    def test_a_token_after_a_digest_word_has_no_digests_length(self):
        tokens = [e for e in gen.made_up() if e["meta"]["source"] == "digest_word_token"]
        self.assertEqual((len(tokens), {e["label"] for e in tokens}), (240, {"secret"}))
        self.assertFalse({len(e["input"]) for e in tokens} & set(gen.BASE64_DIGESTS))

    def test_joined_passwords_have_the_bytes_that_join_words(self):
        values = [e["input"] for e in gen.made_up() if e["meta"]["source"] == "joined_password"]
        self.assertEqual(len(values), 160)
        self.assertGreater(sum(any(b in v for b in "-_.") for v in values), 120)

    def test_secrets_that_hold_words(self):
        values = lambda family: [e["input"] for e in gen.made_up() if e["meta"]["source"] == family]
        passwords, tokens = values("word_password"), values("prefixed_token")
        self.assertEqual((len(passwords), len(tokens)), (60, 64))
        for value in passwords:
            self.assertRegex(value, r"^[A-Z0-9a-z][A-Za-z0-9_.-]+[0-9][!@#$%&*?]$")
            self.assertGreater(len(value), 13)
        for value in tokens:
            self.assertRegex(value, r"^(([a-z0-9]+)[-_]){2,3}[A-Za-z0-9_-]{20,47}$")
        for value in passwords + tokens:
            words = [*gen.WORDS, *(word.translate(gen.DIGIT_LETTERS) for word in gen.WORDS)]
            self.assertTrue(any(word in value.lower() for word in words), value)
        encoded = [json.loads(base64.b64decode(v, validate=True)) for v in values("encoded_credentials")]
        self.assertEqual([len(fields) for fields in encoded], [2] * 24)
        self.assertEqual({v.count("/") for v in values("path_token")}, {1, 2})

    def test_a_padded_value_is_base64(self):
        for n in range(4, 20):
            value = gen.padded("A" * n)
            self.assertEqual((len(value) % 4, len(value) <= n + 2), (0, True), n)
            base64.b64decode(value, validate=True)

    def test_a_key_files_lines_hold_its_private_part(self):
        layouts = {}
        for layout, width, data, hidden in gen.key_files(gen.Stream("test")):
            self.assertIn(hidden, data)
            layouts[layout] = (width, len(data))
        self.assertEqual({k: v for k, v in layouts.items() if not k.startswith("ssh")}, {"sec1-p256": (64, 121), "pkcs8-p256": (64, 138), "pkcs8-ed25519": (64, 48)}, "as openssl writes them")
        lines = [(layout, line) for layout, line, _, _ in gen.private_lines(gen.Stream("test"))]
        self.assertEqual({layout for layout, _ in lines}, set(layouts))
        starts = {layout: line[:9] for layout, line in lines if "ssh" not in layout}
        self.assertEqual((starts["sec1-p256"], starts["pkcs8-ed25519"]), ("MHcCAQEEI", "MC4CAQAwB"))
        self.assertFalse([line for _, line in lines if line.startswith("b3BlbnNzaC1rZXktdjE")], "the first line of an OpenSSH key holds no private part")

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
