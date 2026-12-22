#!/usr/bin/env bash
# Tests for tools/datasets/gen_secret_real_text.py with no network and no erk build: the context it
# cuts (erk's Context::around, tot's prefix and surrounding), every rule that drops a finding or a
# planted secret, and that two builds of a small local repository write the same bytes. erk is a
# stub that flags long mixed-case words as high-entropy and `password =` lines as a context finding.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)

python3 -I - "$here/../../tools/datasets/gen_secret_real_text.py" <<'E'
import importlib.util
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

path = sys.argv.pop(1)
spec = importlib.util.spec_from_file_location("gen", path)
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

# A stand-in for `erk scan --json -`: mixed-case alphanumeric words of 20 bytes or more are
# high-entropy, unless a `password =` on their line makes them a context finding, as erk reports.
STUB = r'''#!/usr/bin/env python3
import json, re, sys
data = sys.stdin.buffer.read()
findings = []
for m in re.finditer(rb"[A-Za-z0-9_-]{20,}", data):
    w = m.group(0)
    if not (re.search(rb"[a-z]", w) and re.search(rb"[A-Z]", w) and re.search(rb"[0-9]", w)):
        continue
    line_start = data.rfind(b"\n", 0, m.start()) + 1
    kind = "secret-assignment" if b"password =" in data[line_start:m.start()] else "high-entropy"
    findings.append({"kind": kind, "placeholder": "[ERK:x:00000000]", "start": m.start(), "end": m.end()})
print(json.dumps({"version": 1, "source": None, "findings": findings, "count": len(findings)}))
sys.exit(1 if findings else 0)
'''
NOBODY = gen.People(set(), set())
TOKEN = b"Q7vXk2Lm9PzR4tYw8NbC"  # 20 bytes, mixed case and digits: the stub flags it
OTHER = b"Hd3Kq8ZrT1mWv5XyLp0S"


def doc(data, kind="doc", file="docs/notes.md"):
    return {"id": f"r:{kind}:{file}", "repo": "r", "kind": kind, "commit": "c" * 40, "file": file, "data": data}


def entropy(data, value):
    at = data.index(value)
    return {"kind": "high-entropy", "start": at, "end": at + len(value)}


def git(cwd, *args):
    env = {"PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "TZ": "UTC"}
    env.update({"GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z"})
    who = ["-c", "user.name=Ada Example", "-c", "user.email=1234+ada-example@users.noreply.github.com"]
    return subprocess.run(["git", *who, *args], cwd=cwd, check=True, capture_output=True, env=env).stdout


class Context(unittest.TestCase):
    """The cut is erk's Context::around; the meta is what tot's classify derives from it."""

    def test_keeps_up_to_the_bound_each_side_and_says_what_was_left_out(self):
        data = bytes(range(200))
        before, after, tb, ta = gen.around(data, 100, 110, 8)
        self.assertEqual((before, after, tb, ta), (data[92:100], data[110:118], True, True))
        before, after, tb, ta = gen.around(data, 3, 10, 8)
        self.assertEqual((before, tb), (data[0:3], False))
        before, after, tb, ta = gen.around(data, 195, 200, 8)
        self.assertEqual((after, ta), (b"", False))

    def test_the_default_bound_is_256_bytes(self):
        data = b"a" * 1000
        before, after, tb, ta = gen.around(data, 500, 520)
        self.assertEqual((len(before), len(after)), (256, 256))
        before, after, tb, ta = gen.around(data, 256, 276)
        self.assertEqual((len(before), tb), (256, False))

    def test_a_reversed_or_out_of_range_span_is_clamped(self):
        data = b"0123456789"
        self.assertEqual(gen.around(data, 8, 3, 2), (b"67", b"89", True, False))
        self.assertEqual(gen.around(data, 50, 60, 2), (b"89", b"", True, False))

    def test_prefix_is_the_last_line_of_before_and_surrounding_joins_both_sides(self):
        self.assertEqual(gen.feature_context(b"one\ntwo = ", b";\nthree"), (b"two = ", b"one\ntwo = \n;\nthree"))
        self.assertEqual(gen.feature_context(b"a\rb ", b""), (b"b ", b"a\rb "))
        self.assertEqual(gen.feature_context(b"", b" tail"), (b"", b" tail"))

    def test_an_example_carries_the_cut_as_meta(self):
        data = b"x" * 300 + b"\nlet v = " + TOKEN + b";\n" + b"y" * 10
        start = data.index(TOKEN)
        ex = gen.example("n", 1, "not_secret", TOKEN, data, start, start + len(TOKEN), doc(data, "doc", "a.md"), "doc")
        meta = ex["meta"]
        self.assertEqual(ex["input"], TOKEN.decode())
        self.assertEqual(meta["prefix"], "let v = ")
        self.assertEqual(meta["before_bytes"], "256")
        self.assertEqual(meta["after_bytes"], "12")
        self.assertEqual((meta["truncated_before"], meta["truncated_after"]), ("true", "false"))
        self.assertEqual(meta["surrounding"], data[start - 256 : start].decode() + "\n" + data[start + 20 :].decode())
        self.assertNotIn("path", meta, "erk passes no path, so the reserved key stays empty")
        self.assertEqual(meta["file"], "a.md")


class NegativeRules(unittest.TestCase):
    def judge(self, data, findings, people=NOBODY, file="docs/notes.md"):
        kept, drops, live = gen.judge_negatives(doc(data, file=file), findings, people)
        return kept, drops

    def test_a_plain_finding_is_kept(self):
        data = b"The build id is " + TOKEN + b" today.\n"
        self.assertEqual(self.judge(data, [entropy(data, TOKEN)]), ([(16, 36)], []))

    def test_another_detector_in_the_context_drops_it(self):
        data = b"see " + TOKEN + b"\n" + b"z" * 100 + b"password = " + OTHER + b"\n"
        other = dict(entropy(data, OTHER), kind="secret-assignment")
        self.assertEqual(self.judge(data, [entropy(data, TOKEN), other]), ([], ["other_detector"]))
        far = b"see " + TOKEN + b"\n" + b"z" * 300 + b"password = " + OTHER + b"\n"
        other = dict(entropy(far, OTHER), kind="aws-access-key-id")
        self.assertEqual(len(self.judge(far, [entropy(far, TOKEN), other])[0]), 1, "one 300 bytes away is outside the window")

    def test_a_private_key_block_drops_it_even_when_erk_reports_none(self):
        data = b"-----BEGIN PRIVATE KEY-----\n" + b"A" * 300 + b"\n" + TOKEN + b"\n" + b"B" * 300 + b"\n-----END PRIVATE KEY-----\n"
        self.assertEqual(self.judge(data, [entropy(data, TOKEN)])[1], ["private_key"], "inside the block, far from its lines")
        data = b"x" * 300 + b"\n" + TOKEN + b"\n-----END RSA PRIVATE KEY-----\n"
        self.assertEqual(self.judge(data, [entropy(data, TOKEN)])[1], ["private_key"], "a key line in the context")
        data = b"-----BEGIN CERTIFICATE-----\n" + TOKEN + b"\n-----END CERTIFICATE-----\n"
        self.assertEqual(self.judge(data, [entropy(data, TOKEN)])[1], [], "a certificate is public")

    def test_a_secret_word_on_its_line_may_be_live_and_drops_its_neighbors(self):
        for line in [b"api_key: ", b"const PRIVKEY = ", b"bearer ", b"x-access-token ", b"deployKey "]:
            data = line + TOKEN + b"\nnext " + OTHER + b"\n"
            kept, drops = self.judge(data, [entropy(data, TOKEN), entropy(data, OTHER)])
            self.assertEqual((kept, drops), ([], ["may_be_live", "near_may_be_live"]), line)
        for line in [b"monkey ", b"author: ", b"tokenizer ", b"keyboard "]:
            data = line + TOKEN + b"\n"
            self.assertEqual(self.judge(data, [entropy(data, TOKEN)])[1], [], line)
        data = b"max_tokens " + TOKEN + b"\n"
        self.assertEqual(self.judge(data, [entropy(data, TOKEN)])[1], ["may_be_live"], "stricter than tot: a setting's word counts")

    def test_a_person_in_the_context_or_the_path_drops_it(self):
        people = gen.People({b"Ada Example"}, {b"ada-example"})
        for around in [b"by Ada Example", b"Example wrote", b"cc @ADA-EXAMPLE", b"mail ada@corp.dev", b"cd /home/ada/src", b"C:\\Users\\ada\\x"]:
            data = around + b" " + TOKEN + b"\n"
            self.assertEqual(self.judge(data, [entropy(data, TOKEN)], people)[1], ["person"], around)
        data = b"id " + TOKEN + b"\n"
        self.assertEqual(self.judge(data, [entropy(data, TOKEN)], people, file="people/ada-example/notes.md")[1], ["person"])

    def test_reserved_domains_and_placeholder_homes_name_no_one(self):
        for around in [b"mail ops@example.com", b"ci@build.example.invalid", b"x@localhost.test", b"/Users/user/src", b"/home/runner/work"]:
            data = around + b" " + TOKEN + b"\n"
            self.assertEqual(self.judge(data, [entropy(data, TOKEN)])[1], [], around)

    def test_a_context_that_is_not_utf8_drops_it(self):
        data = "é".encode() * 200 + b" " + TOKEN + b"\n"  # 256 bytes back from the token cut an é in two
        self.assertEqual(self.judge(data, [entropy(data, TOKEN)])[1], ["not_utf8"])
        data = "é".encode() * 200 + b"  " + TOKEN + b"\n"
        self.assertEqual(self.judge(data, [entropy(data, TOKEN)])[1], [])

    def test_people_come_from_authors_committers_and_trailers_but_not_bots(self):
        with tempfile.TemporaryDirectory(prefix="tot-test-") as tmp:
            git(tmp, "init", "-q")
            git(tmp, "commit", "-q", "--allow-empty", "-m", "one\n\nCo-authored-by: Bo Sample <bo@corp.dev>\nCo-authored-by: dependabot[bot] <x@y.dev>")
            people = gen.people_of(Path(tmp) / ".git", "HEAD")
            self.assertTrue(people.mentioned(b"thanks Bo Sample"))
            self.assertTrue(people.mentioned(b"Sample"))
            self.assertTrue(people.mentioned(b"see ada-example's fork"), "the login of a noreply address")
            self.assertFalse(people.mentioned(b"bump by dependabot[bot]"))
            self.assertFalse(people.mentioned(b"nothing here"))


class PositiveRules(unittest.TestCase):
    def setUp(self):
        self.copy = b"intro\nconst BODY: &str = \"" + TOKEN + b"\";\nrest\n"
        self.start = self.copy.index(TOKEN)
        self.end = self.start + len(TOKEN)
        self.doc = doc(self.copy, "doc", "src/lib.rs")

    def judge(self, findings, copy=None, people=NOBODY):
        copy = copy or self.copy
        return gen.judge_positive(dict(self.doc, data=copy), copy, findings, self.start, self.end, people, {(self.start, self.end)})

    def test_kept_when_only_the_entropy_detector_flags_exactly_it(self):
        self.assertIsNone(self.judge([entropy(self.copy, TOKEN)]))

    def test_dropped_when_unflagged_or_flagged_as_another_span(self):
        self.assertEqual(self.judge([]), "not_flagged")
        self.assertEqual(self.judge([{"kind": "high-entropy", "start": self.start - 1, "end": self.end}]), "span_differs")

    def test_dropped_when_another_detector_or_a_live_value_is_in_its_context(self):
        other = {"kind": "github-pat", "start": 0, "end": 5}
        self.assertEqual(self.judge([entropy(self.copy, TOKEN), other]), "other_detector")
        copy = self.copy + b"token " + OTHER + b"\n"
        self.assertEqual(self.judge([entropy(copy, TOKEN), entropy(copy, OTHER)], copy), "near_may_be_live")

    def test_dropped_near_a_private_key(self):
        copy = b"-----BEGIN EC PRIVATE KEY-----\n" + self.copy
        self.start, self.end = copy.index(TOKEN), copy.index(TOKEN) + 20
        self.assertEqual(self.judge([entropy(copy, TOKEN)], copy), "private_key")

    def test_dropped_near_a_person_or_bytes_that_are_not_utf8(self):
        copy = b"by /home/ada " + self.copy[6:]
        self.start, self.end = copy.index(TOKEN), copy.index(TOKEN) + 20
        self.assertEqual(self.judge([entropy(copy, TOKEN)], copy), "person")
        copy = b"\xff" + self.copy
        self.start, self.end = copy.index(TOKEN), copy.index(TOKEN) + 20
        self.assertEqual(self.judge([entropy(copy, TOKEN)], copy), "not_utf8")

    def test_planted_lines_follow_the_syntax_and_indent_where_they_go(self):
        data = b"commit " + b"c" * 40 + b"\n\n    msg\n\ndiff --git a/src/x.rs b/src/x.rs\n--- a/src/x.rs\n+++ b/src/x.rs\n@@ -1 +1,2 @@\n     fn a() {}\n+    let b = 1;\n"
        d = doc(data, "history", "")
        offset = data.index(b"+    let")
        self.assertEqual(gen.syntax_at(d, offset), "rust")
        line, start = gen.planted_line(d, offset, TOKEN, ("neutral_literal", "token", 'const BODY: &str = "{v}";'))
        self.assertEqual(line, b'+    const BODY: &str = "' + TOKEN + b'";\n')
        self.assertEqual(start, offset + line.index(TOKEN))
        self.assertEqual(gen.syntax_at(d, data.index(b"    msg")), "text", "a commit message is prose")

    def test_copies_keep_planted_lines_apart_and_spans_point_at_the_values(self):
        data = b"\n".join(b"line %04d" % i for i in range(600)) + b"\n"
        plans = gen.plan_positives(doc(data, "doc", "notes.md"), 12)
        for group in gen.copies(plans):
            offsets = sorted(p["offset"] for p in group)
            self.assertTrue(all(b - a >= gen.INSERT_GAP for a, b in zip(offsets, offsets[1:])))
            copy, spans = gen.build_copy(data, group)
            for plan, s, e in spans:
                self.assertEqual(copy[s:e], plan["value"])
        self.assertEqual(plans, gen.plan_positives(doc(data, "doc", "notes.md"), 12), "the stream decides, not chance")

    def test_planted_values_avoid_the_40_byte_scanner_shape(self):
        sizes = {len(gen.value_for("token", "d", i)) for i in range(300)}
        self.assertNotIn(40, sizes)
        pw = [gen.value_for("password", "d", i) for i in range(50)]
        self.assertTrue(all(12 <= len(p) <= 24 and sum(c in gen.SYMBOLS for c in p) >= 1 for p in pw))


class Build(unittest.TestCase):
    """A local repository, the stub erk, two builds: the same bytes, and nothing dropped is written."""

    def make_repo(self, root):
        src = root / "src"
        src.mkdir()
        git(src, "init", "-q")
        notes = [f"Release {i}: build {TOKEN.decode()[:-2]}{i:02d} shipped.\n" + "filler text line\n" * 30 for i in range(4)]
        (src / "NOTES.md").write_text("".join(notes))
        (src / "SAME.md").write_text("".join(notes))
        (src / "a.rs").write_text('fn a() {}\nlet password = "' + OTHER.decode() + '";\nlet id = "Zz9' + OTHER.decode()[3:] + 'Q";\n')
        git(src, "add", "-A")
        git(src, "commit", "-q", "-m", "add notes\n\nCo-authored-by: Bo Sample <bo@corp.dev>")
        (src / "b.rs").write_text("// api_key LiveLooking1234567890Xy\n" + "fn b() {}\n" * 40)
        git(src, "add", "-A")
        git(src, "commit", "-q", "-m", "b")
        (src / "c.md").write_text("Bo Sample made AbCdEfGhIjKlMnOp1234 here.\n" + "plain words\n" * 40)
        git(src, "add", "-A")
        git(src, "commit", "-q", "-m", "more")
        commit = git(src, "rev-parse", "HEAD").decode().strip()
        stub = root / "erk"
        stub.write_text(STUB)
        stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
        return src, commit, stub

    def test_two_builds_write_the_same_bytes_and_drop_what_they_must(self):
        with tempfile.TemporaryDirectory(prefix="tot-test-") as tmp:
            root = Path(tmp)
            src, commit, stub = self.make_repo(root)
            repos = [{"name": "r", "commit": commit, "runs": []}]
            outs = []
            for n in range(2):
                examples, stats = gen.build(root / f"work{n}", gen.Erk(stub, root), repos=repos, remote=str(src), jobs=2)
                outs.append(root / f"out{n}")
                dataset_id = gen.write(outs[-1], examples, repos, "stub")
            for name in ["manifest.json", "examples.jsonl"]:
                self.assertEqual((outs[0] / name).read_bytes(), (outs[1] / name).read_bytes(), name)
            manifest = json.loads((outs[0] / "manifest.json").read_text())
            self.assertEqual(manifest["examples"]["id"], dataset_id)
            self.assertFalse(manifest["provenance"]["synthetic"])
            body = (outs[0] / "examples.jsonl").read_bytes()
            rows = [json.loads(line) for line in body.splitlines()]
            self.assertEqual(manifest["examples"]["count"], len(rows))
            self.assertNotIn(OTHER, body, "a value another detector flags is never written")
            self.assertNotIn(b"LiveLooking1234567890Xy", body, "a value that may be live is never written")
            self.assertNotIn(b"Bo Sample", body)
            self.assertNotIn(b"Ada Example", body, "no author name")
            self.assertNotIn(b"ada-example", body.lower(), "no login")
            labels = {r["label"] for r in rows}
            self.assertEqual(labels, {"not_secret", "secret"})
            drops = {key[-1] for key in stats["negative_drops"]}
            self.assertTrue({"other_detector", "may_be_live", "person", "duplicate"} <= drops, drops)
            for r in rows:
                self.assertNotIn("path", r["meta"])

    def test_a_document_over_erks_limit_is_counted_not_scanned(self):
        with tempfile.TemporaryDirectory(prefix="tot-test-") as tmp:
            root = Path(tmp)
            src, commit, stub = self.make_repo(root)
            limit, gen.MAX_DOCUMENT = gen.MAX_DOCUMENT, 100
            try:
                examples, stats = gen.build(root / "work", gen.Erk(stub, root), repos=[{"name": "r", "commit": commit, "runs": []}], remote=str(src))
            finally:
                gen.MAX_DOCUMENT = limit
            self.assertEqual(examples, [])
            self.assertEqual({key[-1] for key in stats["negative_drops"]}, {"too_large"})

    def test_output_or_work_inside_the_repository_is_refused(self):
        inside = str(Path(path).resolve().parents[2] / "datasets" / "x")
        for work, out, name in [("/nonexistent/w", inside, "OUT"), (inside, "/nonexistent/o", "--work")]:
            # `false` as erk and an empty PATH: if the check is missing, nothing is fetched.
            run = subprocess.run(
                [sys.executable, "-I", path, "--erk", "/usr/bin/false", "--work", work, out], capture_output=True, text=True, env={"PATH": "/nonexistent"}
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(f"{name} is inside the repository", run.stderr)
            self.assertFalse(Path(inside).exists())


result = unittest.main(argv=["secret-real-text"], exit=False, verbosity=0).result
sys.exit(0 if result.wasSuccessful() else 1)
E
echo "gen_secret_real_text.py: ok"
