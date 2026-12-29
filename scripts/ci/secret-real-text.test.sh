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
    return {"id": f"r:{kind}:{file}", "repo": "o/r", "kind": kind, "commit": "c" * 40, "file": file, "license": "MIT", "data": data}


def public(license="MIT", **over):
    """GitHub's answer for a public repository that is not a fork."""
    return dict({"private": False, "visibility": "public", "fork": False, "size": 10, "license": license and {"spdx_id": license}}, **over)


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
            data = line + TOKEN + b"\none\ntwo\nnext " + OTHER + b"\n"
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
            sources = [{"repository": "o/r", "commit": commit, "license": "MIT", "use": "read", "why": ""}]
            outs = []
            for n in range(2):
                examples, stats = gen.build(root / f"work{n}", gen.Erk(stub, root), sources, lambda r: public(), remote=str(src), jobs=2)
                outs.append(root / f"out{n}")
                dataset_id = gen.write(outs[-1], examples, sources, "stub")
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
                self.assertEqual((r["meta"]["repo"], r["meta"]["license"]), ("o/r", "MIT"))
            self.assertEqual([r["id"] for r in rows if r["label"] == "not_secret"][:2], ["n-000001", "n-000002"])

    def test_a_document_over_erks_limit_is_counted_not_scanned(self):
        with tempfile.TemporaryDirectory(prefix="tot-test-") as tmp:
            root = Path(tmp)
            src, commit, stub = self.make_repo(root)
            limit, gen.MAX_DOCUMENT = gen.MAX_DOCUMENT, 100
            try:
                sources = [{"repository": "o/r", "commit": commit, "license": "MIT", "use": "read", "why": ""}]
                examples, stats = gen.build(root / "work", gen.Erk(stub, root), sources, lambda r: public(), remote=str(src))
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


class NamedOnTheLineBefore(unittest.TestCase):
    """#169: a secret named on a line before its value (`"--token",` then the value) may be live."""

    def judge(self, data):
        return gen.judge_negatives(doc(data), [entropy(data, TOKEN)], NOBODY)[1]

    def test_a_name_one_or_two_lines_before_drops_it(self):
        for data in [
            b'args = [\n    "--token",\n    "' + TOKEN + b'",\n]\n',
            b"--api-key \\\n  " + TOKEN + b"\n",
            b"password:\n\n  " + TOKEN + b"\n",
            b"Authorization\r\n" + TOKEN + b"\r\n",
            b'+    "--token",\n+    "' + TOKEN + b'",\n',
        ]:
            self.assertEqual(self.judge(data), ["may_be_live"], data)

    def test_three_lines_before_or_none_at_all_keeps_it(self):
        for data in [b"token:\none\ntwo\n" + TOKEN + b"\n", b"build id\n" + TOKEN + b"\n", TOKEN + b"\n"]:
            self.assertEqual(self.judge(data), [], data)

    def test_lines_before_are_whole_lines_nearest_last(self):
        data = b"a\nbb\r\nccc\nvalue X"
        self.assertEqual(gen.lines_before(data, data.index(b"X")), [b"bb", b"ccc"])
        self.assertEqual(gen.lines_before(data, 1), [])
        self.assertEqual(gen.lines_before(b"\nX", 1), [b""])

    def test_a_planted_secret_near_a_value_named_the_line_before_is_dropped(self):
        copy = b'const BODY: &str = "' + TOKEN + b'";\n"--token",\n"' + OTHER + b'",\n'
        start = copy.index(TOKEN)
        findings = [entropy(copy, TOKEN), entropy(copy, OTHER)]
        reason = gen.judge_positive(doc(copy), copy, findings, start, start + 20, NOBODY, {(start, start + 20)})
        self.assertEqual(reason, "near_may_be_live")


class IndexedLines(unittest.TestCase):
    """`may_be_live` reads a line's words once; it must answer as the plain definition does."""

    def test_the_index_agrees_with_reading_the_lines(self):
        import random

        parts = [b"token", b"Key", b"api", b"_", b"-", b" ", b"\n", b"\r\n", b"\r", b"x", b"AbC9", b"pass", b"word", b"session", b"12", b"=", b"monkey", b"PRIVKEY", TOKEN]
        rnd = random.Random(169)
        for _ in range(3000):
            data = b"".join(rnd.choice(parts) for _ in range(rnd.randint(1, 25)))
            start = rnd.randint(0, len(data))
            end = rnd.randint(start, len(data))
            if b"\n" in data[start:end] or b"\r" in data[start:end]:
                continue
            plain = gen.calls_it_secret(gen.line_of(data, start, end)) or any(map(gen.calls_it_secret, gen.lines_before(data, start)))
            self.assertEqual(gen.may_be_live(data, start, end), plain, (data, start, end))


class Sources(unittest.TestCase):
    ROW = "kaeawc/x\t" + "a" * 40 + "\tnone (owner's own)\tread"

    def load(self, *rows):
        with tempfile.TemporaryDirectory(prefix="tot-test-") as tmp:
            p = Path(tmp) / "sources.tsv"
            p.write_text("# repository\tcommit\tlicense\tuse\n" + "".join(r + "\n" for r in rows))
            return gen.load_sources(p)

    def test_the_committed_list_loads_and_names_the_owners_repositories(self):
        rows = gen.load_sources()
        read = {r["repository"]: r for r in rows if r["use"] == "read"}
        self.assertEqual(read["tinkworks/spectra"]["license"], "FSL-1.1-ALv2")
        self.assertEqual(read["auto-mobile-oss/simee"]["license"], "Apache-2.0")
        self.assertLessEqual(gen.OWNERS_ACCOUNTS, {r.split("/")[0] for r in read})
        others = [r["license"] for name, r in read.items() if name.split("/")[0] not in gen.OWNERS_ACCOUNTS]
        self.assertEqual(set(others), {"Apache-2.0", "MIT"})
        self.assertEqual({r["repository"].split("/")[0] for r in rows if r["use"] == "erk"}, {"tinkworks"})
        self.assertTrue(all(r["why"] for r in rows if r["use"] == "left out"))
        never = {"tinkworks/tot", "tinkworks/erk", "tinkworks/pgmem", "tinkworks/pgmig"}
        self.assertFalse(never & {r["repository"] for r in rows}, "neither side reads these")

    def test_a_row_is_parsed_with_its_use(self):
        rows = self.load("a/b\t" + "b" * 40 + "\tMIT\tleft out: copied", "c/d\t" + "c" * 40 + "\t-\terk", self.ROW)
        self.assertEqual([(r["use"], r["why"]) for r in rows], [("left out", "copied"), ("erk", ""), ("read", "")])

    def test_owners_own_is_only_for_the_owners_account(self):
        with self.assertRaisesRegex(SystemExit, "only for kaeawc"):
            self.load("someone/x\t" + "a" * 40 + "\tnone (owner's own)\tread")

    def test_someone_elses_repository_is_read_only_under_mit_or_apache(self):
        row = "someone/x\t" + "a" * 40 + "\t"
        self.assertEqual([self.load(row + l + "\tread")[0]["license"] for l in ("MIT", "Apache-2.0")], ["MIT", "Apache-2.0"])
        for license in ("GPL-3.0", "BSD-3-Clause", "FSL-1.1-ALv2"):
            with self.assertRaisesRegex(SystemExit, "only under Apache-2.0 or MIT"):
                self.load(row + license + "\tread")
        self.assertEqual(self.load(row + "GPL-3.0\tleft out: its license")[0]["use"], "left out")

    def test_the_lists_to_test_on_share_no_repository_with_the_set_or_each_other(self):
        side = lambda rows, use: {r["repository"].lower() for r in rows if r["use"] == use}
        listed = gen.load_sources()
        others = {r["repository"].lower() for r in listed}
        for name, count in (("unseen.tsv", 52), ("fresh.tsv", 104)):
            rows = gen.load_sources(gen.SOURCES.with_name(name))
            self.assertEqual(len(side(rows, "read")), count, name)
            self.assertFalse(side(rows, "read") & others, name)
            self.assertEqual(side(rows, "erk"), side(listed, "erk"), "erk's held-out set stays apart from all")
            others |= side(rows, "read")

    def test_the_manifest_names_the_list_and_only_the_runs_that_were_read(self):
        for name, runs in (("sources.tsv", True), ("unseen.tsv", False), ("fresh.tsv", False)):
            path = gen.SOURCES.with_name(name)
            source = gen.provenance(gen.load_sources(path), "stub", path)["source"]
            self.assertIn(f" of datasets/secret-real-text/{name} (rows ", source)
            self.assertEqual(" run " in source, runs, name)

    def test_a_bad_row_is_refused(self):
        for rows in [
            ["kaeawc/x\tabc\tMIT\tread"],
            ["kaeawc/x\t" + "a" * 40 + "\tMIT"],
            ["kaeawc/x\t" + "a" * 40 + "\tMIT\tmaybe"],
            ["kaeawc/x\t" + "a" * 40 + "\t-\tread"],
            ["kaeawc/y\t" + "a" * 40 + "\tMIT\tread", self.ROW],
            [self.ROW, self.ROW],
        ]:
            with self.assertRaises(SystemExit, msg=rows):
                self.load(*rows)


class GitHubCheck(unittest.TestCase):
    def check(self, license, answer):
        gen.check_github({"repository": "kaeawc/x", "commit": "a" * 40, "license": license, "use": "read"}, answer)

    def test_public_not_a_fork_and_the_listed_license_passes(self):
        self.check("MIT", public("MIT"))
        self.check("none (owner's own)", public(None))
        self.check("FSL-1.1-ALv2", public("NOASSERTION"))

    def test_anything_else_is_refused(self):
        for license, answer, why in [
            ("MIT", public("MIT", private=True), "public"),
            ("MIT", public("MIT", visibility="internal"), "public"),
            ("MIT", {"fork": False, "license": {"spdx_id": "MIT"}, "size": 1}, "public"),
            ("MIT", public("MIT", fork=True), "fork"),
            ("MIT", public("MIT", fork=None), "fork"),
            ("MIT", public("Apache-2.0"), "license is Apache-2.0"),
            ("MIT", public(None), "license is None"),
            ("none (owner's own)", public("MIT"), "license is MIT"),
            ("FSL-1.1-ALv2", public(None), "license is None"),
            ("MIT", public("MIT", size=gen.MAX_REPORTED_KIB + 1), "KiB bound"),
        ]:
            with self.assertRaisesRegex(SystemExit, why, msg=(license, answer)):
                self.check(license, answer)

    def test_erk_side_is_checked_public_and_bounded_only(self):
        side = {"repository": "tinkworks/x", "commit": "a" * 40, "license": "-", "use": "erk"}
        gen.check_github(side, public(None, fork=True))
        with self.assertRaisesRegex(SystemExit, "public"):
            gen.check_github(side, public(None, private=True))
        with self.assertRaisesRegex(SystemExit, "KiB bound"):
            gen.check_github(side, public(None, size=gen.MAX_REPORTED_KIB + 1))

    def test_build_asks_github_before_it_fetches_anything(self):
        with tempfile.TemporaryDirectory(prefix="tot-test-") as tmp:
            work = Path(tmp) / "work"
            sources = [
                {"repository": "o/ok", "commit": "a" * 40, "license": "MIT", "use": "read", "why": ""},
                {"repository": "o/fork", "commit": "b" * 40, "license": "MIT", "use": "read", "why": ""},
            ]
            answers = {"o/ok": public("MIT"), "o/fork": public("MIT", fork=True)}
            with self.assertRaisesRegex(SystemExit, "o/fork: GitHub says it is a fork"):
                gen.build(work, None, sources, answers.__getitem__, remote="/nonexistent/{repository}")
            self.assertFalse(work.exists(), "nothing was fetched")
            sources[1]["use"] = "erk"
            answers["o/fork"] = public("MIT", private=True)
            with self.assertRaisesRegex(SystemExit, "o/fork: GitHub does not say it is public"):
                gen.build(work, None, sources, answers.__getitem__, remote="/nonexistent/{repository}")
            self.assertFalse(work.exists(), "nothing was fetched for erk's side either")

    def test_an_unrecognized_license_must_be_named_by_its_file(self):
        with tempfile.TemporaryDirectory(prefix="tot-test-") as tmp:
            src = Path(tmp)
            git(src, "init", "-q")
            (src / "LICENSE-FSL.md").write_text("# Functional Source License\n\nFSL-1.1-ALv2\n")
            git(src, "add", "-A")
            git(src, "commit", "-q", "-m", "license")
            commit = git(src, "rev-parse", "HEAD").decode().strip()
            source = {"repository": "o/r", "commit": commit, "license": "FSL-1.1-ALv2", "use": "read"}
            gen.check_license_file(source, src / ".git")
            (src / "LICENSE-FSL.md").write_text("MIT License\n")
            git(src, "commit", "-q", "-am", "other")
            source["commit"] = git(src, "rev-parse", "HEAD").decode().strip()
            with self.assertRaisesRegex(SystemExit, "does not name FSL-1.1-ALv2"):
                gen.check_license_file(source, src / ".git")


class ErkSideAndCopies(unittest.TestCase):
    def test_a_file_erk_side_also_has_is_left_to_it(self):
        data = b"see " + TOKEN + b"\n"
        side = gen.ErkSide(blobs={"f" * 40})
        d = dict(doc(data), blob="f" * 40)
        self.assertEqual(gen.judge_negatives(d, [entropy(data, TOKEN)], NOBODY, side)[1], ["shared_with_erk"])
        d = dict(doc(data), blob="e" * 40)
        self.assertEqual(gen.judge_negatives(d, [entropy(data, TOKEN)], NOBODY, side)[1], [])

    def test_a_diff_of_a_shared_file_and_a_window_reaching_into_one_are_left_out(self):
        own = b"diff --git a/own.md b/own.md\n--- a/own.md\n+++ b/own.md\n@@ -0,0 +1 @@\n+id " + TOKEN + b"\n"
        shared = b"diff --git a/ci.yml b/ci.yml\n--- a/ci.yml\n+++ b/ci.yml\n@@ -0,0 +1 @@\n+x: 1\n"
        data = b"commit " + b"c" * 40 + b"\n\n    msg\n\n" + own + shared
        d = dict(doc(data, "history", ""), blobs={"own.md": {"1" * 40}, "ci.yml": {"2" * 40}})
        f = [entropy(data, TOKEN)]
        self.assertEqual(gen.judge_negatives(d, f, NOBODY, gen.ErkSide(blobs={"2" * 40}))[1], ["shared_with_erk"])
        far = data.replace(b"+id " + TOKEN, b"+id " + TOKEN + b"\n+" + b"z" * 300)
        d = dict(d, data=far)
        self.assertEqual(gen.judge_negatives(d, [entropy(far, TOKEN)], NOBODY, gen.ErkSide(blobs={"2" * 40}))[1], [], "out of reach")
        self.assertEqual(gen.judge_negatives(d, [entropy(far, TOKEN)], NOBODY, gen.ErkSide(blobs={"1" * 40}))[1], ["shared_with_erk"])

    def test_a_window_starting_inside_a_diff_header_still_sees_that_file(self):
        for pad in range(150, 260):
            head = b"commit " + b"c" * 40 + b"\n\n    msg\n\ndiff --git a/own.md b/own.md\n@@ -0,0 +1 @@\n+x\n"
            shared = b"diff --git a/ci.yml b/ci.yml\n--- a/ci.yml\n+++ b/ci.yml\n@@ -0,0 +1 @@\n+" + b"." * pad + b" " + TOKEN + b"\n"
            data = head + shared
            d = dict(doc(data, "history", ""), blobs={"ci.yml": {"2" * 40}})
            self.assertEqual(gen.judge_negatives(d, [entropy(data, TOKEN)], NOBODY, gen.ErkSide(blobs={"2" * 40}))[1], ["shared_with_erk"], pad)

    def test_a_file_name_git_quotes_or_that_holds_a_space_b_is_read_whole(self):
        with tempfile.TemporaryDirectory(prefix="tot-test-") as tmp:
            src = Path(tmp)
            git(src, "init", "-q")
            names = ["vendor/caf\u00e9.js", "vendor/a b/c.js", 'vendor/q"x.js', "vendor/tab\tx.js", "vendor/back\\101.js"]
            for name in names:
                (src / name).parent.mkdir(parents=True, exist_ok=True)
                (src / name).write_bytes(b"id " + TOKEN + b"\n" + b"filler\n" * 60)
                git(src, "add", "-A")
                git(src, "commit", "-q", "-m", "one")
            commit = git(src, "rev-parse", "HEAD").decode().strip()
            docs = list(gen.history_documents("o/r", src / ".git", commit))
            self.assertEqual(sorted(gen.where(d, d["data"].index(TOKEN)) for d in docs), sorted(names))
            for d in docs:
                f = [entropy(d["data"], TOKEN)]
                side = gen.ErkSide(blobs={b for ids in d["blobs"].values() for b in ids})
                self.assertEqual(gen.judge_negatives(d, f, NOBODY)[1], ["vendored"], list(d["blobs"]))
                self.assertEqual(gen.judge_negatives(d, f, NOBODY, side)[1], ["shared_with_erk"], list(d["blobs"]))

    def test_a_value_erk_side_also_holds_is_left_to_it(self):
        data = b"id -" + TOKEN + b"\n"
        f = [{"kind": "high-entropy", "start": 3, "end": 4 + len(TOKEN)}]
        side = gen.ErkSide(runs={TOKEN})
        self.assertEqual(gen.judge_negatives(doc(data), f, NOBODY, side)[1], ["shared_with_erk"], "the diff marker aside")

    def test_a_value_that_is_a_piece_of_a_longer_run_on_erk_side_is_left_to_it(self):
        def drops(value, *runs):
            data = b"id " + value + b"\n"
            return gen.judge_negatives(doc(data), [entropy(data, value)], NOBODY, gen.ErkSide(runs=runs))[1]

        long, least = TOKEN + OTHER, gen.SHARED_RUN
        for value, why in [
            (long[3:-3], "the middle"),
            (long[:-1], "the start"),
            (long[1:], "the end"),
            (b"-" + long[5:25], "the diff marker aside"),
            (b"Zz9/" + long[5:25] + b"+y", "one run of a value with signs"),
            (b"Zz9/" + long[2 : 2 + least] + b"+y", "the shortest run"),
        ]:
            self.assertEqual(drops(value, long), ["shared_with_erk"], why)
        self.assertEqual(drops(b"Zz9/" + long[2 : 1 + least] + b"+y", long), [], "a run one short of the shortest")
        self.assertEqual(drops(OTHER, TOKEN), [], "another value")
        self.assertEqual(drops(TOKEN[:18] + OTHER[::-1], TOKEN), [], "only the same start")
        # OTHER sorts first, so its end and TOKEN's start would meet if the runs were joined bare.
        self.assertEqual(drops(OTHER[10:] + TOKEN[:10], OTHER, TOKEN), [], "pieces of two runs")

    def test_a_secret_planted_in_a_shared_or_vendored_file_is_left_out(self):
        copy = b'const BODY: &str = "' + TOKEN + b'";\n'
        start = copy.index(TOKEN)
        span = (start, start + len(TOKEN))

        def reason(d, side=gen.NO_ERK_SIDE):
            return gen.judge_positive(d, copy, [entropy(copy, TOKEN)], *span, NOBODY, {span}, side)

        self.assertIsNone(reason(doc(copy)))
        self.assertEqual(reason(dict(doc(copy), blob="f" * 40), gen.ErkSide(blobs={"f" * 40})), "shared_with_erk")
        self.assertEqual(reason(doc(copy, file="vendor/x.md")), "vendored")

    def test_vendored_and_minified_files_are_someone_elses(self):
        for path in ["vendor/x/a.go", "web/node_modules/p/i.js", "static/jquery.min.js", "app.js.map", "third_party/z.c"]:
            data = b"id " + TOKEN + b"\n"
            self.assertEqual(gen.judge_negatives(doc(data, file=path), [entropy(data, TOKEN)], NOBODY)[1], ["vendored"], path)
        for path in ["src/vendors.rs", "docs/map.md", "minify.js"]:
            data = b"id " + TOKEN + b"\n"
            self.assertEqual(gen.judge_negatives(doc(data, file=path), [entropy(data, TOKEN)], NOBODY)[1], [], path)

    def test_build_reads_erk_side_and_leaves_its_files_and_values_out(self):
        with tempfile.TemporaryDirectory(prefix="tot-test-") as tmp:
            root = Path(tmp)
            ours, theirs = root / "o" / "ours", root / "o" / "theirs"
            for repo in (ours, theirs):
                repo.mkdir(parents=True)
                git(repo, "init", "-q")
            value = TOKEN.decode()[::-1]
            shared = "Shared build " + OTHER.decode() + " here.\n" + "filler line\n" * 30
            (ours / "SHARED.md").write_text(shared)
            (theirs / "COPY.md").write_text(shared)
            (ours / "OWN.md").write_text("Own build " + TOKEN.decode() + " here.\n" + "filler line\n" * 30)
            (ours / "VALUE.md").write_text("Another " + value + "\n")
            (theirs / "notes.txt").write_text("mentions " + value + "9f3c too\n")
            for repo in (ours, theirs):
                git(repo, "add", "-A")
                git(repo, "commit", "-q", "-m", "files")
            stub = root / "erk"
            stub.write_text(STUB)
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
            head = {r: git(root / r, "rev-parse", "HEAD").decode().strip() for r in ("o/ours", "o/theirs")}
            sources = [
                {"repository": "o/ours", "commit": head["o/ours"], "license": "MIT", "use": "read", "why": ""},
                {"repository": "o/theirs", "commit": head["o/theirs"], "license": "-", "use": "erk", "why": ""},
            ]
            examples, stats = gen.build(root / "work", gen.Erk(stub, root), sources, lambda r: public(), remote=str(root) + "/{repository}")
            values = {ex["input"].lstrip("+") for ex in examples if ex["label"] == "not_secret"}
            self.assertIn(TOKEN.decode(), values)
            self.assertNotIn(OTHER.decode(), values, "a file erk's side has")
            self.assertNotIn(value, values, "a value erk's side holds in a longer run")
            self.assertIn(("o/ours", "doc", "shared_with_erk"), stats["negative_drops"])
            self.assertFalse(any(ex["meta"]["repo"] == "o/theirs" for ex in examples), "erk's side is compared, never read")


class Caps(unittest.TestCase):
    def rows(self, n):
        return [{"input": f"v{i}", "meta": {"surrounding": f"s{i}"}} for i in range(n)]

    def test_a_repository_gives_at_most_the_cap_the_same_ones_each_time_in_order(self):
        rows = self.rows(50)
        kept = gen.capped(rows, 10)
        self.assertEqual(len(kept), 10)
        self.assertEqual(kept, gen.capped(list(rows), 10))
        self.assertEqual(kept, [r for r in rows if r in kept], "order kept")
        self.assertEqual(gen.capped(rows[:5], 10), rows[:5])
        self.assertEqual(gen.capped(list(reversed(rows)), 10), list(reversed(kept)), "chosen by content, not position")

    def test_a_file_or_a_value_gives_at_most_its_cap_and_the_order_stays(self):
        rows = [dict(r, meta=dict(r["meta"], file=("a", "b", "")[i % 3])) for i, r in enumerate(self.rows(30))]
        rows += [{"input": "only", "meta": {"surrounding": "", "file": "c"}}, {"input": "message", "meta": {"surrounding": ""}}]
        kept = gen.capped_by(gen.file_of, rows, 4)
        self.assertEqual([sum(r["meta"].get("file", "") == f for r in kept) for f in ("a", "b", "", "c")], [4, 4, 4, 1])
        self.assertEqual(kept, [r for r in rows if r in kept], "order kept")
        same = [{"input": mark + "v", "meta": {"surrounding": f"{mark}{i}"}} for i in range(3) for mark in ("+", "-", "")]
        self.assertEqual(len(gen.capped_by(gen.value_of, [*same, *self.rows(2)], 4)), 6, "a diff's marker is not part of the value")

    def test_fetch_stops_over_the_size_bound(self):
        with tempfile.TemporaryDirectory(prefix="tot-test-") as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            git(src, "init", "-q")
            (src / "big.bin").write_bytes(os.urandom(64 << 10))
            git(src, "add", "-A")
            git(src, "commit", "-q", "-m", "big")
            commit = git(src, "rev-parse", "HEAD").decode().strip()
            bound, gen.MAX_REPO_KIB = gen.MAX_REPO_KIB, 16
            try:
                with self.assertRaisesRegex(SystemExit, "over the 16 KiB bound"):
                    gen.fetch_repo(Path(tmp), "o/big", commit, str(src))
            finally:
                gen.MAX_REPO_KIB = bound

    def test_distinct_values_are_counted_without_the_diff_marker(self):
        self.assertEqual({gen.unmarked(v) for v in ["+abc", "-abc", "abc", " abc", "a-bc"]}, {"abc", "a-bc"})


result = unittest.main(argv=["secret-real-text"], exit=False, verbosity=0).result
sys.exit(0 if result.wasSuccessful() else 1)
E
echo "gen_secret_real_text.py: ok"
