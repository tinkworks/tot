#!/usr/bin/env python3
"""Builds the examples `models/secret.json` is trained on (docs/recipes/secret.md, "Reproduce it").

    python3 -I tools/datasets/gen_secret_train.py SET OUT

SET is `secret-real-text`, built by gen_secret_real_text.py. OUT is a folder outside every repository:
it will hold real text. In this order: every example of SET; every example of `secret-vs-not` as erk
would show it (with no name and no path) and the made-up families below, for lines where the real
examples alone teach the wrong thing; and the examples of `secret-vs-not` that have a name or a path,
with them, or the model would never read one. The same bytes every time.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC = ROOT / "datasets/secret-vs-not"
REAL_ID = "sha256:8509cf8fa86a7de2f5ad982c4b30640e541e65e30c8d9f68aee9f129aae5edcf"
VERSION = "1.0.0"
CREATED = "2026-12-25"
SEED = "tot-secret-train-v1"

ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
HEX = "0123456789abcdef"
# erk reads `-p<password>` as one word.
COMMANDS = [
    ("mysqldump -h db.example.invalid -u backup ", " orders > orders.sql"),
    ("mariadb -u app ", ""),
    ("  mysqladmin -u root ", " status"),
    ("$ mysql -h 127.0.0.1 -u ci ", " < schema.sql"),
]
LITERALS = [
    ('    static KEY: &str = "', '";'),
    ('const seed = "', '";'),
    ('  "data": "', '",'),
    ('text = "', '"'),
    ("  id: ", ""),
    ("SALT=", ""),
    ("  verify('", "')"),
    ('    return "', '"'),
]
DIGESTS = [32, 40, 64]
BASE64 = ALNUM + "+/"
SYMBOLS = ALNUM + "!#$%&*?@^~"


class Stream:
    """Pseudo-random bytes from SHA-512 of the seed and a counter."""

    def __init__(self, seed):
        self.seed, self.count, self.bytes = seed.encode(), 0, b""

    def byte(self):
        if not self.bytes:
            self.bytes = hashlib.sha512(self.seed + self.count.to_bytes(8, "big")).digest()
            self.count += 1
        first, self.bytes = self.bytes[0], self.bytes[1:]
        return first

    def below(self, n):
        while True:
            value = self.byte() << 8 | self.byte()
            if value < 65536 // n * n:
                return value % n

    def text(self, alphabet, length):
        return "".join(alphabet[self.below(len(alphabet))] for _ in range(length))


def made_up():
    stream = Stream(SEED)
    out = []

    def add(family, label, count, lines, value):
        for i in range(count):
            before, after = lines[i % len(lines)]
            around = before + ("\n" if before and after else "") + after
            meta = {"prefix": before, "source": family, "surrounding": around}
            out.append({"id": f"{family}-{i}", "input": value(), "label": label, "meta": meta})

    odd = [n for n in range(32, 65) if n not in DIGESTS]
    # Long passwords after `-p`. Those of 63 bytes are as long as a line of a certificate that a diff
    # removed (`-MII…`, 65 bytes), which is most of what the real examples have at that length.
    add("command_line_long", "secret", 40, COMMANDS, lambda: "-p" + stream.text(ALNUM, 20 + stream.below(45)))
    add("command_line_long_65", "secret", 16, COMMANDS, lambda: "-p" + stream.text(ALNUM, 63))
    # Hex in a literal with no secret word: a digest at a digest's length, else it may be a key.
    add("hex_token", "secret", 10, LITERALS, lambda: stream.text(HEX, odd[stream.below(len(odd))]))
    add("hex_digest", "not_secret", 10, LITERALS, lambda: stream.text(HEX, DIGESTS[stream.below(len(DIGESTS))]))
    # A password with symbols in a literal with no secret word.
    add("password_literal", "secret", 160, LITERALS, lambda: stream.text(SYMBOLS, 14 + stream.below(11)))
    # Secrets alone on a line, as they are and after a diff's `+` or `-`. A line of a private key looks like
    # a line of a certificate, which the real examples call harmless: both must be kept.
    for family, count, value in (
        ("alone_key_line", 150, lambda: stream.text(BASE64, 64)),
        ("alone_key", 30, lambda: stream.text(BASE64, 43) + "="),
        ("alone_token", 30, lambda: stream.text(ALNUM, 20 + stream.below(45))),
        ("alone_token_url", 30, lambda: stream.text(ALNUM + "-_", 20 + stream.below(45))),
        ("alone_password", 30, lambda: stream.text(SYMBOLS, 14 + stream.below(11))),
    ):
        for i in range(count):
            for mark in ("", "+", "-"):
                before = after = ""
                if i % 2 and family == "alone_key_line":
                    before, after = f"{mark}{value()}\n{mark}{value()}\n", f"\n{mark}{value()}"
                elif i % 2:
                    before, after = "--- a/config/value\n+++ b/config/value\n@@ -1 +1 @@\n", "\n"
                around = before + ("\n" if before and after else "") + after
                meta = {"prefix": "", "source": family, "surrounding": around}
                name = {"": "bare", "+": "added", "-": "removed"}[mark]
                out.append({"id": f"{family}-{name}-{i}", "input": mark + value(), "label": "secret", "meta": meta})
    return out


def rows(dataset):
    # Not `splitlines`: a value may hold a character that it splits at and JSON lines do not.
    return [json.loads(line) for line in (dataset / "examples.jsonl").read_text("utf-8").split("\n") if line]


def synthetic(without=()):
    """The synthetic examples, but for the families `without`: as erk would show them, then as they are."""
    out = []
    committed = [r for r in rows(SYNTHETIC) if r["meta"]["source"] not in without]
    ours = [r for r in made_up() if r["meta"]["source"] not in without]
    named = [r for r in committed if "name" in r["meta"] or "path" in r["meta"]]
    for prefix, keys, examples in (
        ("synthetic", ("prefix", "surrounding"), committed + ours),
        ("named", ("name", "path", "prefix", "surrounding"), named),
    ):
        for r in examples:
            meta = {k: r["meta"][k] for k in keys if k in r["meta"]}
            out.append({"id": f"{prefix}-{r['id']}", "input": r["input"], "label": r["label"], **({"meta": meta} if meta else {})})
    return out


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def write(manifest, out, examples):
    header = {k: v for k, v in manifest.items() if k != "examples"}
    body = "".join(map(compact, examples)).encode()
    ident = "sha256:" + hashlib.sha256(("tot-dataset-v1\n" + compact(header)).encode() + body).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    (out / "examples.jsonl").write_bytes(body)
    header["examples"] = {"file": "examples.jsonl", "count": len(examples), "id": ident}
    (out / "manifest.json").write_text(json.dumps(header, indent=2, ensure_ascii=False) + "\n", "utf-8")
    return out


def outside_repositories(out):
    if any((p / entry).exists() for p in (out, *out.parents) for entry in (".git", ".jj")):
        sys.exit(f"{out} is inside a repository, and it will hold real text")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    real, out = (Path(a).resolve() for a in sys.argv[1:])
    outside_repositories(out)
    source = json.loads((real / "manifest.json").read_text("utf-8"))
    if source["examples"]["id"] != REAL_ID:
        sys.exit(f"SET is {source['examples']['id']}, not {REAL_ID}")
    committed = json.loads((SYNTHETIC / "manifest.json").read_text("utf-8"))["examples"]["id"]
    manifest = {
        "format": 1,
        "name": "secret-train",
        "version": VERSION,
        "description": "What tot's secret classifier is trained on: secret-real-text, secret-vs-not with and without names and paths, and made-up lines of the kinds it must keep.",
        "labels": ["not_secret", "secret"],
        "provenance": {
            "source": f"tot tools/datasets/gen_secret_train.py (seed {SEED}) from secret-real-text {REAL_ID} and secret-vs-not {committed}",
            "synthetic": False,
            "license": source["provenance"]["license"] + "; CC0-1.0 for the synthetic ones",
            "labeled_by": "as in the two sets; by family for the made-up ones",
            "created": CREATED,
        },
    }
    write(manifest, out, rows(real) + synthetic())
    built = json.loads((out / "manifest.json").read_text("utf-8"))["examples"]
    print(f"{built['count']} examples, {built['id']}")


if __name__ == "__main__":
    main()
