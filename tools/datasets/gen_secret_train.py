#!/usr/bin/env python3
"""Builds the examples `models/secret.json` is trained on (docs/recipes/secret.md, "Reproduce it").

    python3 -I tools/datasets/gen_secret_train.py SET OUT

SET is `secret-real-text`, built by gen_secret_real_text.py. OUT is a folder outside every repository:
it will hold real text. In this order: every example of SET; every example of `secret-vs-not` as erk
would show it (with no name and no path) and the made-up families below, for lines where the real
examples alone teach the wrong thing; and the examples of `secret-vs-not` that have a name or a path,
with them, or the model would never read one. The same bytes every time.
"""

import base64
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC = ROOT / "datasets/secret-vs-not"
REAL_ID = "sha256:8509cf8fa86a7de2f5ad982c4b30640e541e65e30c8d9f68aee9f129aae5edcf"
VERSION = "1.2.0"
CREATED = "2026-12-26"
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
PLAIN = [
    ("key ", ""),
    ("  - ", ""),
    ("use ", " for now"),
    ("X=", ""),
    ('curl -H "X-Id: ', '"'),
    ("see `", "` above"),
    ("deploy --id ", " --wait"),
    ("POST /hook/", " HTTP/1.1"),
]
# Text that says a digest or a version comes next.
DIGEST_WORDS = [
    ('  revision = "', '"'),
    ("checksums: ", ""),
    ("sha512 = ", ""),
    ('"etag": "', '"'),
    ('integrity="', '"'),
    ("  hash('", "')"),
    ("--version ", " --yes"),
    ("branch: ", ""),
    ("sha256:", ""),
    ('tag="', '"'),
    ('  "digest": "', '",'),
    ('md5: "', '"'),
]
DIGESTS = [32, 40, 64]
# The characters of a digest of 16, 20, 28, 32, 48 or 64 bytes in base64, with its padding or without.
BASE64_DIGESTS = [22, 24, 27, 28, 38, 40, 43, 44, 64, 86, 88]
BASE64 = ALNUM + "+/"
SYMBOLS = ALNUM + "!#$%&*?@^~"
# As password managers write them: `-`, `_` and `.` also join the words of names and paths.
JOINED = SYMBOLS + "-_.-_.:+="

# The words of made-up passwords and tokens.
WORDS = """
    anchor autumn badge basket beacon blanket border bottle branch breeze bridge bronze button candle
    canyon carbon castle cattle cedar cellar cherry circle clover coffee copper corner cotton cradle
    crayon cricket crystal dancer desert dinner dolphin dragon drawer eagle engine falcon farmer feather
    fiddle finger forest garden garlic ginger glacier guitar hammer harbor helmet honey hunter island
    jacket jungle kettle kitten ladder lantern lemon lizard magnet maple marble meadow mirror monkey
    mountain needle nickel ocean orange orchard oyster paddle panther pepper pillow pirate planet pocket
    potato puzzle rabbit raven ribbon river rocket saddle salmon shadow silver spider spring summer
    sunset temple thunder tiger timber tomato tunnel turtle valley velvet violin walnut whisper willow
    window winter wizard yellow zebra
""".split()
# Letters that people write as digits in a password.
DIGIT_LETTERS = str.maketrans("aeio", "4310")
# What a token's prefix says it is.
TOKEN_KINDS = ["api", "eu", "key", "live", "pat", "prod", "sk", "svc", "test", "v2"]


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


def padded(text):
    """Base64 `text` cut and padded as an encoder ends it: some of it needs no padding, some one or two `=`."""
    whole = len(text) // 4 * 4
    return text[: whole - len(text) % 3] + "=" * (len(text) % 3)


def field(value):
    """A length and the bytes, as SSH writes them."""
    return len(value).to_bytes(4, "big") + value


def key_files(stream):
    """Files laid out as a private key's, of random bytes: (layout, line length, bytes, the private part).

    The first four are what `ssh-keygen` writes, the others `openssl genpkey` and `openssl ecparam -genkey`.
    """
    draw = lambda n: bytes(stream.byte() for _ in range(n))
    ssh_name = lambda: "".join([stream.text(ALNUM[26:52], 1 + stream.below(12)), "@", stream.text(ALNUM[26:52], 1 + stream.below(12))])

    def openssh(kind, public, private, hidden):
        secret = draw(4) * 2 + field(kind) + private + field(ssh_name().encode())
        secret += bytes(range(1, 1 + -len(secret) % 8))
        head = b"openssh-key-v1\0" + field(b"none") * 2 + field(b"") + (1).to_bytes(4, "big")
        return head + field(field(kind) + public) + field(secret), hidden

    d, q = draw(32), draw(32)
    yield "ssh-ed25519", 70, *openssh(b"ssh-ed25519", field(q), field(q) + field(d + q), d)
    d, q = draw(32), b"\4" + draw(64)
    curve = field(b"nistp256") + field(q)
    yield "ssh-ecdsa", 70, *openssh(b"ecdsa-sha2-nistp256", curve, curve + field(d), d)
    for bits in (2048, 3072):
        size = bits // 8
        n, primes = b"\0" + draw(size), field(draw(size)) + field(draw(size // 2)) + field(b"\0" + draw(size // 2)) + field(b"\0" + draw(size // 2))
        e = field(b"\1\0\1")
        yield f"ssh-rsa-{bits}", 70, *openssh(b"ssh-rsa", e + field(n), field(n) + e + primes, primes)
    d, q = draw(32), draw(64)
    p256, point = bytes.fromhex("06082a8648ce3d030107"), bytes.fromhex("a14403420004") + q
    yield "sec1-p256", 64, bytes.fromhex("30770201010420") + d + b"\xa0\x0a" + p256 + point, d
    d, q = draw(32), draw(64)
    point = bytes.fromhex("a14403420004") + q
    yield "pkcs8-p256", 64, bytes.fromhex("308187020100301306072a8648ce3d0201") + p256 + bytes.fromhex("046d306b0201010420") + d + point, d
    d = draw(32)
    yield "pkcs8-ed25519", 64, bytes.fromhex("302e020100300506032b657004220420") + d, d


def private_lines(stream):
    """The base64 lines of each file of `key_files` that hold 8 or more bytes of the private part, with the lines around."""
    for layout, width, data, hidden in key_files(stream):
        text = base64.b64encode(data).decode()
        lines = [text[i : i + width] for i in range(0, len(text), width)]
        start = data.index(hidden)
        for i, line in enumerate(lines):
            first, end = i * width * 3 // 4, (i * width + len(line)) * 3 // 4
            if min(end, start + len(hidden)) - max(first, start) >= 8:
                yield layout, line, lines[max(0, i - 2) : i], lines[i + 1 : i + 3]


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

    # The same for longer secrets. Every other secret here and in the two sets ends at 65 bytes, but for
    # those with a secret word; the harmless strings do not, so without these any longer value reads as harmless.
    # Lengths up to erk's 512 bytes, as many from 65 to 129 as from each doubling after it.
    def long():
        low = 65 << stream.below(3)
        return min(512, low + stream.below(low))

    anywhere = LITERALS + PLAIN
    for i in range(600):
        before, after = anywhere[i % len(anywhere)]
        around = before + ("\n" if before and after else "") + after
        meta = {"prefix": before, "source": "long_token", "surrounding": around}
        kind = i // len(anywhere) % 4
        value = stream.text([BASE64, BASE64, ALNUM + "-_", ALNUM][kind], long())
        out.append({"id": f"long_token-{i}", "input": padded(value) if kind == 1 else value, "label": "secret", "meta": meta})
    add("long_password", "secret", 160, anywhere, lambda: stream.text(SYMBOLS, 25 + stream.below(76)))
    # A token after a word for a digest is still a token unless it has a digest's length: without these, the
    # word alone would make it harmless, for in the real text only digests come after one.
    def undigested():
        length = 20 + stream.below(80)
        while length in BASE64_DIGESTS:
            length = 20 + stream.below(80)
        return length

    for i in range(240):
        before, after = DIGEST_WORDS[i % len(DIGEST_WORDS)]
        around = before + ("\n" if before and after else "") + after
        meta = {"prefix": before, "source": "digest_word_token", "surrounding": around}
        alphabet = (BASE64, ALNUM, ALNUM + "-_", SYMBOLS)[i // len(DIGEST_WORDS) % 4]
        out.append({"id": f"digest_word_token-{i}", "input": stream.text(alphabet, undigested()), "label": "secret", "meta": meta})
    # Passwords with the bytes that join words, or the parts of a path read as harmless ones do.
    add("joined_password", "secret", 160, anywhere, lambda: stream.text(JOINED, 14 + stream.below(17)))
    # `ssh-keygen` wraps a private key at 70 characters, MIME at 76.
    for i in range(150):
        length = (70, 76)[i % 2]
        for mark in ("", "+", "-"):
            line = lambda: mark + stream.text(BASE64, length)
            around = f"{line()}\n{line()}\n\n{line()}" if i // 2 % 2 else ""
            meta = {"prefix": "", "source": "alone_key_line_long", "surrounding": around}
            name = {"": "bare", "+": "added", "-": "removed"}[mark]
            out.append({"id": f"alone_key_line_long-{name}-{i}", "input": line(), "label": "secret", "meta": meta})
    # The lines of a key file are not all random: they hold names, lengths and zeros as well.
    seen = {}
    for _ in range(40):
        for layout, line, above, below in private_lines(stream):
            i = seen[layout] = seen.get(layout, -1) + 1
            if i >= 40:
                continue
            mark = ("+", "-", "")[i % 3]
            around = "\n".join([*(mark + x for x in above), "", *(mark + x for x in below)]) if i // 3 % 2 else ""
            meta = {"prefix": "", "source": "key_file_line", "surrounding": around}
            out.append({"id": f"key_file_line-{layout}-{i}", "input": mark + line, "label": "secret", "meta": meta})
    # Secrets that hold pieces of words, for in the real text only harmless strings do: passwords of two or
    # three words with a number and a symbol, a third of them with digits for some letters; random tokens after
    # the name of what they are for; credentials in base64, whose names and braces read as such pieces; and
    # tokens after ids, as a webhook's path has them.
    pick = lambda options: options[stream.below(len(options))]

    def word_password():
        while True:
            some = [pick(WORDS) for _ in range(2 + stream.below(2))]
            some = [w.capitalize() for w in some] if stream.below(4) else some
            some = [w.translate(DIGIT_LETTERS) for w in some] if stream.below(3) == 0 else some
            value = pick(["", "", "", "_", "-", "."]).join(some) + str(stream.below(10 ** (1 + stream.below(4)))) + pick("!@#$%&*?")
            if len(value) >= 14:
                return value

    def prefixed_token():
        joint = pick("_-")
        prefix = [pick(WORDS), pick(TOKEN_KINDS)] if stream.below(2) else [pick(WORDS) for _ in range(2 + stream.below(2))]
        alphabet = pick([ALNUM, ALNUM[26:], HEX, ALNUM + "-_"])
        return joint.join(prefix) + joint + stream.text(alphabet, 20 + stream.below(28))

    def encoded_credentials():
        fields = {pick(["user", "username", "login", "account"]): pick(WORDS), pick(["password", "secret", "token"]): stream.text(ALNUM, 16 + stream.below(17))}
        return base64.b64encode(json.dumps(fields, separators=pick([(",", ":"), (", ", ": ")])).encode()).decode()

    def path_token():
        ids = [stream.text(ALNUM[:26] + ALNUM[52:], 6 + stream.below(7)) for _ in range(1 + stream.below(2))]
        return "/".join([*ids, stream.text(ALNUM, 20 + stream.below(20))])

    add("word_password", "secret", 60, anywhere, word_password)
    add("prefixed_token", "secret", 64, anywhere, prefixed_token)
    add("encoded_credentials", "secret", 24, anywhere, encoded_credentials)
    add("path_token", "secret", 24, anywhere, path_token)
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
