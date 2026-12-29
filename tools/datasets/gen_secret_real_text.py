#!/usr/bin/env python3
"""Builds the secret-real-text dataset (issues #125, #169): real negatives and planted positives.

    python3 -I tools/datasets/gen_secret_real_text.py --work DIR OUT

Negatives are the strings erk's entropy detector flags in real public text: the `read` rows of
datasets/secret-real-text/sources.tsv at their pinned commits (`git log -p`, lockfiles, checksum and
SRI files, docs, and the logs of pinned Actions runs), each cut with up to 256 bytes each side as
erk's `Context::around` gives it, labeled `not_secret`. Positives are synthetic secrets from a
SHA-512 stream, put into the same documents and kept only where erk's entropy detector, and no
other, flags them.

Before it fetches anything, the script asks GitHub (`gh api`) whether each repository it reads is
public, not a fork, within the size bound and under the license the list names, and stops
otherwise. Nothing leaves the machine: the repositories and erk are cloned into `--work`, erk is
built there at ERK_COMMIT, and the dataset is written to OUT. Both must be outside this repository
(they hold real text: docs/datasets.md keeps it out). A finding that another erk detector flags, or
that may be a live secret, is dropped and never written; the latter is named on stderr by repository
and file only. A finding in a file or with a value that the `erk` rows (erk's held-out set) also
have is left to them. Running the script twice on the same commits writes the same bytes. The
datasheet is datasets/secret-real-text/DATASHEET.md.
"""

import argparse
import bisect
import collections
import concurrent.futures
import functools
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

NAME = "secret-real-text"
VERSION = "3.1.0"
DESCRIPTION = (
    "Strings erk's entropy detector flags in the owner's public repositories and in others' under MIT or Apache-2.0, "
    "labeled not_secret, and synthetic secrets planted in the same documents, labeled secret; each with up to 256 "
    "bytes of context a side."
)
LABELS = ["not_secret", "secret"]
LICENSE = "each example's meta.license: the license of the repository it comes from"
LABELED_BY = "rule: not_secret when erk's entropy detector flags it in the source text, secret when the script planted it"
CREATED = "2026-12-29"
DOMAIN = "tot-dataset-v1"
SEED = "tot-secret-real-text-v1"

# The list of sources: repository, full commit, license, use (`read`, `erk` or `left out: <why>`).
SOURCES = REPO / "datasets" / NAME / "sources.tsv"
# The account whose repositories without a license the owner allowed (#169): only its rows may say
# OWNERS_OWN.
OWNER = "kaeawc"
OWNERS_OWN = "none (owner's own)"
# The owner's accounts. A repository of anyone else is read only under one of these licenses (#169).
OWNERS_ACCOUNTS = {"auto-mobile-oss", "kaeawc", "tinkworks"}
OTHERS_LICENSES = {"Apache-2.0", "MIT"}
# Licenses GitHub does not recognize (its API says NOASSERTION), and the file at the pinned commit
# that must name them.
UNRECOGNIZED_LICENSES = {"FSL-1.1-ALv2": "LICENSE-FSL.md"}
# The Actions runs whose logs are read, by repository, with the SHA-256 of those logs' text.
RUNS = {
    "tinkworks/spectra": [
        {"id": 51102234517, "log_digest": "b69bb76d3a4ce728638bb3a9565c40f787279c3e58c24df3137aaf56260aeefc"},
        {"id": 51102234614, "log_digest": "65f8455e40145d5bd1167c67aceb16268ebd0faab8622194dfd11f0d8e25f2e7"},
    ],
}
REMOTE = "https://github.com/{repository}"
ERK_REMOTE = "https://github.com/tinkworks/erk"
ERK_COMMIT = "31e3aac901e5e497c63a7127ebd89d9e2555534a"

# Bounds on each repository: the size GitHub reports (it grows with the repository, whatever commit is
# pinned) and the fetched pack (both KiB), the time one fetch may take, and how many examples of each
# label one value (in different contexts), one file and one repository may give, so none decides
# alone. Over a size or time bound the build stops: skipping would make the output depend on the
# network.
MAX_REPORTED_KIB = 384 << 10
MAX_REPO_KIB = 192 << 10
FETCH_SECONDS = 600
MAX_PER_VALUE = 4
MAX_PER_FILE = 20
MAX_PER_REPO = 200

# erk's `CONTEXT_BYTES`: the context kept on each side of a candidate.
CONTEXT_BYTES = 256
# erk's whole-input limit (`Limits::max_input_bytes`); a larger document is skipped and counted.
MAX_DOCUMENT = 64 << 20
ENTROPY = "high-entropy"
# Inserted lines are this far apart in one scanned copy, so no context holds two of them.
INSERT_GAP = 1024

LENGTH_BUCKETS = [(64, "0000-0063"), (256, "0064-0255"), (1024, "0256-1023"), (4097, "1024-4096")]

LOCKFILES = {
    "bun.lock",
    "Cargo.lock",
    "composer.lock",
    "flake.lock",
    "Gemfile.lock",
    "go.sum",
    "gradle.lockfile",
    "mix.lock",
    "MODULE.bazel.lock",
    "npm-shrinkwrap.json",
    "package-lock.json",
    "Package.resolved",
    "packages.lock.json",
    "Pipfile.lock",
    "pnpm-lock.yaml",
    "Podfile.lock",
    "poetry.lock",
    "pubspec.lock",
    "uv.lock",
    "yarn.lock",
}
CHECKSUM_NAME = re.compile(r"(?i)^(?:.*\.(?:sha1|sha256|sha512|md5)|(?:sha(?:1|224|256|384|512)|md5)sums?(?:\.txt)?|checksums?(?:\.txt)?)$")
DOC_EXTENSIONS = {"adoc", "markdown", "md", "mdx", "rst", "txt"}
SRI_EXTENSIONS = {"htm", "html"}

# tot's secret words, qualifiers and key words (crates/tot-model/src/features.rs): a flagged value
# on a line with one of these may be a live secret, so it is dropped, not labeled.
SECRET_WORDS = {
    "auth",
    "authorization",
    "bearer",
    "credential",
    "credentials",
    "creds",
    "jwt",
    "pass",
    "passphrase",
    "passwd",
    "password",
    "pwd",
    "secret",
    "secrets",
    "token",
    "tokens",
}
SECRET_QUALIFIERS = {"access", "api", "client", "encryption", "master", "priv", "private", "session", "signing"}
KEY_WORDS = {"key", "keys"}

EMAIL = re.compile(rb"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")
HOME_PATH = re.compile(rb"(?:/home/|/Users/|[A-Za-z]:\\\\?Users\\\\?)([^/\\\s\"'`]+)")
# Addresses and home directories that name no one: reserved domains (RFC 2606, RFC 6761) and
# placeholder or CI accounts. Any other address or home directory drops the finding.
RESERVED_DOMAIN = re.compile(rb"(?i)(?:^|\.)(?:example\.com|example\.net|example\.org|example|invalid|localhost|test)$")
PLACEHOLDER_USERS = {b"$user", b"${user}", b"<user>", b"example", b"runner", b"user", b"username"}
TRAILER = re.compile(rb"(?im)^\s*(?:co-authored-by|signed-off-by|reviewed-by|reported-by|helped-by|acked-by):\s*([^<\n]*)")
NOREPLY = re.compile(rb"^(?:\d+\+)?([A-Za-z0-9-]+)@users\.noreply\.github\.com$")
# Committer names that are a service, not a person.
NOT_PEOPLE = {b"GitHub", b"web-flow"}

ALNUM = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
BASE64URL = ALNUM + b"-_"
PASSWORD = ALNUM + b"!#$%&*?@^~"
SYMBOLS = b"!#$%&*?@^~"



# --- Determinism helpers -------------------------------------------------------------------------


def stream(*parts):
    return hashlib.sha512(":".join([SEED, *map(str, parts)]).encode()).digest()


def number(below, *parts):
    return int.from_bytes(stream(*parts)[:8], "big") % below


def draw(alphabet, count, *parts):
    """`count` bytes of `alphabet` from the stream of `parts`: generated, never a real key."""
    out = bytearray()
    n = 0
    while len(out) < count:
        for b in stream(*parts, n):
            if b < 256 - 256 % len(alphabet):
                out.append(alphabet[b % len(alphabet)])
                if len(out) == count:
                    break
        n += 1
    return bytes(out)


def length_bucket(value):
    for below, name in LENGTH_BUCKETS:
        if len(value) < below:
            return name
    return "4097+"


# --- Context, as erk cuts it and tot reads it ----------------------------------------------------


def around(data, start, end, max_each=CONTEXT_BYTES):
    """erk's `Context::around`: up to `max_each` bytes each side and whether more was left out."""
    start = min(start, len(data))
    end = max(min(end, len(data)), start)
    before_start = max(start - max_each, 0)
    after_end = min(end + max_each, len(data))
    return data[before_start:start], data[end:after_end], before_start > 0, after_end < len(data)


def feature_context(before, after):
    """tot's `classify`: the last line of `before` is the prefix; `before`, `\\n`, `after` the surrounding."""
    cut = max(before.rfind(b"\n"), before.rfind(b"\r"))
    prefix = before[cut + 1 :]
    surrounding = before + (b"\n" if before and after else b"") + after
    return prefix, surrounding


def window(data, start, end):
    """The byte range a finding's context covers, value included."""
    return max(start - CONTEXT_BYTES, 0), min(max(end, start) + CONTEXT_BYTES, len(data))


def line_start_at(data, at):
    """Where the line holding byte `at` starts (after its `\\n` or `\\r`); searches back only that line."""
    nl = data.rfind(b"\n", 0, at)
    return max(nl, data.rfind(b"\r", nl + 1, at)) + 1


def line_end_at(data, at):
    """Where the line holding byte `at` ends (at its `\\n` or `\\r`, or the end of `data`)."""
    nl = data.find(b"\n", at)
    stop = nl if nl >= 0 else len(data)
    cr = data.find(b"\r", at, stop)
    return cr if cr >= 0 else stop


def line_of(data, start, end):
    """The whole line a value is on, without the value."""
    return data[line_start_at(data, start) : start] + b" " + data[end : line_end_at(data, end)]


def lines_before(data, start, count=2):
    """Up to `count` whole lines before the line a value is on, nearest last."""
    out = []
    line_start = line_start_at(data, start)
    while len(out) < count and line_start > 0:
        end = line_start - 1
        if end > 0 and data[end - 1 : end + 1] == b"\r\n":
            end -= 1
        prev = line_start_at(data, end)
        out.insert(0, data[prev:end])
        line_start = prev
    return out


# --- Rules ---------------------------------------------------------------------------------------


ALNUM_RUN = re.compile(rb"[A-Za-z0-9]+")
WORD = re.compile(rb"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+[a-z]*|[0-9]+")


def run_words(run):
    """The words of one run of letters and digits."""
    return [w.decode().rstrip("0123456789") or w.decode() for w in (m.lower() for m in WORD.findall(run))]


def words(text):
    """tot's word split: at every byte that is not an ASCII letter or digit, and at case changes."""
    return [w for run in ALNUM_RUN.findall(text) for w in run_words(run)]


def run_together(word, first, second):
    return any(word[:i] in first and word[i:] in second for i in range(1, len(word)))


FIRST_HALVES = SECRET_QUALIFIERS | SECRET_WORDS
SECOND_HALVES = SECRET_WORDS | KEY_WORDS


@functools.lru_cache(maxsize=1 << 16)
def secret_word(word):
    return word in SECRET_WORDS or word in KEY_WORDS or run_together(word, FIRST_HALVES, SECOND_HALVES)


def secret_words(ws):
    """True when a word, or two adjacent words joined, is a secret, qualifier-and-key or key word."""
    return any(secret_word(w) for w in ws) or any(secret_word(a + b) for a, b in zip(ws, ws[1:]))


def calls_it_secret(line):
    """True when a word of the line, or two adjacent words joined, is a secret, qualifier-and-key or key word."""
    return secret_words(words(line))


class LineWords:
    """One line's words, indexed so that `calls_it_secret(line_of(...))` for any value on it costs
    the same however long the line: a minified file's line holds thousands of findings."""

    def __init__(self, data, line_start, line_end):
        self.data = data
        self.runs = [(m.start(), m.end()) for m in ALNUM_RUN.finditer(data, line_start, line_end)]
        self.first = []  # the index in `ws` of each run's first word
        self.ws = []
        for s, e in self.runs:
            self.first.append(len(self.ws))
            self.ws.extend(run_words(data[s:e]))
        self.first.append(len(self.ws))
        self.starts = [s for s, _ in self.runs]
        self.ends = [e for _, e in self.runs]
        n = len(self.ws)
        self.before = [False] * (n + 1)  # before[k]: secret_words(ws[:k])
        for k in range(1, n + 1):
            pair = k >= 2 and secret_word(self.ws[k - 2] + self.ws[k - 1])
            self.before[k] = self.before[k - 1] or secret_word(self.ws[k - 1]) or pair
        self.after = [False] * (n + 1)  # after[k]: secret_words(ws[k:])
        for k in range(n - 1, -1, -1):
            pair = k + 1 < n and secret_word(self.ws[k] + self.ws[k + 1])
            self.after[k] = self.after[k + 1] or secret_word(self.ws[k]) or pair

    def all(self):
        return self.before[len(self.ws)]

    def without(self, start, end):
        """`calls_it_secret(line_of(data, start, end))`: the line with the value cut out."""
        n = len(self.runs)
        i = bisect.bisect_right(self.ends, start)  # runs wholly before the value
        j = bisect.bisect_left(self.starts, end)  # runs wholly after it start at j
        mid = []
        if i < n and self.runs[i][0] < start:  # a run the value starts inside of
            mid.extend(run_words(self.data[self.runs[i][0] : start]))
        if j > 0 and self.runs[j - 1][0] < end < self.runs[j - 1][1]:  # a run it ends inside of
            mid.extend(run_words(self.data[end : self.runs[j - 1][1]]))
        k1, k2 = self.first[i], self.first[j]
        edge = self.ws[max(k1 - 1, 0) : k1] + mid + self.ws[k2 : k2 + 1]
        return self.before[k1] or self.after[k2] or secret_words(edge)


class LineIndex:
    """The `LineWords` of a document's lines, built when first asked for."""

    def __init__(self, data):
        self.data = data
        self.lines = {}

    def line(self, line_start):
        if line_start not in self.lines:
            self.lines[line_start] = LineWords(self.data, line_start, line_end_at(self.data, line_start))
        return self.lines[line_start]


@functools.lru_cache(maxsize=4)
def line_index(data):
    return LineIndex(data)


def may_be_live(data, start, end):
    """True when the value's line, or one of the two lines before it, calls it a secret or a key: a
    secret named on one line and given on the next (`"--token",` then the value) counts too."""
    index = line_index(data)
    line_start = line_start_at(data, start)
    if index.line(line_start).without(start, end):
        return True
    for _ in range(2):
        if line_start == 0:
            return False
        end_of_previous = line_start - 1
        if end_of_previous > 0 and data[end_of_previous - 1 : end_of_previous + 1] == b"\r\n":
            end_of_previous -= 1
        line_start = line_start_at(data, end_of_previous)
        if index.line(line_start).all():
            return True
    return False


# Paths of code copied from elsewhere (vendored libraries, minified files, source maps): someone
# else's text, whatever the repository's license.
VENDORED = re.compile(
    r"(?:^|/)(?:vendor|vendored|third_party|third-party|thirdparty|node_modules|bower_components|Pods|Carthage)/"
    r"|\.min\.(?:js|css)$|\.(?:js|css|min)\.map$"
)


def files_in(doc, lo, hi):
    """The files whose text the byte range covers: the document's, or in `git log -p` each diffed
    file whose section the range touches ("" for the commit message)."""
    if doc["kind"] != "history":
        return [doc["file"]]
    data = doc["data"]
    out = [diff_path_at(data, lo)[0] or ""]
    header = b"\ndiff --git "
    heads = marks(data, header)
    # A header that `lo` falls inside starts before `lo`: its section is in the range too.
    for at in heads[bisect.bisect_right(heads, lo - len(header)) :]:
        if at + len(header) > hi:
            break
        out.append(diff_path_at(data, at + len(header))[0] or "")
    return out


def vendored(doc, lo, hi):
    return any(VENDORED.search(path) for path in files_in(doc, lo, hi) if path)


# A run of letters and digits this long, in a value and whole or as a piece of a longer run in erk's
# side, makes the value shared.
SHARED_RUN = 16
RUNS_OF = re.compile(rb"[A-Za-z0-9]{%d,}" % SHARED_RUN)


class ErkSide:
    """What erk's held-out set may read (erk#120): every blob in its repositories' history, and the
    long runs of letters and digits in their text. A finding in a file erk's side also has, or whose
    value has a long run that erk's side also holds, whole or inside a longer one, goes to erk's side
    only. Less than that is not enough: files of one format start with the same characters."""

    def __init__(self, blobs=(), runs=()):
        self.blobs = set(blobs)
        self.runs = b"\n".join(sorted(set(runs)))  # no run holds a newline, so no match spans two

    def shares_file(self, doc, lo, hi):
        if doc["kind"] != "history":
            return doc.get("blob") in self.blobs
        blobs = doc.get("blobs", {})
        return any(b in self.blobs for path in files_in(doc, lo, hi) for b in blobs.get(path, ()))

    def holds(self, value):
        return any(run in self.runs for run in RUNS_OF.findall(value))


def people_of(git_dir, commit):
    """Names, logins and email local parts of everyone in a repository's history up to `commit`.

    Read from the author and committer fields and the trailers of every message; held in memory to
    drop findings near them, never written or printed.
    """
    out = git(git_dir, "log", "--format=%an%x00%cn%x00%ae%x00%ce%x00%B%x01", commit)
    names, tokens = set(), set()
    for record in out.split(b"\x01"):
        fields = record.strip(b"\n").split(b"\x00")
        if len(fields) < 5:
            continue
        an, cn, ae, ce, body = fields[0], fields[1], fields[2], fields[3], b"\x00".join(fields[4:])
        for name in [an, cn, *(m.strip() for m in TRAILER.findall(body))]:
            if name and name not in NOT_PEOPLE and not name.endswith(b"[bot]"):
                names.add(name)
        for email in (ae, ce):
            if not email or email.endswith(b"[bot]@users.noreply.github.com") or email == b"noreply@github.com":
                continue
            login = NOREPLY.match(email)
            local = login.group(1) if login else email.split(b"@")[0]
            if len(local) >= 3:
                tokens.add(local.lower())
    return People(names, tokens)


class People:
    """What a context must not mention: these names and logins, any email address or home directory."""

    def __init__(self, names, tokens):
        parts = {p for n in names for p in re.split(rb"\s+", n) if len(p) >= 3 and re.fullmatch(rb"[\w.'-]+", p)}
        exact = sorted({n for n in names if n} | parts, key=lambda s: (-len(s), s))
        loose = sorted(tokens, key=lambda s: (-len(s), s))
        self.exact = re.compile(rb"(?<![\w])(?:" + rb"|".join(map(re.escape, exact)) + rb")(?![\w])") if exact else None
        self.loose = re.compile(rb"(?i)(?<![\w])(?:" + rb"|".join(map(re.escape, loose)) + rb")(?![\w])") if loose else None

    def mentioned(self, text):
        return bool(
            any(not RESERVED_DOMAIN.search(m.group(1)) for m in EMAIL.finditer(text))
            or any(m.group(1).lower() not in PLACEHOLDER_USERS for m in HOME_PATH.finditer(text))
            or (self.exact and self.exact.search(text))
            or (self.loose and self.loose.search(text))
        )


@functools.lru_cache(maxsize=16)
def marks(data, needle):
    """Every offset of `needle` in `data`, ascending: a document is searched once, not once a finding."""
    out = []
    at = data.find(needle)
    while at >= 0:
        out.append(at)
        at = data.find(needle, at + 1)
    return out


def last_mark(data, needle, before):
    """The last `needle` that ends at or before `before` (as `data.rfind(needle, 0, before)`), or -1."""
    offsets = marks(data, needle)
    i = bisect.bisect_right(offsets, before - len(needle)) - 1
    return offsets[i] if i >= 0 else -1


def has_mark(data, needle, lo, hi):
    """Whether a whole `needle` lies in data[lo:hi] (as `data.find(needle, lo, hi) >= 0`)."""
    offsets = marks(data, needle)
    i = bisect.bisect_left(offsets, lo)
    return i < len(offsets) and offsets[i] + len(needle) <= hi


def near_private_key(data, start, lo, hi):
    """True inside a PEM private key block, or with a line of one in the context: erk's
    `private-key-block` detector misses short keys, and a key is never labeled `not_secret`."""
    begin = last_mark(data, b"-----BEGIN ", start)
    if begin >= 0 and b"PRIVATE KEY" in data[begin : data.find(b"\n", begin)] and not has_mark(data, b"-----END ", begin, start):
        return True
    return b"PRIVATE KEY-----" in data[lo:hi]


def overlaps(a_start, a_end, b_start, b_end):
    return a_start < b_end and b_start < a_end


class Spans:
    """Byte spans, sorted, asked whether any overlaps a range without trying each one."""

    def __init__(self, spans):
        self.spans = sorted(spans)
        self.starts = [s for s, _ in self.spans]
        self.longest = max((e - s for s, e in self.spans), default=0)

    def touch(self, lo, hi):
        i = bisect.bisect_left(self.starts, lo - self.longest)
        for s, e in self.spans[i : bisect.bisect_left(self.starts, hi)]:
            if overlaps(lo, hi, s, e):
                return True
        return False


NO_ERK_SIDE = ErkSide()


def judge_negatives(doc, findings, people, erk_side=NO_ERK_SIDE):
    """Each entropy finding of a document, kept or dropped with the first rule that applies.

    Returns (kept, drops, live): `kept` are (start, end) spans, `drops` a reason per dropped
    finding, `live` the spans of findings that may be live secrets.
    """
    data = doc["data"]
    entropy = [(f["start"], f["end"]) for f in findings if f["kind"] == ENTROPY]
    others = Spans((f["start"], f["end"]) for f in findings if f["kind"] != ENTROPY)
    live = [(s, e) for s, e in entropy if may_be_live(data, s, e)]
    live_set, live_spans = set(live), Spans(live)
    kept, drops = [], []
    for s, e in entropy:
        lo, hi = window(data, s, e)
        if others.touch(lo, hi):
            drops.append("other_detector")
        elif near_private_key(data, s, lo, hi):
            drops.append("private_key")
        elif (s, e) in live_set:
            drops.append("may_be_live")
        elif live_spans.touch(lo, hi):
            drops.append("near_may_be_live")
        elif erk_side.shares_file(doc, lo, hi) or erk_side.holds(data[s:e]):
            drops.append("shared_with_erk")
        elif vendored(doc, lo, hi):
            drops.append("vendored")
        elif people.mentioned(data[lo:hi]) or people.mentioned(where(doc, s).encode()):
            drops.append("person")
        elif not utf8(data[lo:hi]):
            drops.append("not_utf8")
        else:
            kept.append((s, e))
    return kept, drops, live


def where(doc, offset):
    """The file a value is in: the document's, or in `git log -p` the diffed file at `offset`."""
    if doc["kind"] == "history":
        return diff_path_at(doc["data"], offset)[0] or ""
    return doc["file"]


def utf8(b):
    try:
        b.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


# --- Positives -----------------------------------------------------------------------------------

# Lines that say what the value is (a key, a password on a command line) or say nothing (a quoted
# literal), in the syntax of the file they go in. Every one is a line erk's entropy detector flags
# and its context detectors do not, so erk hands the value to the classifier. `{v}` is the value:
# `token` (alphanumeric or base64url, 20 to 64 bytes) or `password` (12 to 24 bytes with symbols).
TEMPLATES = {
    "rust": [
        ("key_literal", "token", 'const API_KEY: &str = "{v}";'),
        ("neutral_literal", "token", 'const BODY: &str = "{v}";'),
    ],
    "js": [
        ("key_literal", "token", 'const sessionKey = "{v}";'),
        ("neutral_literal", "token", 'const body = "{v}";'),
    ],
    "python": [
        ("key_literal", "token", 'SIGNING_KEY = "{v}"'),
        ("neutral_literal", "token", 'BODY = "{v}"'),
    ],
    "json": [
        ("neutral_literal", "token", '"value": "{v}",'),
    ],
    "yaml": [
        ("neutral_literal", "token", "value: {v}"),
    ],
    "toml": [
        ("neutral_literal", "token", 'value = "{v}"'),
    ],
    "shell": [
        ("neutral_literal", "token", "export UPSTREAM_REF={v}"),
        ("command_line", "token", 'curl -H "X-Auth: {v}" https://api.example.invalid/v1/items'),
        ("password_command", "password", "mysql -u root -p{v} app"),
        ("password_command", "password", "sshpass -p {v} ssh deploy@build.example.invalid"),
    ],
    "text": [
        ("key_literal", "token", "The deploy key is {v} for now."),
        ("key_literal", "token", "Use `{v}` as the key."),
        ("command_line", "token", 'curl "https://api.example.invalid/v1/items?key={v}"'),
        ("password_text", "password", "pw {v}"),
        ("password_text", "password", "log in with {v} and change it"),
    ],
}
SYNTAX_BY_EXTENSION = {
    "bash": "shell",
    "cjs": "js",
    "js": "js",
    "json": "json",
    "jsx": "js",
    "mjs": "js",
    "py": "python",
    "rs": "rust",
    "sh": "shell",
    "toml": "toml",
    "ts": "js",
    "tsx": "js",
    "yaml": "yaml",
    "yml": "yaml",
    "zsh": "shell",
}
SYNTAX_BY_NAME = {
    "Cargo.lock": "toml",
    "Dockerfile": "shell",
    "Makefile": "shell",
    "pnpm-lock.yaml": "yaml",
    "poetry.lock": "toml",
    "uv.lock": "toml",
}


def syntax_of(path):
    name = path.rsplit("/", 1)[-1]
    if name in SYNTAX_BY_NAME:
        return SYNTAX_BY_NAME[name]
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    return SYNTAX_BY_EXTENSION.get(ext, "text")


def value_for(kind, *parts):
    if kind == "password":
        size = 12 + number(13, *parts, "size")
        body = bytearray(draw(PASSWORD, size, *parts, "body"))
        for i in range(2):  # at least two symbols, as people paste them
            at = number(size, *parts, "at", i)
            body[at] = SYMBOLS[number(len(SYMBOLS), *parts, "symbol", i)]
        return bytes(body)
    size = [20, 24, 28, 32, 36, 44, 48, 56, 64][number(9, *parts, "size")]  # never 40: a scanner shape
    alphabet = BASE64URL if number(4, *parts, "alphabet") == 0 else ALNUM
    return draw(alphabet, size, *parts, "body")


def line_starts(data):
    starts = [0]
    starts.extend(m.end() for m in re.finditer(rb"\n", data) if m.end() < len(data))
    return starts


QUOTED = re.compile(rb"\\([0-7]{3}|.)", re.S)
UNQUOTED = {b"a": b"\a", b"b": b"\b", b"t": b"\t", b"n": b"\n", b"v": b"\v", b"f": b"\f", b"r": b"\r"}


def header_path(names):
    """The file a `diff --git ` line names: `a/P b/P`, the same P twice (there are no renames here), or
    `"a/P" "b/P"` in git's C quoting when P has a quote, a control character or a byte outside ASCII."""
    half = names[: len(names) // 2]
    if half[:1] == b'"':
        half = QUOTED.sub(lambda m: bytes([int(m[1], 8) & 255]) if len(m[1]) == 3 else UNQUOTED.get(m[1], m[1]), half[1:-1])
    return half[2:].decode("utf-8", "replace")


def diff_path_at(data, offset):
    """In a `git log -p` document: the file of the diff section at `offset`, and whether it is in a hunk."""
    head = last_mark(data, b"\ndiff --git ", offset)
    if head < 0:
        return None, False
    line_end = data.find(b"\n", head + 1)
    path = header_path(data[head + len(b"\ndiff --git ") : line_end if line_end >= 0 else len(data)])
    in_hunk = has_mark(data, b"\n@@ ", head, offset)
    return path, in_hunk


def planted_line(doc, offset, value, family_template):
    """The line to insert at `offset` (a line start): the template in the syntax there, indented like the line it goes before."""
    data = doc["data"]
    nl = data.find(b"\n", offset)
    here = data[offset : nl if nl >= 0 else len(data)]
    lead = b""
    if doc["kind"] == "history":
        path, in_hunk = diff_path_at(data, offset)
        if in_hunk:
            lead = b"+" + re.match(rb"[ +-]?([ \t]*)", here).group(1)
        else:
            lead = b"    "
    elif doc["kind"] == "ci_log":
        lead = re.match(rb"(\d{4}-\d\d-\d\dT[\d:.]+Z )?", here).group(0)
    else:
        lead = re.match(rb"[ \t]*", here).group(0)
    text = family_template[2].encode().replace(b"{v}", value)
    start = offset + len(lead) + text.index(value)
    return lead + text + b"\n", start


def syntax_at(doc, offset):
    if doc["kind"] == "history":
        path, in_hunk = diff_path_at(doc["data"], offset)
        return syntax_of(path) if path and in_hunk else "text"
    if doc["kind"] == "ci_log":
        return "shell"
    return syntax_of(doc["file"])


def plan_positives(doc, count):
    """`count` insertions in a document: (offset, line, value start, value, family), from the stream."""
    starts = line_starts(doc["data"])
    plans = []
    for j in range(count):
        offset = starts[number(len(starts), doc["id"], j, "line")]
        templates = TEMPLATES[syntax_at(doc, offset)]
        template = templates[number(len(templates), doc["id"], j, "template")]
        value = value_for(template[1], doc["id"], j)
        line, start = planted_line(doc, offset, value, template)
        plans.append({"offset": offset, "line": line, "start": start, "value": value, "family": template[0]})
    return plans


def copies(plans):
    """Groups insertions into copies of the document whose insertion points are INSERT_GAP apart:
    each goes to the first copy with no insertion point within INSERT_GAP of its own."""
    groups, offsets = [], []
    for plan in plans:
        at = plan["offset"]
        for group, taken in zip(groups, offsets):
            i = bisect.bisect_left(taken, at)
            if (i == len(taken) or taken[i] - at >= INSERT_GAP) and (i == 0 or at - taken[i - 1] >= INSERT_GAP):
                group.append(plan)
                taken.insert(i, at)
                break
        else:
            groups.append([plan])
            offsets.append([at])
    return groups


def build_copy(data, group):
    """The document with a group's lines inserted, and each plan's value span in it."""
    out, last, shift, spans = [], 0, 0, []
    for plan in sorted(group, key=lambda p: p["offset"]):
        out.append(data[last : plan["offset"]])
        out.append(plan["line"])
        start = plan["start"] + shift
        spans.append((plan, start, start + len(plan["value"])))
        shift += len(plan["line"])
        last = plan["offset"]
    out.append(data[last:])
    return b"".join(out), spans


class CopyFindings:
    """erk's findings in one planted copy, indexed once for all the values planted in it."""

    def __init__(self, copy, findings, own_spans):
        hits = [(f["start"], f["end"]) for f in findings if f["kind"] == ENTROPY]
        self.hits = set(hits)
        self.hit_spans = Spans(hits)
        self.others = Spans((f["start"], f["end"]) for f in findings if f["kind"] != ENTROPY)
        self.live = Spans((s, e) for s, e in hits if (s, e) not in own_spans and may_be_live(copy, s, e))


def judge_positive(doc, copy, findings, start, end, people, own_spans, erk_side=NO_ERK_SIDE, index=None):
    """None when a planted value is kept, else the reason it is dropped. `doc` holds the copy;
    `index` is `CopyFindings` of the copy, built here when not given."""
    index = index or CopyFindings(copy, findings, own_spans)
    if (start, end) not in index.hits:
        if index.hit_spans.touch(start, end):
            return "span_differs"
        return "not_flagged"
    lo, hi = window(copy, start, end)
    if index.others.touch(lo, hi):
        return "other_detector"
    if near_private_key(copy, start, lo, hi):
        return "private_key"
    if index.live.touch(lo, hi):
        return "near_may_be_live"
    if erk_side.shares_file(doc, lo, hi):
        return "shared_with_erk"
    if vendored(doc, lo, hi):
        return "vendored"
    if people.mentioned(copy[lo:hi]) or people.mentioned(where(doc, start).encode()):
        return "person"
    if not utf8(copy[lo:hi]):
        return "not_utf8"
    return None


# --- Sources -------------------------------------------------------------------------------------


def clean_env(token=False):
    """No user config, no erk classifier (it would suppress findings), one time zone and locale; a
    GitHub token only for `gh`."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C", "TZ": "UTC"}
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0"})
    for key in ("HOME", "CARGO_HOME", "RUSTUP_HOME", *(("GH_TOKEN", "GITHUB_TOKEN") if token else ())):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def git(git_dir, *args):
    return subprocess.run(["git", "--git-dir", str(git_dir), *args], check=True, capture_output=True, env=clean_env()).stdout


REPOSITORY = re.compile(r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+")
COMMIT = re.compile(r"[0-9a-f]{40}")


def load_sources(path=SOURCES):
    """The list's rows: `repository`, `commit`, `license`, `use` (`read`, `erk`, or `left out` with
    `why`). Refuses a list that is not sorted, repeats a repository, gives OWNERS_OWN to a
    repository outside OWNER's account, or reads someone else's under another license than
    OTHERS_LICENSES."""
    rows = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) != 4:
            raise SystemExit(f"{path}:{n}: want 4 tab-separated cells: repository, commit, license, use")
        repository, commit, license, use = cells
        if not REPOSITORY.fullmatch(repository) or not COMMIT.fullmatch(commit):
            raise SystemExit(f"{path}:{n}: want owner/name and a full 40-hex commit")
        why = ""
        if use.startswith("left out: ") and len(use) > len("left out: "):
            use, why = "left out", use[len("left out: ") :]
        elif use not in ("read", "erk"):
            raise SystemExit(f"{path}:{n}: use is `read`, `erk` or `left out: <why>`")
        if use == "read" and license == OWNERS_OWN and repository.split("/")[0] != OWNER:
            raise SystemExit(f"{path}:{n}: {OWNERS_OWN!r} is only for {OWNER}'s repositories")
        if use == "read" and license in ("", "-"):
            raise SystemExit(f"{path}:{n}: a repository that is read names its license")
        if use == "read" and repository.split("/")[0] not in OWNERS_ACCOUNTS and license not in OTHERS_LICENSES:
            raise SystemExit(f"{path}:{n}: someone else's repository is read only under {' or '.join(sorted(OTHERS_LICENSES))}")
        rows.append({"repository": repository, "commit": commit, "license": license, "use": use, "why": why})
    names = [r["repository"].lower() for r in rows]
    if names != sorted(names) or len(set(names)) != len(names):
        raise SystemExit(f"{path}: repositories must be sorted and appear once")
    return rows


def github_repo(repository):
    """GitHub's answer for a repository (`gh api repos/OWNER/NAME`)."""
    p = subprocess.run(["gh", "api", f"repos/{repository}"], capture_output=True, env=clean_env(token=True))
    if p.returncode != 0:
        raise SystemExit(f"{repository}: GitHub did not answer for it (gh api failed); refusing to read it")
    return json.loads(p.stdout)


def check_github(source, answer):
    """Refuses unless GitHub says the repository is public and no larger than MAX_REPORTED_KIB, and, for
    one this set reads, not a fork and under the license the list names (no license for OWNERS_OWN,
    NOASSERTION for a license it does not recognize). An `erk` row is only compared, so its fork and
    license are erk's business."""
    repository = source["repository"]
    if answer.get("private") is not False or answer.get("visibility") != "public":
        raise SystemExit(f"{repository}: GitHub does not say it is public; refusing to read it")
    if not isinstance(answer.get("size"), int) or answer["size"] > MAX_REPORTED_KIB:
        raise SystemExit(f"{repository}: GitHub gives its size as {answer.get('size')} KiB, over the {MAX_REPORTED_KIB} KiB bound")
    if source["use"] == "erk":
        return
    if answer.get("fork") is not False:
        raise SystemExit(f"{repository}: GitHub says it is a fork, or does not say it is not; refusing to read it")
    spdx = (answer.get("license") or {}).get("spdx_id")
    if source["license"] == OWNERS_OWN:
        want = None
    elif source["license"] in UNRECOGNIZED_LICENSES:
        want = "NOASSERTION"
    else:
        want = source["license"]
    if spdx != want:
        raise SystemExit(f"{repository}: GitHub says its license is {spdx}, the list says {source['license']}; refusing to read it")


def fetch_repo(work, name, commit, remote):
    """A bare repository in `work` holding `commit`, fetched once, in FETCH_SECONDS at most and with
    a pack of MAX_REPO_KIB at most."""
    git_dir = work / f"{name.replace('/', '_')}.git"
    if not git_dir.exists():
        subprocess.run(["git", "init", "-q", "--bare", str(git_dir)], check=True, env=clean_env())
    have = subprocess.run(
        ["git", "--git-dir", str(git_dir), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True, env=clean_env()
    )
    if have.returncode != 0:
        try:
            subprocess.run(
                ["git", "--git-dir", str(git_dir), "fetch", "-q", "--no-tags", remote, commit],
                check=True,
                env=clean_env(),
                timeout=FETCH_SECONDS,
            )
        except subprocess.TimeoutExpired:
            raise SystemExit(f"{name}: the fetch took over {FETCH_SECONDS} s") from None
    counts = dict(line.split(": ", 1) for line in git(git_dir, "count-objects", "-v").decode().splitlines())
    if int(counts["size-pack"]) + int(counts["size"]) > MAX_REPO_KIB:
        raise SystemExit(f"{name}: the fetched objects are over the {MAX_REPO_KIB} KiB bound")
    return git_dir


def check_license_file(source, git_dir):
    """For a license GitHub does not recognize: the file that names it, at the pinned commit."""
    path = UNRECOGNIZED_LICENSES.get(source["license"])
    if path is None:
        return
    have = subprocess.run(
        ["git", "--git-dir", str(git_dir), "cat-file", "blob", f"{source['commit']}:{path}"], capture_output=True, env=clean_env()
    )
    if have.returncode != 0 or source["license"].encode() not in have.stdout:
        raise SystemExit(f"{source['repository']}: {path} at the pinned commit does not name {source['license']}; refusing to read it")


def history_blobs(git_dir, commit):
    """For each commit up to `commit`: each diffed file's blob before and after, as `git log -p` diffs them."""
    out = git(git_dir, "log", "--raw", "--no-abbrev", "--no-renames", "-z", "--format=%x01%H", commit)
    blobs = {}
    for part in out.split(b"\x01")[1:]:
        fields = part.split(b"\0")
        sha, rest = fields[0].strip().decode(), fields[1:]
        files = blobs.setdefault(sha, {})
        for meta, path in zip(rest[0::2], rest[1::2]):
            cols = meta.lstrip(b"\n").split(b" ")
            if len(cols) >= 4:
                files.setdefault(path.decode("utf-8", "replace"), set()).update({c.decode() for c in cols[2:4]} - {"0" * 40})
    return blobs


def history_documents(name, git_dir, commit):
    """One document per commit of `git log -p`, its message indented as git shows it, with no author or date."""
    blobs = history_blobs(git_dir, commit)
    out = git(
        git_dir,
        "log",
        "-p",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--format=commit %H%n%n%w(0,4,4)%B",
        commit,
    )
    for part in re.split(rb"(?m)^(?=commit [0-9a-f]{40}\n)", out):
        if not part:
            continue
        sha = part[7:47].decode()
        yield {
            "id": f"{name}:history:{sha}",
            "repo": name,
            "kind": "history",
            "commit": sha,
            "file": "",
            "blobs": blobs.get(sha, {}),
            "data": part,
        }


def file_kind(path):
    name = path.rsplit("/", 1)[-1]
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if name in LOCKFILES:
        return "lockfile"
    if CHECKSUM_NAME.match(name):
        return "checksum"
    if ext in SRI_EXTENSIONS:
        return "sri"
    if ext in DOC_EXTENSIONS:
        return "doc"
    return None


def file_documents(name, git_dir, commit):
    """Tracked lockfiles, checksum files, HTML with integrity attributes and docs at the pinned commit."""
    listing = git(git_dir, "ls-tree", "-r", "-z", "--full-tree", commit)
    entries = []
    for row in listing.split(b"\0"):
        if not row:
            continue
        meta, path = row.split(b"\t", 1)
        mode, kind, blob = meta.split(b" ")
        if kind != b"blob" or mode == b"120000":
            continue
        path = path.decode("utf-8", "surrogateescape")
        doc_kind = file_kind(path)
        if doc_kind:
            entries.append((path, doc_kind, blob.decode()))
    for path, doc_kind, blob in sorted(entries):
        data = git(git_dir, "cat-file", "blob", blob)
        if b"\0" in data[:8000]:
            continue
        if doc_kind == "sri" and b"integrity=" not in data:
            continue
        yield {"id": f"{name}:file:{path}", "repo": name, "kind": doc_kind, "commit": commit, "file": path, "blob": blob, "data": data}


def run_logs(work, name, run):
    """The job logs of a pinned Actions run (the archive's top-level `N_job.txt` files), fetched once."""
    path = work / f"{name.replace('/', '_')}-run-{run['id']}.zip"
    if not path.exists():
        archive = subprocess.run(
            ["gh", "api", f"repos/{name}/actions/runs/{run['id']}/logs"], capture_output=True, env=clean_env(token=True)
        )
        if archive.returncode != 0:
            raise SystemExit(f"{name}: the logs of run {run['id']} could not be fetched (expired, or gh is not signed in)")
        path.write_bytes(archive.stdout)
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as z:
        jobs = sorted((i.filename, z.read(i)) for i in z.infolist() if "/" not in i.filename and i.filename.endswith(".txt"))
    digest = hashlib.sha256(b"".join(n.encode() + b"\0" + len(d).to_bytes(8, "big") + d for n, d in jobs)).hexdigest()
    if digest != run["log_digest"]:
        raise SystemExit(f"{name}: run {run['id']}'s logs are not the pinned ones (sha256 {digest})")
    return jobs


def ci_documents(work, name, repo):
    for run in repo["runs"]:
        for job, data in run_logs(work, name, run):
            yield {
                "id": f"{name}:run:{run['id']}:{job}",
                "repo": name,
                "kind": "ci_log",
                "commit": repo["commit"],
                "file": f"actions run {run['id']}/{job}",
                "data": data,
            }


def erk_side(work, sources, remote):
    """The blobs and long letter-and-digit runs of every `erk` row's history up to its commit."""
    blobs, runs = set(), set()
    for source in sources:
        if source["use"] != "erk":
            continue
        git_dir = fetch_repo(work, source["repository"], source["commit"], remote.format(repository=source["repository"]))
        listing = git(git_dir, "rev-list", "--objects", "--no-object-names", source["commit"]).split()
        check = subprocess.run(
            ["git", "--git-dir", str(git_dir), "cat-file", "--batch-check=%(objecttype) %(objectname)"],
            input=b"\n".join(listing) + b"\n",
            check=True,
            capture_output=True,
            env=clean_env(),
        ).stdout
        ids = sorted(line.split()[1] for line in check.splitlines() if line.startswith(b"blob "))
        blobs.update(i.decode() for i in ids)
        out = subprocess.run(
            ["git", "--git-dir", str(git_dir), "cat-file", "--batch"],
            input=b"\n".join(ids) + b"\n",
            check=True,
            capture_output=True,
            env=clean_env(),
        ).stdout
        at = 0
        while at < len(out):  # `<id> blob <size>\n<bytes>\n` per blob
            head_end = out.index(b"\n", at)
            size = int(out[at:head_end].split()[2])
            runs.update(RUNS_OF.findall(out, head_end + 1, head_end + 1 + size))
            at = head_end + 1 + size + 1
    return ErkSide(blobs, runs)


# --- erk -----------------------------------------------------------------------------------------


def build_erk(work):
    src = fetch_repo(work, "erk", ERK_COMMIT, ERK_REMOTE)
    tree = work / f"erk-{ERK_COMMIT[:12]}"
    binary = work / "erk-target" / "release" / "erk"
    if not binary.exists():
        if not tree.exists():
            tree.mkdir()
            archive = git(src, "archive", "--format=tar", ERK_COMMIT)
            subprocess.run(["tar", "-x", "-C", str(tree)], input=archive, check=True)
        env = clean_env()
        env["CARGO_TARGET_DIR"] = str(work / "erk-target")
        subprocess.run(["cargo", "build", "-q", "--release", "--locked", "-p", "erk"], cwd=tree, check=True, env=env)
    return binary


class Erk:
    """`erk scan --json -` over one document, with an empty known-secret store unless given one."""

    def __init__(self, binary, state_dir):
        self.binary = str(binary)
        self.state_dir = str(state_dir)

    def __call__(self, data):
        p = subprocess.run(
            [self.binary, "scan", "--json", "--state-dir", self.state_dir, "-"], input=data, capture_output=True, env=clean_env()
        )
        if p.returncode not in (0, 1):
            raise SystemExit(f"erk failed ({p.returncode}): {p.stderr.decode('utf-8', 'replace').strip()}")
        report = json.loads(p.stdout)
        if report.get("truncated"):
            raise SystemExit("erk cut its report; a document is too large to judge")
        return report["findings"]


# --- Build ---------------------------------------------------------------------------------------


def text(b):
    return b.decode("utf-8")


def example(prefix_id, n, label, value, data, start, end, doc, family):
    before, after, tb, ta = around(data, start, end)
    prefix, surrounding = feature_context(before, after)
    meta = {
        "after_bytes": str(len(after)),
        "before_bytes": str(len(before)),
        "commit": doc["commit"],
        "doc_kind": doc["kind"],
        "length": length_bucket(value),
        "license": doc["license"],
        "prefix": text(prefix),
        "repo": doc["repo"],
        "source": family,
        "surrounding": text(surrounding),
        "truncated_after": "true" if ta else "false",
        "truncated_before": "true" if tb else "false",
    }
    path = where(dict(doc, data=data), start)
    if path:
        meta["file"] = path
    return {"id": f"{prefix_id}-{n:06d}", "input": text(value), "label": label, "meta": meta}


def documents(work, source, remote):
    """A read source's documents, after the license file check, and the people of its history."""
    name = source["repository"]
    git_dir = fetch_repo(work, name, source["commit"], remote.format(repository=name))
    check_license_file(source, git_dir)
    people = people_of(git_dir, source["commit"])
    repo = {"commit": source["commit"], "runs": RUNS.get(name, [])}
    docs = [*history_documents(name, git_dir, source["commit"]), *file_documents(name, git_dir, source["commit"]), *ci_documents(work, name, repo)]
    for doc in docs:
        doc["license"] = source["license"]
    return docs, people


def capped(examples, cap):
    """At most `cap` of the examples, the same ones on every run: those whose value and surrounding
    hash lowest, kept in their order."""
    if len(examples) <= cap:
        return examples
    rank = sorted(range(len(examples)), key=lambda i: stream("cap", examples[i]["input"], examples[i]["meta"]["surrounding"]))
    keep = set(rank[:cap])
    return [ex for i, ex in enumerate(examples) if i in keep]


def value_of(ex):
    return unmarked(ex["input"])


def file_of(ex):
    """The example's file; a commit's messages count as one."""
    return ex["meta"].get("file", "")


def capped_by(key, examples, cap):
    """At most `cap` of the examples of each `key`, in their order."""
    groups = {}
    for ex in examples:
        groups.setdefault(key(ex), []).append(ex)
    keep = {id(ex) for group in groups.values() for ex in capped(group, cap)}
    return [ex for ex in examples if id(ex) in keep]


def build(work, scan, sources, github, remote=REMOTE, jobs=None, caps=(MAX_PER_VALUE, MAX_PER_FILE, MAX_PER_REPO)):
    """The examples, and the counts the datasheet reports. Order: the list's order, then document
    order, negatives then positives. Every `read` and `erk` row is checked with GitHub before any is
    fetched."""
    read = [s for s in sources if s["use"] == "read"]
    for source in sources:
        if source["use"] != "left out":
            check_github(source, github(source["repository"]))
    side = erk_side(work, sources, remote)
    stats = {"documents": {}, "bytes": {}, "negative_drops": {}, "positive_drops": {}, "review": {}}
    seen = set()
    examples = []

    def count(table, *key):
        stats[table][key] = stats[table].get(key, 0) + 1

    def limited(of_repo, table, group):
        """What the limits on a value, a file and the repository leave of a repository's examples."""
        for reason, key, cap in zip(("value_cap", "file_cap", "repo_cap"), (value_of, file_of, lambda ex: ""), caps):
            kept = capped_by(key, of_repo, cap)
            kept_ids = {id(ex) for ex in kept}
            for ex in of_repo:
                if id(ex) not in kept_ids:
                    count(table, ex["meta"]["repo"], ex["meta"][group], reason)
            of_repo = kept
        return of_repo

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs or os.cpu_count() or 1) as pool:
        for source in read:
            docs, people = documents(work, source, remote)
            scanned = pool.map(lambda d: scan(d["data"]) if len(d["data"]) <= MAX_DOCUMENT else None, docs)
            judged = []
            for doc, findings in zip(docs, scanned):
                key = (doc["repo"], doc["kind"])
                stats["documents"][key] = stats["documents"].get(key, 0) + 1
                stats["bytes"][key] = stats["bytes"].get(key, 0) + len(doc["data"])
                if findings is None:
                    count("negative_drops", doc["repo"], doc["kind"], "too_large")
                    continue
                kept, drops, live = judge_negatives(doc, findings, people, side)
                for reason in drops:
                    count("negative_drops", doc["repo"], doc["kind"], reason)
                for s, e in live:
                    place = doc["file"] or (where(doc, s) or "(message)") + f" in {doc['commit'][:12]}"
                    count("review", doc["repo"], place)
                for f in findings:
                    if f["kind"] != ENTROPY:
                        count("review", doc["repo"], f"{f['kind']} findings")
                if kept:
                    judged.append((doc, kept))

            # The limits come before the planting: a document gets one secret for each negative it gives.
            negatives, of_doc = [], {}
            for doc, kept in judged:
                for s, e in kept:
                    ex = example("n", 0, "not_secret", doc["data"][s:e], doc["data"], s, e, doc, doc["kind"])
                    dedupe = (ex["input"], ex["meta"]["surrounding"])
                    if dedupe in seen:
                        count("negative_drops", doc["repo"], doc["kind"], "duplicate")
                        continue
                    seen.add(dedupe)
                    negatives.append(ex)
                    of_doc[id(ex)] = doc["id"]
            negatives = limited(negatives, "negative_drops", "doc_kind")
            wanted = collections.Counter(of_doc[id(ex)] for ex in negatives)
            planned = [(doc, plan_positives(doc, wanted[doc["id"]])) for doc, _ in judged if wanted[doc["id"]]]

            planted_copies = [(doc, group) for doc, plans in planned for group in copies(plans)]
            planted_scans = pool.map(lambda c: scan(build_copy(c[0]["data"], c[1])[0]), planted_copies)
            positives = {}
            for (doc, group), findings in zip(planted_copies, planted_scans):
                copy, spans = build_copy(doc["data"], group)
                own = {(s, e) for _, s, e in spans}
                index = CopyFindings(copy, findings, own)
                for plan, s, e in spans:
                    reason = judge_positive(dict(doc, data=copy), copy, findings, s, e, people, own, side, index)
                    positives.setdefault(doc["id"], []).append((plan, copy, s, e, reason))

            secrets = []
            for doc, _ in planned:
                for plan, copy, s, e, reason in sorted(positives.get(doc["id"], []), key=lambda p: p[0]["offset"]):
                    if reason is None:
                        ex = example("p", 0, "secret", plan["value"], copy, s, e, doc, plan["family"])
                        dedupe = (ex["input"], ex["meta"]["surrounding"])
                        if dedupe in seen:
                            reason = "duplicate"
                        else:
                            seen.add(dedupe)
                            secrets.append(ex)
                    if reason is not None:
                        count("positive_drops", doc["repo"], plan["family"], reason)
            examples.extend(negatives)
            examples.extend(limited(secrets, "positive_drops", "source"))
    numbers = {"not_secret": 0, "secret": 0}
    for ex in examples:
        numbers[ex["label"]] += 1
        ex["id"] = f"{'n' if ex['label'] == 'not_secret' else 'p'}-{numbers[ex['label']]:06d}"
    return examples, stats


def canonical_example(ex):
    parts = [("id", ex["id"]), ("input", ex["input"]), ("label", ex["label"])]
    meta = ex.get("meta") or {}
    if meta:
        parts.append(("meta", {k: meta[k] for k in sorted(meta)}))
    return json.dumps(dict(parts), separators=(",", ":"), ensure_ascii=False)


def source_line(sources, erk, listed=SOURCES):
    """What the build read: the list `listed` and its digest, how many repositories it read and gave to erk's side, the runs."""
    table = "".join(f"{s['repository']}\t{s['commit']}\t{s['license']}\t{s['use']}\n" for s in sources)
    digest = hashlib.sha256(table.encode()).hexdigest()[:16]
    read = sum(s["use"] == "read" for s in sources)
    side = sum(s["use"] == "erk" for s in sources)
    names = {s["repository"] for s in sources if s["use"] == "read"}
    runs = ", ".join(f"{name} run {r['id']}" for name, rs in sorted(RUNS.items()) if name in names for r in rs)
    return (
        f"tot tools/datasets/gen_secret_real_text.py (seed {SEED}): erk {erk} scan --json over {read} public repositories"
        f" of datasets/{NAME}/{listed.name} (rows sha256 {digest}, {side} more kept for erk's side)"
        + (f" and {runs}" if runs else "")
    )


def provenance(sources, erk, listed=SOURCES):
    return {"source": source_line(sources, erk, listed), "synthetic": False, "license": LICENSE, "labeled_by": LABELED_BY, "created": CREATED}


def write(out, examples, sources, erk, listed=SOURCES):
    body = "".join(canonical_example(ex) + "\n" for ex in examples).encode()
    head = {"format": 1, "name": NAME, "version": VERSION, "description": DESCRIPTION, "labels": LABELS, "provenance": provenance(sources, erk, listed)}
    header = (json.dumps(head, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
    dataset_id = "sha256:" + hashlib.sha256((DOMAIN + "\n").encode() + header + body).hexdigest()
    manifest = dict(head, examples={"file": "examples.jsonl", "count": len(examples), "id": dataset_id})
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (out / "examples.jsonl").write_bytes(body)
    return dataset_id


def unmarked(value):
    """A value without the `+`, `-` or space a diff line puts before it."""
    return value[1:] if value[:1] in ("+", "-", " ") else value


def report(stats, examples, review):
    """Counts for the datasheet on stdout; what may be live on stderr, by repository and file only."""
    labels, distinct = {}, {}
    for ex in examples:
        key = (ex["meta"]["repo"], ex["label"], ex["meta"]["source"])
        labels[key] = labels.get(key, 0) + 1
        for repo in (ex["meta"]["repo"], "(all)"):
            distinct.setdefault((repo, ex["label"]), set()).add(unmarked(ex["input"]))
    for (repo, kind), n in sorted(stats["documents"].items()):
        print(f"documents {repo} {kind}: {n} ({stats['bytes'][(repo, kind)]} bytes)")
    for (repo, label, family), n in sorted(labels.items()):
        print(f"examples {repo} {label} {family}: {n}")
    for (repo, label), values in sorted(distinct.items()):
        print(f"distinct values without a diff marker {repo} {label}: {len(values)}")
    for (repo, kind, reason), n in sorted(stats["negative_drops"].items()):
        print(f"dropped negatives {repo} {kind} {reason}: {n}")
    for (repo, family, reason), n in sorted(stats["positive_drops"].items()):
        print(f"dropped positives {repo} {family} {reason}: {n}")
    live = sorted(stats["review"].items())
    files = [k for k in live if not k[0][1].endswith(" findings")]
    print(f"may be live: {sum(n for _, n in files)} values in {len(files)} files, dropped and not written", file=sys.stderr)
    if review:
        for (repo, where), n in live:
            print(f"review: {repo} {where}: {n}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Build the secret-real-text dataset (issues #125 and #169).")
    parser.add_argument("out", type=Path, help="output directory, outside this repository")
    parser.add_argument("--work", type=Path, required=True, help="cache for the clones, the run logs and the erk build")
    parser.add_argument("--erk", type=Path, help=f"an erk binary to use instead of building {ERK_COMMIT[:12]} (recorded as unchecked)")
    parser.add_argument("--erk-state-dir", type=Path, help="erk's known-secret store: its matches are dropped too")
    parser.add_argument("--sources", type=Path, default=SOURCES, help="another list than sources.tsv, such as unseen.tsv")
    parser.add_argument("--review", action="store_true", help="name each file with a value that may be live, on stderr")
    parser.add_argument("--jobs", type=int, help="erk scans at once (default: one per CPU)")
    args = parser.parse_args()
    out, work = args.out.resolve(), args.work.resolve()
    for name, path in (("OUT", out), ("--work", work)):
        if path == REPO or REPO in path.parents:
            raise SystemExit(f"{name} is inside the repository: real text stays out of it (docs/datasets.md)")
    sources = load_sources(args.sources)
    work.mkdir(parents=True, exist_ok=True)
    binary = args.erk or build_erk(work)
    erk = ERK_COMMIT[:12] if args.erk is None else "(unchecked --erk binary)"
    with tempfile.TemporaryDirectory(prefix="tot-real-text-") as empty:
        examples, stats = build(work, Erk(binary, args.erk_state_dir or empty), sources, github_repo, jobs=args.jobs)
    dataset_id = write(out, examples, sources, erk, args.sources)
    report(stats, examples, args.review)
    negatives = sum(ex["label"] == "not_secret" for ex in examples)
    print(f"{out}: {len(examples)} examples ({negatives} not_secret, {len(examples) - negatives} secret), {dataset_id}")


if __name__ == "__main__":
    main()
