#!/usr/bin/env python3
"""Builds the secret-real-text dataset (issue #125): real negatives and planted positives.

    python3 -I tools/datasets/gen_secret_real_text.py --work DIR OUT

Negatives are the strings erk's entropy detector flags in real public text: public tinkworks
repositories at pinned commits (`git log -p`, lockfiles, checksum and SRI files, docs, and the logs
of pinned Actions runs), each cut with up to 256 bytes each side as erk's `Context::around` gives
it, labeled `not_secret`. Positives are synthetic secrets from a SHA-512 stream, put into the same
documents and kept only where erk's entropy detector, and no other, flags them.

Nothing leaves the machine but the fetches: the repositories and erk are cloned into `--work`, erk
is built there at ERK_COMMIT, and the dataset is written to OUT. Both must be outside this
repository (they hold real text: docs/datasets.md keeps it out). A finding that
another erk detector flags, or that may be a live secret, is dropped and never written; the latter
is named on stderr by repository and file only. Running the script twice on the same commits writes
the same bytes. The datasheet is datasets/secret-real-text/DATASHEET.md.
"""

import argparse
import concurrent.futures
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
VERSION = "1.0.0"
DESCRIPTION = (
    "Strings erk's entropy detector flags in public tinkworks text, labeled not_secret, and synthetic "
    "secrets planted in the same documents, labeled secret; each with up to 256 bytes of context a side."
)
LABELS = ["not_secret", "secret"]
LICENSE = "FSL-1.1-ALv2"
LABELED_BY = "rule: not_secret when erk's entropy detector flags it in the source text, secret when the script planted it"
CREATED = "2026-12-22"
DOMAIN = "tot-dataset-v1"
SEED = "tot-secret-real-text-v1"

# The repositories this set reads, at pinned commits, with the Actions runs whose logs it reads and
# the SHA-256 of those logs' text (`log_digest`). erk's held-out set (erk#120) must use others: the
# datasheet lists these. Never pgmem or pgmig.
REPOS = [
    {
        "name": "spectra",
        "commit": "26da687c955c4c0b6796439262fd5a02eef7ac4b",
        "runs": [
            {"id": 51102234517, "log_digest": "b69bb76d3a4ce728638bb3a9565c40f787279c3e58c24df3137aaf56260aeefc"},
            {"id": 51102234614, "log_digest": "65f8455e40145d5bd1167c67aceb16268ebd0faab8622194dfd11f0d8e25f2e7"},
        ],
    },
]
REMOTE = "https://github.com/tinkworks/{name}"
ERK_REMOTE = "https://github.com/tinkworks/erk"
ERK_COMMIT = "31e3aac901e5e497c63a7127ebd89d9e2555534a"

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


def line_of(data, start, end):
    """The whole line a value is on, without the value."""
    line_start = max(data.rfind(b"\n", 0, start), data.rfind(b"\r", 0, start)) + 1
    nl = [i for i in (data.find(b"\n", end), data.find(b"\r", end)) if i >= 0]
    line_end = min(nl) if nl else len(data)
    return data[line_start:start] + b" " + data[end:line_end]


# --- Rules ---------------------------------------------------------------------------------------


def words(text):
    """tot's word split: at every byte that is not an ASCII letter or digit, and at case changes."""
    out = []
    for run in re.findall(rb"[A-Za-z0-9]+", text):
        out.extend(m.lower() for m in re.findall(rb"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+[a-z]*|[0-9]+", run))
    return [w.decode().rstrip("0123456789") or w.decode() for w in out]


def run_together(word, first, second):
    return any(word[:i] in first and word[i:] in second for i in range(1, len(word)))


def secret_word(word):
    return word in SECRET_WORDS or word in KEY_WORDS or run_together(word, SECRET_QUALIFIERS | SECRET_WORDS, SECRET_WORDS | KEY_WORDS)


def calls_it_secret(line):
    """True when a word of the line, or two adjacent words joined, is a secret, qualifier-and-key or key word."""
    ws = words(line)
    return any(secret_word(w) for w in ws) or any(secret_word(a + b) for a, b in zip(ws, ws[1:]))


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


def near_private_key(data, start, lo, hi):
    """True inside a PEM private key block, or with a line of one in the context: erk's
    `private-key-block` detector misses short keys, and a key is never labeled `not_secret`."""
    begin = data.rfind(b"-----BEGIN ", 0, start)
    if begin >= 0 and b"PRIVATE KEY" in data[begin : data.find(b"\n", begin)] and data.find(b"-----END ", begin, start) < 0:
        return True
    return b"PRIVATE KEY-----" in data[lo:hi]


def overlaps(a_start, a_end, b_start, b_end):
    return a_start < b_end and b_start < a_end


def judge_negatives(doc, findings, people):
    """Each entropy finding of a document, kept or dropped with the first rule that applies.

    Returns (kept, drops, live): `kept` are (start, end) spans, `drops` a reason per dropped
    finding, `live` the spans of findings that may be live secrets.
    """
    data = doc["data"]
    entropy = [(f["start"], f["end"]) for f in findings if f["kind"] == ENTROPY]
    others = [(f["start"], f["end"]) for f in findings if f["kind"] != ENTROPY]
    live = [(s, e) for s, e in entropy if calls_it_secret(line_of(data, s, e))]
    live_set = set(live)
    kept, drops = [], []
    for s, e in entropy:
        lo, hi = window(data, s, e)
        if any(overlaps(lo, hi, os_, oe) for os_, oe in others):
            drops.append("other_detector")
        elif near_private_key(data, s, lo, hi):
            drops.append("private_key")
        elif (s, e) in live_set:
            drops.append("may_be_live")
        elif any(overlaps(lo, hi, ls, le) for ls, le in live):
            drops.append("near_may_be_live")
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


def diff_path_at(data, offset):
    """In a `git log -p` document: the file of the diff section at `offset`, and whether it is in a hunk."""
    head = data.rfind(b"\ndiff --git ", 0, offset)
    if head < 0:
        return None, False
    line_end = data.find(b"\n", head + 1)
    m = re.match(rb"diff --git a/(.*) b/(.*)", data[head + 1 : line_end if line_end >= 0 else len(data)])
    path = m.group(2).decode("utf-8", "replace") if m else ""
    in_hunk = data.find(b"\n@@ ", head, offset) >= 0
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
    """Groups insertions into copies of the document whose insertion points are INSERT_GAP apart."""
    groups = []
    for plan in plans:
        for group in groups:
            if all(abs(plan["offset"] - other["offset"]) >= INSERT_GAP for other in group):
                group.append(plan)
                break
        else:
            groups.append([plan])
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


def judge_positive(doc, copy, findings, start, end, people, own_spans):
    """None when a planted value is kept, else the reason it is dropped."""
    hits = [(f["start"], f["end"]) for f in findings if f["kind"] == ENTROPY]
    if (start, end) not in hits:
        if any(overlaps(start, end, s, e) for s, e in hits):
            return "span_differs"
        return "not_flagged"
    lo, hi = window(copy, start, end)
    others = [(f["start"], f["end"]) for f in findings if f["kind"] != ENTROPY]
    if any(overlaps(lo, hi, s, e) for s, e in others):
        return "other_detector"
    if near_private_key(copy, start, lo, hi):
        return "private_key"
    live = [(s, e) for s, e in hits if (s, e) not in own_spans and calls_it_secret(line_of(copy, s, e))]
    if any(overlaps(lo, hi, s, e) for s, e in live):
        return "near_may_be_live"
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


def fetch_repo(work, name, commit, remote):
    git_dir = work / f"{name}.git"
    if not git_dir.exists():
        subprocess.run(["git", "init", "-q", "--bare", str(git_dir)], check=True, env=clean_env())
    have = subprocess.run(
        ["git", "--git-dir", str(git_dir), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True, env=clean_env()
    )
    if have.returncode != 0:
        subprocess.run(
            ["git", "--git-dir", str(git_dir), "fetch", "-q", "--no-tags", remote, commit], check=True, env=clean_env()
        )
    return git_dir


def history_documents(name, git_dir, commit):
    """One document per commit of `git log -p`, its message indented as git shows it, with no author or date."""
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
        yield {"id": f"{name}:history:{sha}", "repo": name, "kind": "history", "commit": sha, "file": "", "data": part}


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
        yield {"id": f"{name}:file:{path}", "repo": name, "kind": doc_kind, "commit": commit, "file": path, "data": data}


def run_logs(work, name, run):
    """The job logs of a pinned Actions run (the archive's top-level `N_job.txt` files), fetched once."""
    path = work / f"{name}-run-{run['id']}.zip"
    if not path.exists():
        archive = subprocess.run(
            ["gh", "api", f"repos/tinkworks/{name}/actions/runs/{run['id']}/logs"], capture_output=True, env=clean_env(token=True)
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


def documents(work, repos, remote):
    for repo in repos:
        git_dir = fetch_repo(work, repo["name"], repo["commit"], remote.format(name=repo["name"]))
        people = people_of(git_dir, repo["commit"])
        for doc in history_documents(repo["name"], git_dir, repo["commit"]):
            yield doc, people
        for doc in file_documents(repo["name"], git_dir, repo["commit"]):
            yield doc, people
        for doc in ci_documents(work, repo["name"], repo):
            yield doc, people


def build(work, scan, repos=None, remote=REMOTE, jobs=None):
    """The examples, and the counts the datasheet reports. Order: document order, negatives then positives."""
    repos = REPOS if repos is None else repos
    stats = {"documents": {}, "bytes": {}, "negative_drops": {}, "positive_drops": {}, "review": {}}
    seen = set()
    examples = []
    n_neg = n_pos = 0

    def count(table, *key):
        stats[table][key] = stats[table].get(key, 0) + 1

    docs = list(documents(work, repos, remote))
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs or os.cpu_count() or 1) as pool:
        scanned = pool.map(lambda d: scan(d[0]["data"]) if len(d[0]["data"]) <= MAX_DOCUMENT else None, docs)
        judged = []
        for (doc, people), findings in zip(docs, scanned):
            key = (doc["repo"], doc["kind"])
            stats["documents"][key] = stats["documents"].get(key, 0) + 1
            stats["bytes"][key] = stats["bytes"].get(key, 0) + len(doc["data"])
            if findings is None:
                count("negative_drops", doc["repo"], doc["kind"], "too_large")
                judged.append((doc, people, [], []))
                continue
            kept, drops, live = judge_negatives(doc, findings, people)
            for reason in drops:
                count("negative_drops", doc["repo"], doc["kind"], reason)
            for s, e in live:
                place = doc["file"] or (where(doc, s) or "(message)") + f" in {doc['commit'][:12]}"
                count("review", doc["repo"], place)
            for f in findings:
                if f["kind"] != ENTROPY:
                    count("review", doc["repo"], f"{f['kind']} findings")
            judged.append((doc, people, kept, [p for p in plan_positives(doc, len(kept))] if kept else []))

        planted_copies = []
        for doc, people, kept, plans in judged:
            for group in copies(plans):
                planted_copies.append((doc, people, group))
        planted_scans = pool.map(lambda c: scan(build_copy(c[0]["data"], c[2])[0]), planted_copies)
        positives = {}
        for (doc, people, group), findings in zip(planted_copies, planted_scans):
            copy, spans = build_copy(doc["data"], group)
            own = {(s, e) for _, s, e in spans}
            for plan, s, e in spans:
                positives.setdefault(doc["id"], []).append((plan, copy, s, e, judge_positive(dict(doc, data=copy), copy, findings, s, e, people, own)))

    for doc, people, kept, plans in judged:
        for s, e in kept:
            value = doc["data"][s:e]
            ex = example("n", n_neg + 1, "not_secret", value, doc["data"], s, e, doc, doc["kind"])
            dedupe = (ex["input"], ex["meta"]["surrounding"])
            if dedupe in seen:
                count("negative_drops", doc["repo"], doc["kind"], "duplicate")
                continue
            seen.add(dedupe)
            n_neg += 1
            examples.append(ex)
        for plan, copy, s, e, reason in sorted(positives.get(doc["id"], []), key=lambda p: p[0]["offset"]):
            if reason is None:
                ex = example("p", n_pos + 1, "secret", plan["value"], copy, s, e, doc, plan["family"])
                dedupe = (ex["input"], ex["meta"]["surrounding"])
                if dedupe in seen:
                    reason = "duplicate"
                else:
                    seen.add(dedupe)
                    n_pos += 1
                    examples.append(ex)
            if reason is not None:
                count("positive_drops", doc["repo"], plan["family"], reason)
    return examples, stats


def canonical_example(ex):
    parts = [("id", ex["id"]), ("input", ex["input"]), ("label", ex["label"])]
    meta = ex.get("meta") or {}
    if meta:
        parts.append(("meta", {k: meta[k] for k in sorted(meta)}))
    return json.dumps(dict(parts), separators=(",", ":"), ensure_ascii=False)


def source_line(repos, erk):
    pins = ", ".join(f"{r['name']}@{r['commit'][:12]}" + "".join(f" run {x['id']}" for x in r["runs"]) for r in repos)
    return f"tot tools/datasets/gen_secret_real_text.py (seed {SEED}): erk {erk} scan --json over public tinkworks text: {pins}"


def provenance(repos, erk):
    return {"source": source_line(repos, erk), "synthetic": False, "license": LICENSE, "labeled_by": LABELED_BY, "created": CREATED}


def write(out, examples, repos, erk):
    body = "".join(canonical_example(ex) + "\n" for ex in examples).encode()
    head = {"format": 1, "name": NAME, "version": VERSION, "description": DESCRIPTION, "labels": LABELS, "provenance": provenance(repos, erk)}
    header = (json.dumps(head, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
    dataset_id = "sha256:" + hashlib.sha256((DOMAIN + "\n").encode() + header + body).hexdigest()
    manifest = dict(head, examples={"file": "examples.jsonl", "count": len(examples), "id": dataset_id})
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (out / "examples.jsonl").write_bytes(body)
    return dataset_id


def report(stats, examples, review):
    """Counts for the datasheet on stdout; what may be live on stderr, by repository and file only."""
    labels = {}
    for ex in examples:
        key = (ex["meta"]["repo"], ex["label"], ex["meta"]["source"])
        labels[key] = labels.get(key, 0) + 1
    for (repo, kind), n in sorted(stats["documents"].items()):
        print(f"documents {repo} {kind}: {n} ({stats['bytes'][(repo, kind)]} bytes)")
    for (repo, label, family), n in sorted(labels.items()):
        print(f"examples {repo} {label} {family}: {n}")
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
    parser = argparse.ArgumentParser(description="Build the secret-real-text dataset (issue #125).")
    parser.add_argument("out", type=Path, help="output directory, outside this repository")
    parser.add_argument("--work", type=Path, required=True, help="cache for the clones, the run logs and the erk build")
    parser.add_argument("--erk", type=Path, help=f"an erk binary to use instead of building {ERK_COMMIT[:12]} (recorded as unchecked)")
    parser.add_argument("--erk-state-dir", type=Path, help="erk's known-secret store: its matches are dropped too")
    parser.add_argument("--review", action="store_true", help="name each file with a value that may be live, on stderr")
    parser.add_argument("--jobs", type=int, help="erk scans at once (default: one per CPU)")
    args = parser.parse_args()
    out, work = args.out.resolve(), args.work.resolve()
    for name, path in (("OUT", out), ("--work", work)):
        if path == REPO or REPO in path.parents:
            raise SystemExit(f"{name} is inside the repository: real text stays out of it (docs/datasets.md)")
    work.mkdir(parents=True, exist_ok=True)
    binary = args.erk or build_erk(work)
    erk = ERK_COMMIT[:12] if args.erk is None else "(unchecked --erk binary)"
    with tempfile.TemporaryDirectory(prefix="tot-real-text-") as empty:
        examples, stats = build(work, Erk(binary, args.erk_state_dir or empty), jobs=args.jobs)
    dataset_id = write(out, examples, REPOS, erk)
    report(stats, examples, args.review)
    negatives = sum(ex["label"] == "not_secret" for ex in examples)
    print(f"{out}: {len(examples)} examples ({negatives} not_secret, {len(examples) - negatives} secret), {dataset_id}")


if __name__ == "__main__":
    main()
