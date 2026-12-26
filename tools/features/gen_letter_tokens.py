#!/usr/bin/env python3
"""Makes `crates/tot-model/src/features/letter_tokens.txt` (docs/features.md, "Letter tokens").

    python3 -I tools/features/gen_letter_tokens.py TOOLCHAIN OUT

TOOLCHAIN is the folder of Rust 1.99.1 with its `rust-src` and `rust-docs` components
(`rustc +1.99.1 --print sysroot`). Read are the source of the standard library, without the crates of
others in it, and the text of the Rust project's own books: both `MIT OR Apache-2.0`. OUT gets byte pair
merges learned from their runs of ASCII letters: one token a line, the first merge first.

Each step joins the two neighboring tokens whose text together is the most frequent, the first in byte
order of those as frequent. Integer counts alone, so the same text gives the same bytes. A run is
always cut into tokens the way `letters.rs` cuts one, by the function `cut`.
"""

import collections
import hashlib
import heapq
import re
import sys
from pathlib import Path

VERSION = "1.99.1"
# The SHA-256 of every run of letters read, with its count.
RUNS_ID = "24e3e52ae0ef64ddded1838b058b890e81da2532d0c66c6ad52fc8cd0d948285"
# How many tokens, and the most letters of one: `letters.rs` has both.
TOKENS = 2000
MAX_TOKEN = 10
# In the source: other people's crates, and names of processor instructions and Windows functions.
SKIP = ("backtrace", "compiler-builtins", "portable-simd", "stdarch", "vendor", "windows_link")
BOOKS = ("book", "cargo", "edition-guide", "nomicon", "reference", "rust-by-example", "rustc", "rustdoc", "style-guide")
RUN = re.compile(rb"[A-Za-z]+")
MAIN = re.compile(rb"<main>(.*?)</main>", re.S)
MARKUP = re.compile(rb"<[^>]*>|&[a-z#0-9]+;")


def texts(toolchain):
    library = toolchain / "lib/rustlib/src/rust/library"
    for path in sorted(library.rglob("*")):
        parts = path.relative_to(library).parts
        if path.suffix in (".rs", ".md") and parts[0] not in SKIP and path.name != "unicode_data.rs" and path.is_file():
            yield path.read_bytes()
    for book in BOOKS:
        pages = sorted((toolchain / "share/doc/rust/html" / book).rglob("*.html"))
        if not pages:
            sys.exit(f"{toolchain} has no {book}: it needs the rust-docs component")
        for path in pages:
            # `print.html` holds every page of the book again.
            if path.name not in ("print.html", "404.html") and (main := MAIN.search(path.read_bytes())):
                yield MARKUP.sub(b" ", main[1])


def cut(run, ranks):
    """The tokens of a run: of all neighbors that make a token, the first of the earliest token is joined, until none does."""
    parts = [run[i : i + 1] for i in range(len(run))]
    while True:
        joins = [(ranks[a + b], i) for i, (a, b) in enumerate(zip(parts, parts[1:])) if a + b in ranks]
        if not joins:
            return parts
        _, i = min(joins)
        parts[i : i + 2] = [parts[i] + parts[i + 1]]


def learn(runs, count, longest):
    words = sorted((run, times) for run, times in runs.items() if len(run) > 1)
    ranks, tokens = {}, []
    parts = [cut(run, ranks) for run, _ in words]
    totals, places = collections.Counter(), collections.defaultdict(set)

    def joined(i):
        return [a + b for a, b in zip(parts[i], parts[i][1:]) if len(a + b) <= longest]

    for i, (_, times) in enumerate(words):
        for text in joined(i):
            totals[text] += times
            places[text].add(i)
    queue = [(-total, text) for text, total in totals.items()]
    heapq.heapify(queue)
    while len(tokens) < count:
        total, text = heapq.heappop(queue)
        if totals[text] != -total:
            continue
        ranks[text] = len(tokens)
        tokens.append(text)
        changed = set()
        for i in places.pop(text):
            run, times = words[i]
            for old in joined(i):
                totals[old] -= times
                changed.add(old)
            parts[i] = cut(run, ranks)
            for new in joined(i):
                totals[new] += times
                places[new].add(i)
                changed.add(new)
        for new in changed:
            if totals[new] > 0:
                heapq.heappush(queue, (-totals[new], new))
    return tokens


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    runs = collections.Counter()
    for text in texts(Path(sys.argv[1])):
        runs.update(RUN.findall(text))
    ident = hashlib.sha256(b"".join(b"%s %d\n" % item for item in sorted(runs.items()))).hexdigest()
    if ident != RUNS_ID:
        sys.exit(f"the text is not that of Rust {VERSION}: {ident}, not {RUNS_ID}")
    Path(sys.argv[2]).write_bytes(b"".join(token + b"\n" for token in learn(runs, TOKENS, MAX_TOKEN)))


if __name__ == "__main__":
    main()
