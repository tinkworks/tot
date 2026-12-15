"""run.sh's results.jsonl as rows for docs/benchmarks.md: one row per (runtime, model), the median
of every run with the range in parentheses.

    python3 summarize.py RESULTS [FIRST_ROW=R1] [DATE=YYYY-MM-DD] [MACHINE=`id`]
"""

import json
import statistics
import sys
from collections import defaultdict

RUNTIMES = ["own", "tract", "ort", "ort-default"]
MODELS = ["linear", "gbdt", "mlp"]

path = sys.argv[1]
first = sys.argv[2] if len(sys.argv) > 2 else "R1"
date = sys.argv[3] if len(sys.argv) > 3 else "YYYY-MM-DD"
machine = sys.argv[4] if len(sys.argv) > 4 else "`?`"

runs = defaultdict(list)
with open(path) as f:
    for line in f:
        r = json.loads(line)
        runs[(r["runtime"], r["model"])].append(r)


def ns(v):
    if v >= 10_000:
        return f"{v / 1000:.0f} µs"
    return f"{v / 1000:.2f} µs" if v >= 1000 else f"{v:.0f} ns"


def rate(v):
    if v >= 1e6:
        return f"{v / 1e6:.1f} M/s"
    return f"{v / 1e3:.0f} k/s" if v >= 1e4 else f"{v / 1e3:.1f} k/s"


def mib(v):
    return f"{v / 2**20:.1f} MiB"


def med(rs, field, fmt):
    return fmt(statistics.median(r[field] for r in rs))


def rng(rs, field, fmt):
    vals = [r[field] for r in rs]
    return f"{fmt(min(vals))}–{fmt(max(vals))}"


letter, number = first[0], int(first[1:])
print(
    "| Row | Measure | Value | p99 | 1 row a call | 1000 rows a call | Peak RSS | Binary | Max diff from reference "
    "| Runs (range) | Load | Date | Machine | Command |"
)
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for model in MODELS:
    for runtime in RUNTIMES:
        rs = runs.get((runtime, model))
        if not rs:
            continue
        loads = [r["load1"] for r in rs]
        flipped = max(r["flipped"] for r in rs)
        diff = max(max(r["max_abs_diff"], r["batch_max_abs_diff"]) for r in rs)
        print(
            f"| {letter}{number} | `{runtime}`, {model}: p50 latency of one decision | {med(rs, 'p50_ns', ns)} "
            f"| {med(rs, 'p99_ns', ns)} | {med(rs, 'per_sec_1', rate)} ({rng(rs, 'per_sec_1', rate)}) "
            f"| {med(rs, 'per_sec_batch', rate)} ({rng(rs, 'per_sec_batch', rate)}) | {med(rs, 'max_rss', mib)} "
            f"| {mib(rs[0]['bin_bytes'])} | {diff:.1e}, {flipped} flipped "
            f"| {len(rs)} ({rng(rs, 'p50_ns', ns)}) | {min(loads):.1f}–{max(loads):.1f} | {date} | {machine} "
            f"| `bench/runtimes/run.sh 5` (`rt-{runtime.removesuffix('-default')} {model}`) |"
        )
        number += 1
