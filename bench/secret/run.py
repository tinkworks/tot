#!/usr/bin/env python3
"""Measures the shipped secret classifier on its dataset for docs/benchmarks.md (#26).

    python3 -I bench/secret/run.py [ROUNDS=5] [MACHINE=m3max-shared]

Builds the release `bench_secret` example, then runs ROUNDS warm rounds under `/usr/bin/time -l`
(macOS; peak RSS and warm per-decision latency/throughput), ROUNDS classify rounds through the
erk-seam `Classifier::classify` API, and ROUNDS cold-start runs (process launch, model load, one
decision, wall time). Prints the three Markdown rows; raw results go to
`target/bench-secret/results.json`.
"""

import argparse
import datetime
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "target/bench-secret"
BIN = ROOT / "target/release/examples/bench_secret"
MODEL = "models/secret.json"
DATASET = "datasets/secret-vs-not"
TIME = "/usr/bin/time"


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


def ms(v):
    return f"{v / 1e6:.2f} ms"


def max_rss(time_file):
    text = Path(time_file).read_text()
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    if not m:
        raise SystemExit(f"no maximum resident set size in {time_file}")
    return int(m.group(1))


def measured(cmd, time_file):
    proc = subprocess.run([TIME, "-l", "-o", str(time_file), *cmd], cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1]), max_rss(time_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rounds", nargs="?", type=int, default=5)
    parser.add_argument("machine", nargs="?", default="m3max-shared")
    args = parser.parse_args()
    if not Path(TIME).exists():
        raise SystemExit(f"{TIME} is required (macOS time -l)")
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "-p", "tot", "--example", "bench_secret"],
        cwd=ROOT,
        check=True,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    warm, cold, classify = [], [], []
    for _ in range(args.rounds):
        load = os.getloadavg()[0]
        row, rss = measured([str(BIN), MODEL, DATASET], OUT / "time-warm.txt")
        warm.append({**row, "rss": rss, "load1": load})
        load = os.getloadavg()[0]
        row, rss = measured([str(BIN), MODEL, DATASET, "--classify"], OUT / "time-classify.txt")
        classify.append({**row, "rss": rss, "load1": load})
        t = time.perf_counter_ns()
        proc = subprocess.run([str(BIN), MODEL, "--cold"], cwd=ROOT, capture_output=True, text=True, check=True)
        wall_ns = time.perf_counter_ns() - t
        load = os.getloadavg()[0]
        _, rss = measured([str(BIN), MODEL, "--cold"], OUT / "time-cold.txt")
        cold.append({"mode": "cold", "wall_ns": wall_ns, "rss": rss, "load1": load, "inner": json.loads(proc.stdout.strip())})
    (OUT / "results.json").write_text(json.dumps({"warm": warm, "cold": cold, "classify": classify}, indent=2) + "\n")

    def med(rows, key, fmt):
        return fmt(statistics.median(r[key] for r in rows))

    def rng(rows, key, fmt):
        vals = [r[key] for r in rows]
        return f"{fmt(min(vals))}–{fmt(max(vals))}"

    date = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    w_loads = [r["load1"] for r in warm]
    c_loads = [r["load1"] for r in cold]
    k_loads = [r["load1"] for r in classify]
    command = "`python3 -I bench/secret/run.py 5`"
    print(
        "| Row | Measure | Value | p99 | 1 row a call | Peak RSS | Runs (range) | Load | Date | Machine | Command |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    print(
        f"| S1 | `secret.json`: p50 latency of one decision (features + linear model, warm) "
        f"| {med(warm, 'p50_ns', ns)} | {med(warm, 'p99_ns', ns)} "
        f"| {med(warm, 'per_sec', rate)} ({rng(warm, 'per_sec', rate)}) | {med(warm, 'rss', mib)} "
        f"| {len(warm)} ({rng(warm, 'p50_ns', ns)}) | {min(w_loads):.1f}–{max(w_loads):.1f} "
        f"| {date} | `{args.machine}` | {command} |"
    )
    print(
        f"| S2 | `secret.json`: cold start (process launch, model load, one decision) "
        f"| {med(cold, 'wall_ns', ms)} | — | — | {med(cold, 'rss', mib)} "
        f"| {len(cold)} ({rng(cold, 'wall_ns', ms)}) | {min(c_loads):.1f}–{max(c_loads):.1f} "
        f"| {date} | `{args.machine}` | {command} |"
    )
    print(
        f"| S3 | `secret.json`: p50 latency of `classify(candidate, context)` (erk seam: context map + features + linear model, warm) "
        f"| {med(classify, 'p50_ns', ns)} | {med(classify, 'p99_ns', ns)} "
        f"| {med(classify, 'per_sec', rate)} ({rng(classify, 'per_sec', rate)}) | {med(classify, 'rss', mib)} "
        f"| {len(classify)} ({rng(classify, 'p50_ns', ns)}) | {min(k_loads):.1f}–{max(k_loads):.1f} "
        f"| {date} | `{args.machine}` | {command} |"
    )


if __name__ == "__main__":
    main()
