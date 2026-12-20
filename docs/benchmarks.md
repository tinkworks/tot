# Benchmarks

This file is the one source of every number tot publishes. Each row gives our value, the
date, the machine and the command that reproduces it. The README and other docs only quote rows
from here, by row id. The rules are in [AGENTS.md](../AGENTS.md#benchmarks-and-public-docs).

Values are medians. A row shows how many runs it took and their range. A number from a shared or
CI machine says so in its machine column.

The template's own rows were deleted with its other files; the rows below are tot's own.

## Format

- A row id is a capital letter and a number (`B1`), unique in the file. Group rows in sections
  by what they measure, one table per section.
- The columns are `Row`, `Measure`, `Value`, `Runs (range)`, `Date`, `Machine`, `Command`. A
  section may add columns (a second value, memory), but not drop these.
- `Date` is `YYYY-MM-DD`. `Machine` is an id from the Machines table, so add the machine first.
- `Command` reproduces the value.
- A doc cites a row as `[B1](benchmarks.md#section-heading)`; `cargo t` checks that the README's
  links resolve.

## Machines

| Id | Machine |
| --- | --- |
| `hive-vm` | Intel Xeon @ 2.20 GHz (4 vCPUs), 4 GB, Linux 6.1, a cloud VM (shared host); 1-minute load average 0.8–1.4 during the measurements |
| `m3max-shared` | Apple M3 Max (16 cores), 128 GB, macOS 26.6.2. Shared: other agents' builds and tests ran on it during the measurements; each row gives the 1-minute load average |

## Runtimes for small decision models

Issue #2: the shortlist of [docs/research/model-formats.md](research/model-formats.md#a-shortlist-for-2)
on one toy problem, a binary classifier over 32 features (synthetic data, fixed seed). Three models:
`linear` (logistic regression), `gbdt` (100 trees of depth 4) and `mlp` (32 → 16 ReLU → 1). Three
runtimes: `own` (plain Rust reading JSON, the trees in a subset of XGBoost's layout), `tract`
0.23.11 and `ort` 2.0.0-rc.15 (ONNX Runtime 1.31), both reading the same ONNX files. `ort` runs
on the CPU with one thread; `ort-default` is the same binary with ort's default device policy,
which on macOS registers CoreML. The prototypes, the training and how each number is taken are in
[bench/runtimes](../bench/runtimes/README.md).

Value is the median p50 latency of one decision (one row a call, after a warm-up); p99 and the
throughputs are medians too, with the range over the runs in parentheses. `Instant` on macOS
ticks at 41.7 ns, so latencies under about 100 ns are coarse; the throughput columns are not. Peak
RSS is the process's maximum resident set (`/usr/bin/time -l`), including a 1.3 MB test set and
the latency buffer, which is sized by each runtime’s rate (about 1.6 MB for `own`, much less for the slower runtimes), so it counts against `own`. Binary is the stripped release binary, statically
linked, with only that runtime in it. Max diff is the largest difference from `rt-gen`'s own
probability over the 10,000 test rows, and how many decisions it flipped at the 0.5 threshold.
Load is the 1-minute load average before each run on a shared 16-core machine; the benchmark uses
one core, and the narrow ranges suggest the load did not move these numbers much, but they are
not from an idle machine.

| Row | Measure | Value | p99 | 1 row a call | 1000 rows a call | Peak RSS | Binary | Max diff from reference | Runs (range) | Load | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R1 | `own`, linear: p50 latency of one decision | 42 ns | 83 ns | 103.6 M/s (101.0 M/s–103.8 M/s) | 114.5 M/s (112.2 M/s–115.1 M/s) | 5.8 MiB | 0.5 MiB | 1.8e-07, 0 flipped | 5 (42 ns–42 ns) | 5.0–6.9 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`rt-own linear`) |
| R2 | `tract`, linear: p50 latency of one decision | 625 ns | 709 ns | 1.6 M/s (1.6 M/s–1.7 M/s) | 83.8 M/s (76.1 M/s–84.7 M/s) | 12.0 MiB | 16.6 MiB | 1.8e-07, 0 flipped | 5 (583 ns–625 ns) | 5.0–6.9 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`rt-tract linear`) |
| R3 | `ort`, linear: p50 latency of one decision | 1.38 µs | 1.71 µs | 725 k/s (694 k/s–733 k/s) | 113.9 M/s (104.3 M/s–115.8 M/s) | 27.1 MiB | 18.4 MiB | 1.3e-07, 0 flipped | 5 (1.38 µs–1.38 µs) | 5.0–6.9 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`rt-ort linear`) |
| R4 | `ort-default`, linear: p50 latency of one decision | 16 µs | 23 µs | 63 k/s (62 k/s–64 k/s) | 39.0 M/s (35.1 M/s–42.7 M/s) | 37.1 MiB | 18.4 MiB | 2.1e-07, 0 flipped | 5 (16 µs–16 µs) | 5.0–6.9 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`RT_ORT_DEVICE=default rt-ort linear`) |
| R5 | `own`, gbdt: p50 latency of one decision | 458 ns | 542 ns | 2.3 M/s (2.3 M/s–2.4 M/s) | 2.3 M/s (2.3 M/s–2.4 M/s) | 6.0 MiB | 0.5 MiB | 2.4e-07, 0 flipped | 5 (458 ns–458 ns) | 5.0–6.7 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`rt-own gbdt`) |
| R6 | `tract`, gbdt: p50 latency of one decision | 283 µs | 311 µs | 3.5 k/s (3.5 k/s–3.6 k/s) | 3.6 k/s (3.5 k/s–3.6 k/s) | 10.8 MiB | 16.6 MiB | 1.8e-07, 0 flipped | 5 (283 µs–283 µs) | 5.0–6.7 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`rt-tract gbdt`) |
| R7 | `ort`, gbdt: p50 latency of one decision | 3.75 µs | 4.71 µs | 268 k/s (258 k/s–272 k/s) | 542 k/s (528 k/s–553 k/s) | 29.2 MiB | 18.4 MiB | 1.8e-07, 0 flipped | 5 (3.67 µs–3.88 µs) | 4.9–6.8 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`rt-ort gbdt`) |
| R8 | `ort-default`, gbdt: p50 latency of one decision | 3.75 µs | 4.62 µs | 264 k/s (258 k/s–267 k/s) | 552 k/s (529 k/s–554 k/s) | 29.5 MiB | 18.4 MiB | 1.8e-07, 0 flipped | 5 (3.75 µs–3.88 µs) | 4.8–6.7 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`RT_ORT_DEVICE=default rt-ort gbdt`) |
| R9 | `own`, mlp: p50 latency of one decision | 125 ns | 167 ns | 9.0 M/s (8.8 M/s–9.1 M/s) | 9.0 M/s (8.4 M/s–9.2 M/s) | 5.8 MiB | 0.5 MiB | 1.2e-06, 0 flipped | 5 (125 ns–125 ns) | 4.8–6.7 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`rt-own mlp`) |
| R10 | `tract`, mlp: p50 latency of one decision | 1.08 µs | 1.29 µs | 944 k/s (914 k/s–963 k/s) | 35.4 M/s (35.2 M/s–35.5 M/s) | 12.6 MiB | 16.6 MiB | 1.0e-06, 0 flipped | 5 (1.04 µs–1.08 µs) | 4.8–6.7 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`rt-tract mlp`) |
| R11 | `ort`, mlp: p50 latency of one decision | 1.75 µs | 2.17 µs | 562 k/s (523 k/s–568 k/s) | 55.0 M/s (54.7 M/s–55.2 M/s) | 27.2 MiB | 18.4 MiB | 1.0e-06, 0 flipped | 5 (1.75 µs–1.79 µs) | 4.8–6.5 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`rt-ort mlp`) |
| R12 | `ort-default`, mlp: p50 latency of one decision | 17 µs | 22 µs | 60 k/s (59 k/s–61 k/s) | 25.8 M/s (25.3 M/s–26.8 M/s) | 37.0 MiB | 18.4 MiB | 9.8e-07, 0 flipped | 5 (16 µs–17 µs) | 4.8–6.5 | 2026-12-14 | `m3max-shared` | `bench/runtimes/run.sh 5` (`RT_ORT_DEVICE=default rt-ort mlp`) |

The models' test accuracy (from `rt-gen`, matched by every runtime): `linear` 0.7866, `gbdt`
0.7996, `mlp` 0.8478.

Notes:

- `tract`'s `gbdt` row is not a tree-walk cost: batching does not help it, and the time goes into
  finding each leaf's weights. In `tract-onnx-opl` 0.23.11, `src/ml/tree.rs` line 171 reaches a
  leaf's class weights with `outer_iter().skip(leaf.start_id)`, which steps through every earlier
  leaf of the whole ensemble, so a decision costs in proportion to trees times leaves. A fix
  upstream would likely bring it near the others; the row measures the release as it is.
- `ort-default` puts the linear and MLP graphs on CoreML, about ten times slower per decision than
  `ort` on the CPU here, while the tree ensemble runs at CPU speed. This is read from the timings, not from where `ort` reports placing each node. A consumer on macOS has to opt out.
- Every runtime agreed with the reference to within 1.2e-6 and flipped no decision, on one machine.
  Cross-platform agreement of these runtimes (x86 against ARM) is not measured here. tot's own
  evaluator is: [`bit_exact`](../crates/tot-model/src/bit_exact.rs) compares its raw margins bit for
  bit with committed values on x86 and ARM Linux in every pull request
  (the `bit-exact` job of [ci.yml](../.github/workflows/ci.yml)).

### Runtime dependencies

| Row | Measure | Value | Runs (range) | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- |
| R13 | `own`: crates built (normal and build dependencies) | 11 | 1 (deterministic) | 2026-12-14 | `m3max-shared` | `cargo tree --locked -p rt-own -e normal,build --prefix none --no-dedupe` in `bench/runtimes`, counting unique crates other than `rt-*` |
| R14 | `tract`: crates built | 99 | 1 (deterministic) | 2026-12-14 | `m3max-shared` | as R13, `-p rt-tract` |
| R15 | `ort`: crates built, plus ONNX Runtime's prebuilt static library, downloaded at build time | 45, and an 83,546,072-byte `libonnxruntime.a` (aarch64-apple-darwin) | 1 (deterministic) | 2026-12-14 | `m3max-shared` | as R13, `-p rt-ort`; `ls -l ~/Library/Caches/ort.pyke.io/dfbin/aarch64-apple-darwin/*/libonnxruntime.a` |

### What the numbers suggest

For the owner's decision in #3, not a decision. On this problem the own evaluator is the fastest
and smallest by a wide margin: 42 ns for the linear model (one clock tick; throughput suggests about 10 ns), 458 ns for 100 trees and 125 ns for the
MLP per decision, in a 0.5 MiB binary with 11 crates, where `tract` and `ort` add 16–18 MiB and
cost 0.6–4 µs a decision for one row. The runtimes win only on batches of the dense models
(`linear` and `mlp` at 1000 rows a call), which a per-request decision does not use. `tract` as
released cannot be used for tree ensembles (283 µs a decision), so trees through ONNX today mean
`ort` and its C++ library, downloaded at build time. `ort`'s 1–4 µs is fast enough for any
per-request decision tot has in view, so the choice between them may turn less on speed than on the
open questions in the research note: whether a C++ engine counts as "CPU inference in Rust", a
non-hermetic build, and whether small nets are needed at all.

## The secret classifier

`models/secret.json` (id `sha256:a9045641…`, docs/recipes/secret.md) on the 480-example
`datasets/secret-vs-not` version 1.0.0: `bench/secret/run.py` builds the release
`bench_secret` example and runs five warm rounds (per-decision latency measured on each call,
throughput over the same 20,000 decisions, peak RSS under `/usr/bin/time -l`), five rounds
through the host-facing `Classifier::classify(candidate, context)` API
(docs/classifier-api.md), and five cold starts (the whole process: launch, load the model, one
decision, print, exit). The S1 warm per-decision path is `StringModel::decide` on a prepared
`Candidate`: feature extraction plus the linear model decision; S3 adds the erk-seam context
mapping and candidate copy. Values are medians over 5 runs, with the range; load is the
1-minute load average during the rounds. On a shared machine (load 7.3–7.5 here) latency
numbers are upper-leaning.

| Row | Measure | Value | p99 | 1 row a call | Peak RSS | Runs (range) | Load | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | `secret.json`: p50 latency of one decision (features + linear model, warm) | 2.33 µs | 5.54 µs | 402 k/s (400 k/s–405 k/s) | 4.7 MiB | 5 (2.29 µs–2.33 µs) | 7.3–7.5 | 2026-12-16 | `m3max-shared` | `python3 -I bench/secret/run.py 5` |
| S2 | `secret.json`: cold start (process launch, model load, one decision) | 3.23 ms | — | — | 2.0 MiB | 5 (3.00 ms–3.30 ms) | 7.3–7.5 | 2026-12-16 | `m3max-shared` | `python3 -I bench/secret/run.py 5` |
| S3 | `secret.json`: p50 latency of `classify(candidate, context)` (erk seam: context map + features + linear model, warm) | 2.38 µs | 6.17 µs | 404 k/s (399 k/s–406 k/s) | 5.0 MiB | 5 (2.38 µs–2.38 µs) | 7.3–7.5 | 2026-12-16 | `m3max-shared` | `python3 -I bench/secret/run.py 5` |

A regression in S1 fails CI: `secret_model_decision_latency_stays_within_the_published_tolerance`
in `apps/tot/tests/e2e.rs` measures 20,000 warm decisions in the unoptimized test profile and
requires p50 under 250 µs and throughput at least 4 k/s. That is deliberately loose against the
published release row S1 (about 7x the local debug measurement and ~100x the release number) so
shared CI runners do not flake, while a 10x regression still fails; the tolerance is stated in
the test. S3 is the same decision path plus the library-adapter mapping and is reported for
#12; it is expected to stay in the low-microsecond range with S1.

## What a check costs

Issue #21: the policy ([docs/policy.md](policy.md)) charges each check its cost in nanoseconds, and
these rows are where those numbers come from. Only one model exists today. Same `bench_secret`
example as the S rows, run by hand because `bench/secret/run.py` reads macOS's `/usr/bin/time -l`:
five rounds, median of each round's p50. The VM is a shared cloud machine, not an idle one.

| Row | Measure | Value | p99 | 1 row a call | Runs (range) | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | `secret.json`: p50 latency of one decision (features + linear model, warm) | 7.54 µs | 21.7 µs | 115 k/s (113 k/s–119 k/s) | 5 (7.48 µs–7.79 µs) | 2026-12-20 | `hive-vm` | `cargo build --release -p tot --example bench_secret`, then `target/release/examples/bench_secret models/secret.json datasets/secret-vs-not` five times |
| C2 | `secret.json`: p50 latency of `classify(candidate, context)` (the host seam, warm); the `cost_ns` of `secret` in `models/policy.example.json` | 7.28 µs | 23.5 µs | 125 k/s (122 k/s–128 k/s) | 5 (6.94 µs–7.34 µs) | 2026-12-20 | `hive-vm` | as C1, with `--classify` |

C1 and C2 are about three times S1 and S3: a different machine (a 2.2 GHz Xeon against an M3 Max),
not a regression. A policy carries the cost of the machine it will run on; these are this VM's.
The moderation and trust models do not exist yet, so they have no row
([benchmarks-pending.md](benchmarks-pending.md)).

## Not yet measured

Claims with no number yet are listed in [benchmarks-pending.md](benchmarks-pending.md), a file of
independent bullets that merges without conflicts.
