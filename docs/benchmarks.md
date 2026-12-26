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
| `gha-ubuntu-latest` | GitHub-hosted `ubuntu-latest` runner of this repository (4 vCPU, Linux), shared with other tenants; a number from it is one run of one job |
| `cloud-vm-4` | Cloud VM, 4 vCPU, 3.8 GB RAM, Linux 6.1, cargo at 2 jobs; other processes of the same session ran on it now and then, so its numbers are upper-leaning |
| `cloud-vm-4-16g` | Cloud VM, 4 vCPU (Xeon, 2.8 GHz), 15 GB RAM, Linux 6.18, shared with other tenants; nothing else of the session ran during a timing |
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

`models/secret.json` (id `sha256:3438e87f…`, docs/recipes/secret.md) on the 800-example
`datasets/secret-vs-not` version 1.1.0: `bench/secret/run.py` builds the release
`bench_secret` example and runs five warm rounds (per-decision latency measured on each call,
throughput over the same 20,000 decisions, peak RSS under `/usr/bin/time -l`), five rounds
through the host-facing `Classifier::classify(candidate, context)` API
(docs/classifier-api.md), and five cold starts (the whole process: launch, load the model, one
decision, print, exit). The S1 warm per-decision path is `StringModel::decide` on a prepared
`Candidate`: feature extraction plus the model's decision; S3 adds the erk-seam context
mapping. Values are medians over 5 runs, with the range; load is the
1-minute load average during the rounds. On a shared machine (load 108 to 172, the
cores all busy) latency numbers are upper-leaning, the cold start and the throughput most.

Since 2026-12-25 the model is 100 trees. The linear model before it, in turn with trees of the same number and depth on the same
build, three rounds at load about 54: p50 1.42 µs and 5.00 µs, p99 14 µs and 19 µs
(medians), so the trees cost about 3.6 µs a decision, with the path each one took.

Version 3 of the features (2026-12-26) reads the value's words and parts in one more pass. Version 2's model and build in
turn with version 3's, five rounds at load about 40: p50 5.17 µs and 5.29 µs, p99 19 µs and 29 µs (medians). The p99 is
of values up to 4 KiB; erk's are at most 512 bytes.

Version 4 (2026-12-26) cuts the letters of the value into tokens. Version 3's model and build in turn with version 4's, five
rounds, load 45 at the end: p50 5.25 µs and 5.88 µs, p99 27 µs and 30 µs (medians). Values of 512 letters, the slowest there are for it:
p50 7.0 µs and 14.6 µs, p99 19 µs and 41 µs. The first 256 bytes are cut: with 512 that p99 was 122 µs, at load 60.

The same day, before that, the features began to read the value once for every count and to look a word up
in one table. Old and new builds of the S3 path with the linear model in turn, five rounds at load 22: p50
3.71 µs and 1.42 µs, p99 82 µs and 12 µs, 66 k/s and 381 k/s (medians). The long values gain most, which are
the p99 and most of the throughput: version 1.1.0 of the dataset added values of 256 bytes to 4 KiB (#108).

| Row | Measure | Value | p99 | 1 row a call | Peak RSS | Runs (range) | Load | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | `secret.json`: p50 latency of one decision (features + trees, warm) | 5.96 µs | 32 µs | 65 k/s (31 k/s–85 k/s) | 6.9 MiB | 5 (5.92 µs–6.21 µs) | 128.1–171.5 | 2026-12-26 | `m3max-shared` | `python3 -I bench/secret/run.py 5` |
| S2 | `secret.json`: cold start (process launch, model load, one decision) | 13.53 ms | — | — | 2.7 MiB | 5 (7.87 ms–33.34 ms) | 108.0–151.6 | 2026-12-26 | `m3max-shared` | `python3 -I bench/secret/run.py 5` |
| S3 | `secret.json`: p50 latency of `classify(candidate, context)` (erk seam: context map + features + trees, warm) | 6.62 µs | 33 µs | 61 k/s (41 k/s–94 k/s) | 6.9 MiB | 5 (6.17 µs–6.88 µs) | 114.3–157.9 | 2026-12-26 | `m3max-shared` | `python3 -I bench/secret/run.py 5` |

### What catches a slowdown

Two checks, one coarse and one fine:

- **A slowdown of about 6x or more fails CI.**
  `secret_model_decision_latency_stays_within_the_published_tolerance` in `apps/tot/tests/e2e.rs`
  measures 20,000 warm decisions in the unoptimized test profile and requires p50 under 250 µs and
  throughput at least 3 k/s. That is about 6x the local debug measurement of 42 µs and 18 k/s, and
  about 50x the release row S1, so shared CI runners do not flake. It compares with fixed numbers,
  not with main, so a smaller slowdown passes.
- **A smaller one is reported, and fails nothing.** On a pull request, `scripts/ci/secret-speed.sh`
  (a step of the `eval` job) builds the release `bench_secret` of the merge and of main and runs each
  eight times, in turn on one runner. `perf-report compare` then says for the p50, the p99, the
  throughput and the allocations per decision whether the change is FASTER, SLOWER, no real
  difference or can't tell. It names a difference of 2% or more that is also larger than main's own
  noise, and says CAN'T TELL when the noise could hide one of more than 5%. Allocations are a count over one pass of the
  dataset: they don't move with the machine. The answer is in the run's summary, with the machine and
  the date. Run it by hand with `scripts/ci/secret-speed.sh origin/main`.

S3 is the same decision path as S1 plus the library-adapter mapping and is reported for #12; it is
expected to stay in the low-microsecond range with S1. Neither check runs it.

## Text features

One decision of a text model ([features.md](features.md#text)) on a made-up body of 2,047 bytes
(prose, a URL, a code block): reading, normalization, terms, the TF-IDF vector over the vocabulary,
and the linear model with its explanation, warm. `bench_text` builds a vocabulary of the most
common terms over 400 made-up bodies (fixed seed; no model is trained or shipped), padded to the
size asked for; a body matches 1,829 of its terms. Each run times 5,000 decisions after a 300 ms
warm-up; values are medians over 5 runs, with the range of their p50s. The time is mostly the
lookup of each of the body's about 6,500 n-grams and words, so it grows with the body's length, and
the vocabulary's size adds the dense pass over every feature. On the same machine, in turn with
these runs, the version before (a `HashMap` keyed by each term's text) took 199 µs, p99 280 µs, for X1
and 221 µs, p99 308 µs, for X2.

| Row | Measure | Value | p99 | Runs (range) | Load | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| X1 | p50 latency of one decision, 2 KiB body, vocabulary of 20,000 terms | 103 µs | 149 µs | 5 (100 µs–103 µs) | 24–32 | 2026-12-25 | `m3max-shared` | `cargo build --release --locked -p tot --example bench_text && target/release/examples/bench_text` |
| X2 | p50 latency of one decision, 2 KiB body, vocabulary of 32,768 terms (the loader's largest) | 129 µs | 193 µs | 5 (128 µs–131 µs) | 24–32 | 2026-12-25 | `m3max-shared` | as X1, `bench_text 32768` |
| X3 | As X1 in version 2 of the features (NFKC and case folding); X1 in turn with it on this machine took 170 µs (168 µs–170 µs) | 248 µs | 383 µs | 5 (245 µs–255 µs) | 1.7–2.1 | 2026-12-25 | `cloud-vm-4-16g` | as X1, `bench_text 20000 tot-text-features-v2+unicode-16.0` |

## Training

`tot train` ([training.md](training.md)) from start to exit: reading the dataset, the features, the fit,
and checking and writing the model. T1 fits 54 features on 800 examples in 1,068 steps, T2 16,484 on 400
in 189, and T3 100 trees of depth 3 on the examples of T1. Values are medians over 5 runs, after one that isn't counted.

| Row | Measure | Value | Runs (range) | Load | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | `tot train` on string features, wall time | 137 ms | 5 (113 ms–152 ms) | 21–22 | 2026-12-25 | `m3max-shared` | `cargo build --release --locked -p tot && time target/release/tot train models/recipes/secret.json datasets/secret-vs-not --out /tmp/model.json` |
| T2 | `tot train` on text features, wall time | 240 ms | 5 (235 ms–251 ms) | 21–22 | 2026-12-25 | `m3max-shared` | as T1, `models/recipes/text.example.json datasets/moderation` |
| T3 | `tot train` of trees on string features, wall time | 67 ms | 5 (66 ms–73 ms) | 49 | 2026-12-25 | `m3max-shared` | as T1, `models/recipes/secret-trees.json datasets/secret-vs-not` |

## What a check costs

Issue #21: the policy ([docs/policy.md](policy.md)) charges each check its cost in nanoseconds, and
these rows are where those numbers come from. Only one model exists today. Same `bench_secret`
example as the S rows, run by hand because `bench/secret/run.py` reads macOS's `/usr/bin/time -l`:
five rounds, median of each round's p50. The VM is a shared cloud machine, not an idle one.

| Row | Measure | Value | p99 | 1 row a call | Runs (range) | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| K1 | `secret.json`: p50 latency of one decision (features + linear model, warm) | 7.54 µs | 21.7 µs | 115 k/s (113 k/s–119 k/s) | 5 (7.48 µs–7.79 µs) | 2026-12-20 | `hive-vm` | `cargo build --release -p tot --example bench_secret`, then `target/release/examples/bench_secret models/secret.json datasets/secret-vs-not` five times |
| K2 | `secret.json`: p50 latency of `classify(candidate, context)` (the host seam, warm); the `cost_ns` of `secret` in `models/policy.example.json` | 7.28 µs | 23.5 µs | 125 k/s (122 k/s–128 k/s) | 5 (6.94 µs–7.34 µs) | 2026-12-20 | `hive-vm` | as K1, with `--classify` |

K1 and K2 are from a different machine (a 2.2 GHz Xeon against an M3 Max) and from before the changes of
2026-12-25 above, with the linear model, so they don't compare with S1 and S3. A policy carries the cost of the machine it will run on; these are this VM's.
The moderation and trust models do not exist yet, so they have no row
([benchmarks-pending.md](benchmarks-pending.md)).
## Property and model tests

The nightly `Properties` workflow ([development.md](development.md#how-many-cases)) ran every
property and model test at 50,000 cases in a build with no optimization. It now builds under the
`props` profile and gives each costly test the cases its deliberate bugs justify
(`ci/props-runs.txt`). Seconds are medians of the runs named; "restore" is the toolchain and cargo
cache steps, "compile" the `--no-run` build, "tests" the `cargo test` run. P9 is after the text and
policy properties were added, which P3 to P6 don't have.

| Row | Measure | Value | Runs (range) | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | Before: the nightly's test step (`cargo test --profile ci -- props model`) | 342 s | 5 (233 s–440 s) | 2026-12-20 | `gha-ubuntu-latest` | step times of the five runs before this change: `gh api repos/tinkworks/tot/actions/runs/<id>/jobs` for ids 50609141607, 50471626466, 50271623836, 50031855142, 49824569164 |
| P2 | Before: the whole job, on main (restore 5 s, compile 6 s, tests 424 s, of which `tot-model` 394 s) | 439 s | 1 | 2026-12-20 | `gha-ubuntu-latest` | `gh workflow run properties.yml --ref main`, run 50633736586 |
| P3 | After, build cached: the whole job (restore 6 s, compile 4 s, tests 32 s) | 48 s | 3 (40 s–50 s) | 2026-12-20 | `gha-ubuntu-latest` | `gh workflow run properties.yml --ref <this branch>` with the cache saved by an earlier run: runs 50636720520, 50637031712, 50637209572 |
| P4 | After, first run under the profile: the whole job (restore 8 s, compile 29 s, tests 40 s) | 80 s | 4 (75 s–87 s) | 2026-12-20 | `gha-ubuntu-latest` | the same, with no cache for `props`: runs 50635834220, 50636043742, 50636269828, 50636496149 |
| P5 | Before: compile cold, then the tests at 50,000 cases (`ci` profile, seed 7) | 47 s, then 514 s | 1 | 2026-12-20 | `cloud-vm-4` | `cargo test --locked --workspace --lib --profile ci --no-run`, then `PBT_SEED=7 PBT_MAX_RUNS=50000 PBT_FAILURE_DIR=none cargo test --locked --workspace --lib --profile ci -- props model` |
| P6 | After: compile cold, then the tests (`props` profile, seed 7) | 58 s, then 70 s | 1 | 2026-12-20 | `cloud-vm-4` | `cargo test --locked --workspace --lib --profile props --no-run`, then `PBT_SEED=7 PBT_FAILURE_DIR=none scripts/ci/props.sh` |
| P7 | `bytes_past_the_cap_are_not_read` at 5,000 cases, `ci` profile | 60 s | 3 (59 s–60 s) | 2026-12-20 | `cloud-vm-4` | `PBT_SEED=7 PBT_MAX_RUNS=5000 PBT_FAILURE_DIR=none <the `ci` test binary> --exact features::props::bytes_past_the_cap_are_not_read` |
| P8 | The same, `props` profile | 22 s | 3 (18 s–23 s) | 2026-12-20 | `cloud-vm-4` | the same with `--profile props` |
| P9 | The tests with the caps of 2026-12-25 (`props` profile, seed 7); 157 s of CPU time on 4 CPUs | 45 s | 3 (45 s–48 s) | 2026-12-25 | `cloud-vm-4-16g` | `PBT_SEED=7 PBT_FAILURE_DIR=none scripts/ci/props.sh`, built before |

Per test: the cases it runs and the seconds, before in the `ci` profile at 50,000 cases (the first
five four at a time under `cargo nextest`, one run; the last alone, median of 3), after in the
`props` profile at its cap, alone, median of 3. One test, `bytes_past_the_cap_are_not_read` (C5),
was most of the time: the `tot-model` binary it is in took 470 s of P5's 514 s. C1, C3 and C4 share a
generator, which since 2026-12-25 draws fewer of the tiny values that are slow to print. Their
"before" is from another machine; on `cloud-vm-4-16g`, old and new generator in turn at 3,000 cases,
median of 3, C1 went from 5.6 s to 3.1 s, C3 from 3.0 s to 2.0 s and C4 from 2.7 s to 1.6 s.

| Row | Measure | Value | Cases | Before | Runs (range) | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | `props::generated_models_load_round_trip_and_explain_their_margin` | 19 s | 50,000 → 20,000 | 147 s | 3 (19 s–21 s) | 2026-12-25 | `cloud-vm-4-16g` | `PBT_SEED=7 PBT_MAX_RUNS=20000 PBT_FAILURE_DIR=none cargo test --locked --profile props -p tot-model --lib -- --exact <test>` |
| C2 | `metrics::props::a_report_file_round_trips` | 21 s | 50,000 → 10,000 | 135 s | 3 (21 s–24 s) | 2026-12-20 | `cloud-vm-4` | the same with 10,000 cases |
| C3 | `props::decisions_are_deterministic_and_explained` | 11 s | 50,000 → 20,000 | 73 s | 3 (11 s–11 s) | 2026-12-25 | `cloud-vm-4-16g` | as C1 |
| C4 | `props::f32_models_read_inputs_rounded_to_f32` | 9.5 s | 50,000 → 20,000 | 69 s | 3 (9.5 s–10 s) | 2026-12-25 | `cloud-vm-4-16g` | as C1 |
| C5 | `features::props::bytes_past_the_cap_are_not_read` | 8 s | 50,000 → 2,000 | 495 s | 3 (7 s–8 s) | 2026-12-20 | `cloud-vm-4` | the same with 2,000 cases |
| C6 | `rules::tests::props::rust_of_a_set_is_any_of_its_paths` | 7 s | 50,000 → 10,000 | 31 s | 3 (6 s–7 s) | 2026-12-20 | `cloud-vm-4` | the same in `tot-classify` |
| C7 | `text::props::bytes_past_the_cap_are_not_read` | 5.6 s | 50,000 → 2,000 | not finished in the nightly's 30 minutes (runs 51313771760, 51569788351) | 3 (5.1 s–5.6 s) | 2026-12-25 | `cloud-vm-4-16g` | as C1 with 2,000 cases |

What the cases buy: each row puts one deliberate bug (`ci/props-bugs.txt`) in the code a property
covers, and gives the cases the tests named took to fail an assertion, over five seeds, on a ladder
of 3, 10, 30, 100, 300, 1,000, 3,000 and 10,000: the step at which the worst seed failed. The
bug is never committed. `scripts/ci/props.sh` with its caps then fails on every bug, by the tests
named, at seed 20261220.

| Row | Measure | Value | Runs (range) | Date | Machine | Command |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | `extract` reads one byte past the value cap: `bytes_past_the_cap_are_not_read` | 3 | 5 seeds (3–3) | 2026-12-20 | `cloud-vm-4` | `scripts/ci/props-bugs.sh cases D1 "1 2 3 4 5"` |
| D2 | `ratio` of a zero denominator is NaN: `any_bytes_give_finite_named_values_the_same_twice` 3, `assembled_pieces_give_finite_values_the_same_twice` 10 | 10 | 5 seeds (3–10) | 2026-12-20 | `cloud-vm-4` | `scripts/ci/props-bugs.sh cases D2 "1 2 3 4 5"` |
| D3 | The dataset version id leaves out the header: `the_version_id_covers_the_header_and_the_examples` | 3 | 5 seeds (3–3) | 2026-12-20 | `cloud-vm-4` | `scripts/ci/props-bugs.sh cases D3 "1 2 3 4 5"` |
| D4 | The reliability table leaves a positive in the last bin uncounted: `finite_rows_report_deterministically_in_any_order` | 100 | 5 seeds (3–100) | 2026-12-20 | `cloud-vm-4` | `scripts/ci/props-bugs.sh cases D4 "1 2 3 4 5"` |
| D5 | An `f32` model reads its inputs unrounded: `f32_models_read_inputs_rounded_to_f32` | 30 | 5 seeds (3–30) | 2026-12-25 | `cloud-vm-4-16g` | `scripts/ci/props-bugs.sh cases D5 "1 2 3 4 5"` |
| D6 | The breaker half-opens one tick late: `circuitbreaker` model `rejects_exactly_within_the_cooldown_after_opening` | 3 | 5 seeds (3–3) | 2026-12-20 | `cloud-vm-4` | `scripts/ci/props-bugs.sh cases D6 "1 2 3 4 5"` |
| D7 | The token bucket has no burst cap: `ratelimit` model `tokens_stay_within_zero_and_burst` | 30 | 5 seeds (3–30) | 2026-12-20 | `cloud-vm-4` | `scripts/ci/props-bugs.sh cases D7 "1 2 3 4 5"` |
| D8 | `margin` sums the trees in reverse: `decisions_are_deterministic_and_explained` and `generated_models_load_round_trip_and_explain_their_margin`, both | 300 | 5 seeds (30–300) | 2026-12-25 | `cloud-vm-4-16g` | `scripts/ci/props-bugs.sh cases D8 "1 2 3 4 5"` |
| D9 | A canonical number prints too few digits: `canonical_numbers_read_back_exactly` | 100 | 5 seeds (30–100) | 2026-12-20 | `cloud-vm-4` | `scripts/ci/props-bugs.sh cases D9 "1 2 3 4 5"` |
| D10 | An empty reliability bin's mean is NaN: `finite_rows_report_deterministically_in_any_order` and `a_report_file_round_trips`, both | 3 | 5 seeds (3–3) | 2026-12-20 | `cloud-vm-4` | `scripts/ci/props-bugs.sh cases D10 "1 2 3 4 5"` |
| D11 | A set of paths takes its `rust` flag from the last path: `rust_of_a_set_is_any_of_its_paths` | 30 | 5 seeds (3–30) | 2026-12-20 | `cloud-vm-4` | `scripts/ci/props-bugs.sh cases D11 "1 2 3 4 5"` |
| D12 | A page's cursor is its first item: `walking_pages_visits_every_item_once` | 30 | 5 seeds (3–30) | 2026-12-25 | `cloud-vm-4-16g` | `scripts/ci/props-bugs.sh cases D12 "1 2 3 4 5"` |
| D13 | A cursor is encoded with the standard base64 alphabet: `cursor_round_trips_and_garbage_never_panics` | 3 | 5 seeds (3–3) | 2026-12-25 | `cloud-vm-4-16g` | `scripts/ci/props-bugs.sh cases D13 "1 2 3 4 5"` |
| D14 | A delay past `Duration`'s range ignores the cap: `base_delay_is_total_and_capped` | 10 | 5 seeds (3–10) | 2026-12-25 | `cloud-vm-4-16g` | `scripts/ci/props-bugs.sh cases D14 "1 2 3 4 5"` |
| D15 | The tree key leaves out the mode: `any_change_to_the_tree_moves_the_key_and_order_does_not` | 10 | 5 seeds (3–10) | 2026-12-25 | `cloud-vm-4-16g` | `scripts/ci/props-bugs.sh cases D15 "1 2 3 4 5"` |
| D16 | Uppercase hex reads as lowercase: `round_trips_and_a_changed_byte_never_reads_back_the_same` | 3,000 | 5 seeds (3–3,000) | 2026-12-25 | `cloud-vm-4-16g` | `scripts/ci/props-bugs.sh cases D16 "1 2 3 4 5"` |
| D17 | The trace keeps a path's `..`: `parse_never_panics_and_keeps_only_repository_paths` (before its generator started in a test's read: not found in 10,000) | 3,000 | 5 seeds (3–3,000) | 2026-12-25 | `cloud-vm-4-16g` | `scripts/ci/props-bugs.sh cases D17 "1 2 3 4 5"` |
| D18 | The reads scan keeps a `..` that climbs out: `scan_never_panics_and_stays_inside` (before its generator started in a read: 10,000) | 300 | 5 seeds (3–300) | 2026-12-25 | `cloud-vm-4-16g` | `scripts/ci/props-bugs.sh cases D18 "1 2 3 4 5"` |
| D19 | `terms` and `extract` read one byte past the text cap: `text::props::bytes_past_the_cap_are_not_read` | 3 | 5 seeds (3–3) | 2026-12-25 | `cloud-vm-4-16g` | `scripts/ci/props-bugs.sh cases D19 "1 2 3 4 5"` |
| D20 | An n-gram's key holds the bytes after it too: `text::props::assembled_texts_give_valid_terms_and_unit_vectors` | 3 | 5 seeds (3–3) | 2026-12-25 | `m3max-shared` | `scripts/ci/props-bugs.sh cases D20 "1 2 3 4 5"` |

A step is the first at which the test failed, so a "3" is three cases or fewer. A `.cover()` test
(the circuit breaker's) failed at 3 cases on seed 3 for lack of coverage, with no bug in the code;
the script reports that apart from a find.

## Not yet measured

Claims with no number yet are listed in [benchmarks-pending.md](benchmarks-pending.md), a file of
independent bullets that merges without conflicts.
