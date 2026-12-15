# Runtime prototypes (issue #2)

Throwaway prototypes behind the [runtime rows](../../docs/benchmarks.md#runtimes-for-small-decision-models)
of `docs/benchmarks.md`. They run the shortlist of
[docs/research/model-formats.md](../../docs/research/model-formats.md#a-shortlist-for-2) on one
toy problem, so the model-format decision (#3) rests on measured numbers. Not part of tot: its own
cargo workspace (the root `Cargo.lock`, `deny.toml` and CI are untouched), not built by CI, and
safe to delete once #3 is decided.

## The problem

A binary classifier over 32 features. `rt-gen` draws 20,000 training rows and 10,000 test rows
of standard-normal features from a fixed seed (splitmix64, so the data is the same everywhere),
with a label from a logistic of a mostly linear signal plus an interaction, a step and an
absolute value. It trains three models, deliberately simply:

- `linear`: logistic regression, full-batch gradient descent.
- `gbdt`: 100 gradient-boosted trees of depth 4 (logistic loss, Newton leaves, 32 quantile bins).
- `mlp`: 32 → 16 ReLU → 1 sigmoid, plain SGD.

It writes each model twice: as the own evaluator's JSON (the trees in a subset of XGBoost's JSON
layout: per-tree `left_children`, `right_children`, `split_indices`, `split_conditions`; not
checked against a file XGBoost wrote) and as ONNX (opset 13; the trees as `ai.onnx.ml`
`TreeEnsembleClassifier`, opset 3, because tract has no opset-5 `TreeEnsemble`). It also writes
its own probabilities for the test set; every runtime is checked against them.

## The candidates

| Binary | Runtime | Reads |
| --- | --- | --- |
| `rt-own` | Plain Rust: a dot product, a flattened tree walk, a 2-layer MLP; no allocation per decision | `*.json` (`serde_json`) |
| `rt-tract` | `tract-onnx` 0.23.11, pure Rust; one plan optimized for 1 row and one for 1000 rows, each state spawned once | `*.onnx` |
| `rt-ort` | `ort` 2.0.0-rc.15 (ONNX Runtime 1.31, C++, prebuilt static library downloaded at build time); 1 intra-op thread, full graph optimization, input passed as a view | `*.onnx` |

`rt-ort` asks for `AutoDevicePolicy::PreferCPU`: on macOS, ort's default policy registers the
CoreML execution provider. `RT_ORT_DEVICE=default` keeps ort's default; `run.sh` measures it too,
as runtime `ort-default`. `ort/build.rs` links clang's runtime library, which the prebuilt macOS
library needs (`___isPlatformVersionAtLeast`) and rustc's link line leaves out.

## What one run measures

Each binary loads one model and the test set, then:

1. scores the 10,000 test rows one at a time and in batches of 1000, and reports the largest
   difference from `rt-gen`'s probability, decisions flipped at the 0.5 threshold, and accuracy;
2. warms up for a second pass over the test set and at least 0.5 s;
3. times single decisions one by one (as many as fit in about 2 s, 5,000 to 200,000) for p50 and
   p99. `Instant` on macOS ticks at 41.7 ns, so values under about 100 ns are coarse;
4. times the same number of single decisions untimed, for throughput at 1 row a call;
5. times calls of 1000 rows, for batched throughput.

`run.sh` wraps each run in `/usr/bin/time -l` for the peak resident set size (it includes the
1.3 MB test set and the latency buffer, sized by each runtime’s rate), records the 1-minute load
average before each run, and repeats every (runtime, model) pair ROUNDS times, interleaved.
Binary sizes are the release binaries (`codegen-units = 1`, thin LTO, stripped, as root's
`dist` profile), statically linked.

## Run it

```bash
bench/runtimes/run.sh 5 /tmp/tot-bench   # build, train, 5 rounds; prints the summary rows
python3 bench/runtimes/summarize.py /tmp/tot-bench/results.jsonl R1 2026-12-14 '`m3max-shared`'
# One measurement by hand, after a build and rt-gen:
bench/runtimes/target/release/rt-tract gbdt /tmp/tot-bench/models
```

macOS only as written (`/usr/bin/time -l`, `stat -f`, the clang runtime path). The first build
downloads ONNX Runtime's static library into ort's cache (`libonnxruntime.a`, 83,546,072 bytes for
aarch64-apple-darwin on 2026-12-14).
