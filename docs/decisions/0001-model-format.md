# 0001. The model format and the runtime

Status: decided by the owner on 2026-12-15, in [#3](https://github.com/tinkworks/tot/issues/3).

[Decision 0002](0002-language-models.md) later changed the rules quoted below for embeddings and
language models. This decision stands for linear and tree models.

Amended by the owner on 2026-12-27: the LightGBM exporter (answer 5) is removed, because no shipped
model used it and LightGBM has an advisory with no fixed release. XGBoost's stays. See
[exporters.md](../exporters.md#the-frozen-lightgbm-files).

## Context

tot runs small decision models that are not LLMs: trees, linear and logistic models, and maybe
small nets. The rules in [AGENTS.md](../../AGENTS.md) bind the choice: CPU inference in Rust, no
Python at run time, the same input gives the same answer everywhere, and every decision is explained
by its features, score and threshold. A model's weights are a file loaded at run time, separate
from the code, so a hosted instance can keep its weights private.

The [research note](../research/model-formats.md) (#1) compared the options and left six questions
for the owner. The [benchmarks](../benchmarks.md#runtimes-for-small-decision-models) (#2) measured
three runtimes on one toy problem: tot's own evaluator, `tract` and `ort`.

Who trains and ships models is not decided here. That is
[#33](https://github.com/tinkworks/tot/issues/33): tot owns the secret-vs-not dataset and the small
decision models trained on it, ships each as a model file with its recipe and its eval report, and
erk uses them. #33 settles that for tot's own small models and nothing wider.

## Decision

The owner chose the "lean set" in [#3](https://github.com/tinkworks/tot/issues/3):

1. Trees and linear models first. Small nets come later through the own evaluator.
2. Rust only: no C++ engine behind a Rust API for now.
3. Bit-for-bit results across x86 and ARM for trees and linear models: additions in a fixed order,
   no fused multiply-add, and thresholds compared on the raw margin. Proven by a CI test on both.
4. Training in Python is allowed, offline, with pinned versions and the dataset hash recorded.
   Inference stays Rust only, and each export has a parity test.
5. One small tot format: canonical JSON for trees and linear models, converted from XGBoost or
   LightGBM at export, and pinned by hash. ONNX only if nets come later.
6. No downloads from build.rs. A native library, if ever needed, is fetched by Bazel as an
   http_archive pinned by sha256 and mirrored.

## Reasons

The numbers are the rows of [docs/benchmarks.md](../benchmarks.md#runtimes-for-small-decision-models),
taken on one shared Apple M3 Max on 2026-12-14. They are one machine and one toy problem.

- **Speed and size.** The own evaluator takes 42 ns for a linear model (R1) and 458 ns for 100
  trees of depth 4 (R5), in a 0.5 MiB binary. `ort` takes 1.38 µs and 3.75 µs (R3, R7) and its
  binary is 18.4 MiB. A per-request decision needs neither of the runtimes' strengths, which show
  only on batches of the dense models.
- **`tract` cannot run trees.** 283 µs for the same 100 trees (R6), about 600 times the own
  evaluator. The benchmarks note traces it to a lookup in `tract-onnx-opl` that walks every earlier
  leaf of the ensemble. It copes with the linear model and the MLP (R2, R10).
- **`ort` brings a C++ library and a download.** Building it fetches an 83,546,072-byte static
  library (about 83.5 MB, R15), which a hermetic Bazel build does not want. On macOS its default
  device policy registers CoreML, which made the linear model and the MLP about ten times slower
  (R4, R12 against R3, R11) until a consumer opts out.
- **Same answer everywhere.** The research note finds that ONNX runtimes pick kernels per CPU, so
  SIMD differences can change the last bits, and that the own evaluator can promise the result by
  construction: plain compares and sums in a fixed order. Every runtime agreed with the reference
  to within 1.2e-6 on one machine, but no result was compared across x86 and ARM yet.
- **Explanations.** Linear contributions are exact, and trees give the path to each leaf. An
  evaluator tot owns can return them; the runtimes return only the score.
- **Hosted weights stay private.** A model file loaded at run time works for every option, so this
  does not separate them.

See [docs/research/model-formats.md](../research/model-formats.md) for the full comparison and its
sources.

## What comes later

- Small nets (an MLP, an embedding table) go through the own evaluator, per answer 1. The MLP
  prototype took 125 ns there (R9).
- ONNX only if nets, or pretrained transformers, are needed that the own evaluator cannot run
  (answer 5). The runtime for it is not chosen now.

## Ruled out

- **`tract` for trees.** Unusable at 283 µs a decision (R6) until the lookup is fixed upstream.
- **A C++ engine behind a Rust API now** (`ort`, `lightgbm3`, `xgb`), per answer 2: it adds
  megabytes and a native build, and does not promise the same bits on every CPU.
- **Downloads from build.rs**, per answer 6: `ort` and `xgb` do this, and it breaks hermetic
  builds.

## Consequences

- tot writes its own evaluator and a canonical JSON format for trees and linear models, with a
  loader that never panics: [#43](https://github.com/tinkworks/tot/issues/43).
- Exporters from XGBoost and LightGBM, each with a parity test:
  [#44](https://github.com/tinkworks/tot/issues/44). LightGBM's was removed later (see the top).
- A cross-platform CI test of bit-exact results on x86 and ARM:
  [#45](https://github.com/tinkworks/tot/issues/45).
- The model loader is fuzzed ([#23](https://github.com/tinkworks/tot/issues/23)), and a model file
  is pinned by hash like the datasets.
- The `Model` trait ([#4](https://github.com/tinkworks/tot/issues/4)) and the first model
  ([#11](https://github.com/tinkworks/tot/issues/11)) build on this format.
