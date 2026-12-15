# Model formats and runtimes

Issue #1: the options for storing and running tot's models, compared. This page compares; it does
not pick. The prototypes and numbers are #2 and the decision is #3 (`docs/decisions/`).

tot's models are small and not LLMs: gradient-boosted trees, linear and logistic models, and small
neural nets (an MLP, an embedding table). The constraints come from [AGENTS.md](../../AGENTS.md):
CPU inference in Rust, the same answer for the same input everywhere, and every decision explained
by its features, score and threshold. From the platform decisions (mek `docs/platform.md`,
2026-12-13): mek's server runs these models for scrutiny and anti-abuse, the code and training
method are open, and the hosted instance's weights and thresholds stay private until released
after a delay. So a model's weights must be a file loaded at run time, separate from the code.

Versions, dates and licenses were read from crates.io and GitHub on 2026-12-13. No speed or size
here is ours: tot has measured nothing yet, and the
[benchmarks rule](../../AGENTS.md#benchmarks-and-public-docs) keeps unmeasured numbers out of the
docs. Where the table says "#2", the number comes from that prototype.

## The options

| Option | Models | Format shipped | Pure Rust? | Speed (CPU, one decision) | Binary size | Same answer everywhere | Explaining a decision | Format stability | License | Maintenance (2026-12-13) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Own tree and linear evaluator** in tot | Trees (GBDT, forests), linear, logistic | XGBoost JSON [x1], LightGBM text [l1], or ONNX-ML `TreeEnsemble` [o1], parsed by tot | Yes, no new dependency beyond a JSON or protobuf parser | A tree walk per tree, no allocation; expected fastest for small models, #2 | Smallest: only tot's own code | Yes by construction: integer and float compares, sums in a fixed order, no SIMD dispatch | Best: linear contributions are exact (weight times value); trees get the path and exact TreeSHAP [t1], which tot would implement and test | Ours to keep; readers must follow upstream changes (XGBoost dropped its JSON schema file in 3.2 though the schema did not change [x1]) | Ours (MIT OR Apache-2.0) | Ours to maintain, fuzz and prove (parsers are fuzzed, AGENTS.md) |
| **`lightgbm3`** 1.0.11 (2026-09-08) [c1] | LightGBM trees | LightGBM text model | No: builds LightGBM's C++ from source (cmake, clang, libclang) | Native LightGBM predictor, #2 | Adds the LightGBM library, #2 | Training needs `deterministic=true` and even then varies by version, compiler and system [l1]; prediction from a saved model: #2 | LightGBM's `predict_contrib` gives TreeSHAP values [l1]; the crate exposes it as `PredictType::Contrib` [c1] | LightGBM's own text format, read by later versions | MIT (crate and LightGBM) | One maintainer; the older `lightgbm` crate is unmaintained (last 2021) |
| **`xgb`** 3.4.2 (2026-11-17) [c2] | XGBoost trees, linear booster | XGBoost JSON or UBJSON | No: downloads a prebuilt XGBoost shared library at build time and links it dynamically; needs libomp on macOS [c2] | Native XGBoost predictor, #2 | Small binary, plus a shared library to ship next to it | #2 | XGBoost's SHAP contributions; the crate exposes them as a `PredictOption` variant [c2] | Backward compatible for saved models [x1] | MIT crate, Apache-2.0 XGBoost | One maintainer; does not follow semver, pin exactly [c2]; `xgboost` 0.1.4 is from 2019 |
| **ONNX via `ort`** 2.0.0-rc.15 (2026-10-19) [c3] | Anything ONNX: trees (ONNX-ML), linear, MLPs, embeddings | `.onnx` from skl2onnx, onnxmltools, `torch.onnx` | No: wraps Microsoft's C++ ONNX Runtime (v1.31 in this release [c3]), downloaded at build or linked from a custom build [c4] | Optimized kernels and graph optimizations; the speed baseline, #2 | Large: the ONNX Runtime 1.32.0 release archive is 13 MB for linux-x64 and 39 MB for osx-arm64 [r1]; a reduced-operator or minimal build shrinks it [r2] | Not promised across CPUs: kernels are chosen per CPU, and SIMD differences are the main cause of cross-platform deviations [n1]; #2 should check | None built in: tot would read tree attributes from the graph itself, or compute attributions outside the runtime | ONNX opsets are versioned and old ones stay loadable; tree ops changed in `ai.onnx.ml` opset 5 (`TreeEnsemble`, old ops deprecated) [o1] | MIT OR Apache-2.0 crate, MIT ONNX Runtime | Active, but 2.0 is still a release candidate; Microsoft maintains ONNX Runtime |
| **ONNX via `tract`** 0.23.11 (2026-11-27) [c5] | MLPs, embeddings, linear; trees partly | `.onnx` or NNEF | Yes, no C dependency | Hand-rolled SIMD kernels for x86 and ARM [t2]; #2 | Moderate: pure Rust, grows with the operators compiled in; #2 | Kernels are picked per CPU [t2], so float results may differ in the last bits across CPUs; #2 should check | None built in; same as `ort` | As ONNX; NNEF is tract's own alternative [t2]. ONNX-ML support covers `LinearClassifier`, `LinearRegressor`, `Normalizer`, `CategoryMapper` and `TreeEnsembleClassifier`, but not `TreeEnsembleRegressor` or opset 5's `TreeEnsemble` [t3] | MIT OR Apache-2.0 | Active (Sonos), pushed 2026-12-13; also an `ort` backend (`ort-tract`) [c4] |
| **`candle`** 0.11.1 (2026-10-31) [c6] | MLPs, embeddings; no trees | safetensors weights, architecture written in Rust; or ONNX via `candle-onnx` | Yes on CPU (MKL and Accelerate optional) | #2; built for larger models | Moderate, #2 | As tract: runtime SIMD dispatch; #2 should check | Has autodiff, so gradient-based attributions are possible; no exact contributions | safetensors is simple and stable; the architecture lives in code | MIT OR Apache-2.0 | Active (Hugging Face); `candle-onnx` needs `protoc` at build time [c7] |
| **`burn`** 0.22.1 (2026-10-20) with `burn-onnx` [c8] | MLPs, embeddings; no trees | ONNX turned into Rust code at build time, plus a weights file [c8] | Yes (`burn-ndarray` on CPU) | #2 | #2; the model becomes compiled code | Depends on the backend; #2 | Has autodiff; no exact contributions | The ONNX file is the input; the generated code is ours to regenerate on upgrade | MIT OR Apache-2.0 | Active (Tracel); 0.23 in pre-release, breaking releases are common below 1.0 |
| **`linfa`** 0.9.0 (2026-11-23) [c9] / **`smartcore`** 0.9.0 (2026-12-12) [c10] | Linear, logistic, single trees, forests (smartcore); no gradient boosting | The crate's own serde form (feature-gated) | Yes | Plain Rust, #2 | Small | Likely, plain Rust math; #2 should check | Linear contributions are exact; single trees give the path | Tied to the crate's struct layout, which may change in any 0.x release | `linfa` MIT OR Apache-2.0; `smartcore` Apache-2.0 only | Both released in the last month; small teams |

Not in the table: `leaves` (0.5.0, 2020), `treelite` (0.1.3, 2021) and `wonnx` (0.5.1, 2023)
have had no release in years [c11]. `gbdt` (0.1.3, 2024) trains and predicts trees in pure Rust
but is quiet. `perpetual` (2.5.0, Apache-2.0) and `forust-ml` (0.8.1, Apache-2.0) train gradient-
boosted trees in Rust [c11]; they matter for how a model is trained, not for how tot runs a model.

## How a model is trained and shipped

- **Trees, own evaluator.** Train wherever is convenient (LightGBM or XGBoost in Python, or
  `perpetual` in Rust), save the native file, ship it beside the binary. tot reads it at start-up.
  Private weights stay a private file; the open code never changes.
- **Native bindings.** The same files, but the build needs a C++ toolchain
  (`lightgbm3`) or a downloaded shared library (`xgb`), and so does every platform it ships to.
- **ONNX.** Train in any framework, convert (skl2onnx, onnxmltools, `torch.onnx`), check the
  converted model against the original's predictions, ship the `.onnx`. One format for trees,
  linear models and nets, at the cost of a conversion step that can change a decision near a
  threshold if a conversion narrows precision. ONNX-ML stores tree thresholds as `float` unless
  the tensor-typed attributes are used [o1], so a model trained with `double` thresholds needs a
  check.
- **Rust-native nets (`candle`, `burn`).** Train in Rust or export from PyTorch. With `candle` the
  architecture is Rust code and only the weights ship; with `burn-onnx` the model becomes generated
  Rust in the loading crate, which publishes the architecture with the open code (the weights
  stay a separate file).
- **`linfa` or `smartcore`.** Train and serialize in Rust; the file is only readable by the same
  crate version, so an upgrade means retraining or a migration.

## A shortlist for #2

To keep #2 small, three candidates cover the space; this is a proposal for what to measure, not
the decision #3 makes:

1. **An own tree and linear evaluator** reading XGBoost JSON or LightGBM text: pure Rust, the
   strongest case for the same answer everywhere and for exact explanations.
2. **`tract`** on an ONNX model of the same problem (an MLP, and `TreeEnsembleClassifier`): the
   pure-Rust way to run small nets, and how far ONNX-ML trees get without C++.
3. **`ort`** on the same `.onnx`: the speed and operator-coverage baseline the other two are
   judged against, and a measure of what the C++ dependency costs in size and build.

`candle` is the alternative to `tract` if #2 finds tract's small-model overhead too high.

## Open questions for the owner (answered)

Answered by the owner on 2026-12-15; the answers are in
[the ADR](../decisions/0001-model-format.md#decision). The questions stay as asked.

- Does "CPU inference in Rust" rule out a C++ engine behind a Rust API (`ort`, `lightgbm3`,
  `xgb`), or only Python?
- Must the same answer hold bit for bit across x86 and ARM, or within a tolerance that never moves
  a decision across its threshold?
- Which model families come first: trees and linear only, or small nets too? Trees alone make the
  own evaluator enough; nets bring in a runtime.
- May tot train in Python, or does tot also own a Rust training path? (Per #33, tot trains the
  secret classifier, not its consumers.)
- One format for everything (ONNX) or a native format per family (XGBoost JSON, LightGBM text,
  safetensors)?
- Is a build-time download (`ort`, `xgb`) acceptable for Bazel and grotz, which want hermetic
  builds?

## Sources

All read on 2026-12-13.

- [c1] `lightgbm3` on crates.io and its README: <https://crates.io/crates/lightgbm3>,
  <https://github.com/Mottl/lightgbm3-rs>
- [c2] `xgb` on crates.io and its README: <https://crates.io/crates/xgb>,
  <https://github.com/marcomq/rust-xgboost>
- [c3] `ort` on crates.io and its README (ONNX Runtime badge v1.31.0):
  <https://crates.io/crates/ort>, <https://github.com/pykeio/ort>
- [c4] `ort` guide, linking and alternative backends:
  <https://ort.pyke.io/setup/linking>, <https://ort.pyke.io/backends>
- [c5] `tract-onnx` on crates.io: <https://crates.io/crates/tract-onnx>
- [c6] `candle-core` on crates.io: <https://crates.io/crates/candle-core>
- [c7] `candle-onnx` README: <https://github.com/huggingface/candle/tree/main/candle-onnx>
- [c8] `burn` on crates.io and the `burn-onnx` README: <https://crates.io/crates/burn>,
  <https://github.com/tracel-ai/burn-onnx>
- [c9] `linfa` on crates.io: <https://crates.io/crates/linfa>
- [c10] `smartcore` on crates.io: <https://crates.io/crates/smartcore>
- [c11] crates.io pages for `leaves`, `treelite`, `wonnx`, `gbdt`, `perpetual`, `forust-ml`:
  <https://crates.io/crates/leaves>, <https://crates.io/crates/treelite>,
  <https://crates.io/crates/wonnx>, <https://crates.io/crates/gbdt>,
  <https://crates.io/crates/perpetual>, <https://crates.io/crates/forust-ml>
- [l1] LightGBM parameters (`deterministic`, `predict_contrib`), LightGBM v4.7.0 released
  2026-07-18: <https://lightgbm.readthedocs.io/en/latest/Parameters.html>
- [x1] XGBoost, Introduction to Model IO (JSON, UBJSON default since 2.1, legacy binary removed in
  3.1, schema file removed in 3.2), XGBoost v3.4.2 released 2026-09-15:
  <https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html>
- [o1] ONNX-ML operator changelog (`TreeEnsemble` in `ai.onnx.ml` opset 5; the classifier and
  regressor deprecated), ONNX v1.23.2 released 2026-10-06:
  <https://github.com/onnx/onnx/blob/main/docs/Changelog-ml.md>
- [r1] ONNX Runtime v1.32.0 release assets, published 2026-11-13:
  <https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0>
- [r2] ONNX Runtime, build a custom package (reduced operators, minimal build):
  <https://onnxruntime.ai/docs/build/custom.html>
- [n1] A. Schlögl, N. Hofer, R. Böhme, "Causes and Effects of Unanticipated Numerical Deviations in Neural
  Network Inference Frameworks", NeurIPS 2023:
  <https://papers.neurips.cc/paper_files/paper/2023/hash/af076c3bdbf935b81d808e37c5ede463-Abstract-Conference.html>
- [t1] Lundberg, Erion, Lee, "Consistent Individualized Feature Attribution for Tree Ensembles"
  (TreeSHAP), 2018: <https://arxiv.org/abs/1802.03888>
- [t2] tract README (ONNX and NNEF, per-CPU SIMD kernels in `tract-linalg`):
  <https://github.com/sonos/tract>
- [t3] tract's ONNX-ML operators, `onnx/src/ops/ml` at main:
  <https://github.com/sonos/tract/tree/main/onnx/src/ops/ml>
