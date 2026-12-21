# Decision models from the owner's sessions

Status: concept plan, 2026-12-21. Nothing here is built. The owner's decisions are listed under
"Decided"; no question is open.

The owner wants models that make the decisions the owner makes today in sessions with a coding
assistant, and wants to hand most of those decisions to them over time. The training data is the
owner's own session logs. A decision counts as good when it was implemented.

The logs and every dataset built from them stay on the owner's machine. This document gives the
method and counts only.

## Decided

The owner's answers of 2026-12-21:

1. "Implemented" alone is not the target. More criteria for a good decision are proposed in
   section 2, and the owner picks the combined label.
2. One model plus a gate that answers or defers.
3. Everything lives in tot. tot's rule against language models changes, and tot gains text
   features, embeddings and retrieval (section 3).
4. Retrieval plus a small open model first; post-training with LoRA only if that falls short.
   Inference and the daily path stay in Rust. Training may use other tools until a Rust trainer
   exists.
5. The label for a good decision is the four grades of section 2. waaagh records the link from a
   decision to its work as it goes, with labels, relationships and a marker.
6. All five pipeline tools of section 6 start now, the LoRA and DPO trainer included, in parallel.
7. The model may answer alone at 90% agreement, measured over at least 200 held-out decisions split
   by time.
8. The owner-only list is the recommended one by default, and it is a configuration: each category
   is owner, shadow or delegated, so the owner can try delegating license, privacy and public
   wording.
9. A reversed decision: the later answer wins. The earlier one is labeled `reversed` and the pair
   is kept.
10. A pending decision has no label until it resolves.
11. Training and inference run on the GPU through Rust-native code, built on Rune's GPU crates,
    with tinkworks crates where those leave a gap (section 7).
12. The corpus is every project, with the repository as a feature.
13. The first live stage is shadow: the model predicts silently for the first 200 decisions, and
    suggestions are shown after that.

## How this was measured

Measured on 2026-12-21 on the owner's Mac, with four private Python scripts that stream the logs line
by line (`extract.py`, `build.py`, `lookup.py`, `analyze.py`; about 20 seconds for the extraction).
`lookup.py` asked GitHub for the state of 3,637 issues and pull requests through `gh api graphql`
and got 3,624. A second pass (`lookup2.py`, `criteria.py`) asked GitHub which pull requests closed the named issues
and what later cited those pull requests. The scripts and their outputs are private. Every number
below comes from these runs.

## 1. The corpus

| | Count |
|---|---|
| Top-level session files read | 1,065 (5.1 GB, 2.14 million lines) |
| Subagent files skipped (the owner doesn't speak in them) | 22,214 |
| Period | 2026-05-17 to 2026-12-21 |
| Turns the owner typed | 4,839 of 7,173 user turns (2,334 were sent by tools, schedules or other sessions) |
| Text the owner typed | 1.1 million characters |

Decisions found, 3,777 in all:

| Source | Count | Note |
|---|---|---|
| Multiple-choice questions | 2,313 questions in 1,884 calls, 212 sessions | the cleanest records: options, a recommendation, the answer |
| Plain questions with a reply | 1,258 | the assistant's turn ended in a question; 313 replies were a short yes, no or option |
| Corrections | 174 | the owner's turn opens with a correction; 71 follow an interrupt |
| Refused tool calls | 25 | |
| Plan approvals | 7 | |

The multiple-choice questions grow by month: 125 in July, 284 in August, 152 in September, 377 in
October, 548 in November, 819 in December so far. 1,433 have three options, 591 two, 288 four. 93
allow several answers.

How the owner answers a multiple-choice question:

| Answer | Count | Share |
|---|---|---|
| One listed option | 2,057 | 88.9% |
| Own text in place of an option | 149 | 6.4% |
| Several options (multi-select) | 70 | 3.0% |
| Not answered (refused or interrupted) | 22 | 1.0% |
| A message instead of an answer | 8 | 0.3% |
| An option plus a note | 7 | 0.3% |

**How often the owner takes the recommended option.** 1,776 questions (76.8%) mark one option as
recommended; it is listed first in 1,772 of them. Of the 1,755 that are single-select and answered,
the owner took the recommended option in 1,246: **71.0%**. Counting only answers that were a listed
option, 1,246 of 1,632: 76.3%. Where no option is recommended, the owner took the first option in 266
of 423 (62.9%). By month the rate stays between 67% and 75%; in the last fifth of the data (from
2026-12-13) it is 67.0%.

Clusters by kind. A keyword rule on the question and its short header sorts each question into one
kind, first match wins. It is a rough first cut, and a hand-labeled sample has to check it.

| Kind | Questions | Took the recommended option |
|---|---|---|
| Merge, close, delete, apply | 483 | 75.5% of 368 |
| Approach and design | 338 | 69.1% of 243 |
| Release and versions | 296 | 71.5% of 253 |
| Order and priority | 287 | 65.5% of 220 |
| Tests and verification | 239 | 74.6% of 169 |
| Scope | 227 | 65.6% of 128 |
| Agents and process | 156 | 72.7% of 128 |
| Privacy, license, security | 123 | 72.1% of 104 |
| Money and budgets | 78 | 60.3% of 68 |
| Naming and wording | 50 | 79.5% of 44 |
| Other | 36 | 70.0% of 30 |

A second keyword rule flags questions that touch a release, money, a license, privacy, visibility or
deletion: 616 of 2,313 (26.6%). On those the owner follows the recommendation less often (61.6% in
the held-out part, against 67.0% overall).

What asking costs today: the owner answers in a median of 99 seconds, but 501 of 1,881 calls (26.6%)
waited more than 10 minutes and 158 more than an hour. That waiting is what delegation would save.

The labeled seed, the triage state file, has 272 lines with about 70 recorded answers and 3 marked
as reversed. It is the check set for the extraction: every answer in it must be found.

## 2. What makes a decision good

The owner's rule: good means implemented. Measured two ways.

**Strict link.** 1,143 questions name an issue or pull request. A decision is implemented when that
item was merged, or closed as completed, after the answer.

| Outcome of the 1,139 answered | Count |
|---|---|
| Implemented (the named item merged or completed after the answer) | 633 (55.6%) |
| A later pull request from the same session merged, the named item not yet | 291 |
| Pending (the named item is open) | 98 |
| Dropped (closed as not planned, or closed unmerged) | 27 |
| No link found | 90 |

Of the decisions whose named item is resolved, 633 of 660 were implemented: 95.9%. The median time
from answer to merge or close is 3.7 hours; a tenth take more than 200 hours.

**Loose link.** Counting any pull request that the same session opened after the answer and that
merged, 1,730 of 2,291 answered questions are implemented (75.5%); of those older than 14 days, 1,246
of 1,577 (79.0%). This over-counts: a later pull request can be about something else.

Three findings shape the plan:

- **The label hardly varies.** Almost every resolved decision was implemented. "Implemented or not"
  can't teach a model which option to choose. It works as a filter: train on what the owner chose,
  and drop or down-weight the choices that were dropped or reversed.
- **Taking the recommendation doesn't change the outcome.** 75.1% implemented when the owner took the
  recommended option (936 of 1,246), 74.3% when not (378 of 509).
- **The link checks that work followed, not that it matches the chosen option.** An answer of
  "leave it as it is" is implemented by closing the item as not planned, so the rule must read the
  chosen option. This needs a hand-checked sample.

### More criteria for a good decision

Each was counted on 2026-12-21. "Linked" means the 425 decisions whose named item has a merged pull
request that GitHub records as implementing it (the item itself, or the pull request that closed it).
That is 37% of the 1,139 decisions that name an item; the link is the main limit on all of these.

| Rank | Criterion | Count today | Varies | Can be checked |
|---|---|---|---|---|
| 1 | A later issue that reads as a bug cites the implementing pull request within 30 days | 69 of 425 (16.2%) | well | well: GitHub records the citation; the "bug" reading is a label or a title word |
| 2 | A follow-up fix cites it within 14 days | 135 of 425 (31.8%) | most | partly: a title word decides "fix", and a citation can be unrelated |
| 3 | The owner corrects the assistant before the next question in the session | 115 of 2,291 (5.0%) | little | well, and it needs no link, so it covers every decision |
| 4 | The default branch went red and the report cites it, within 30 days | 12 of 425 (2.8%) | little | very well; the most serious sign |
| 5 | The item is asked about again within 30 days | 330 of 1,139 (29.0%) | well | weakly: most are the next step of the same work, not a reversal |
| 6 | Time from answer to merge | 328 of 425 within 24 hours, 36 over 7 days | well | very well, but it measures the size of the work more than the decision |
| 7 | Agrees with the next decision on the same set of options | 108 of 116 (93.1%); only 211 decisions repeat a set | little | well, on 9% of decisions |
| 8 | The owner later states it as a standing rule | 126 of 4,839 owner turns use rule words | unknown | not yet: nothing links a rule to its decision |
| 9 | The implementing pull request is reverted within 30 days | 0 of 425 | none | very well |
| 10 | The same question asked again gets another answer | 3 of 92 | none | well |

Taken together: 157 of the 425 linked decisions (36.9%) had some trouble after the merge. 72 had a
hard sign (a bug issue or a red default branch), 81 counting an owner correction; 85 had only a
follow-up fix. Trouble is as common when the owner took the recommended option (81 of 230) as when
not (35 of 90).

**The label, decided by the owner**: four grades with a weight for training.

- `clean` (weight 1): implemented, with no hard sign in 30 days, no follow-up fix in 14, no
  correction, not reversed. 264 of 425 today.
- `rough` (weight 0.5): implemented with only a follow-up fix. 80 of 425 today; the fix signal is the
  noisiest, so it lowers the weight and doesn't make the decision bad.
- `bad` (weight 0, and a negative example for the gate): a hard sign or a correction after
  implementing (81 of 425 today), dropped (27 named items), or reversed.
- No label: pending, or no link found.

Time to merge, repeated questions and standing rules are reported but stay out of the label: the
first measures size, the second is mostly staged work, the third can't be linked yet.

**Recording the link as the work happens.** Today the link is inferred afterwards and exists for 37%
of the decisions that name an item. The owner decided that waaagh, whose lanes, orchestrator and
triage do the work, records it:

- a label on each issue and pull request that implements an owner decision;
- native relationships from the decision's issue to the work: sub-issue, blocked-by, and a closing
  reference from the pull request;
- one machine-readable line in the pull request body and in issue comments, `Decision: <id>`, with
  the id waaagh's decision records already use;
- a follow-up fix or a revert names the pull request it fixes, in a line the labeler can read.

The labeler reads these first and falls back to inference for older decisions. The share of
decisions with a recorded link is a number in every report.

**Reversed decisions** (decided: the later answer wins). Measured signs: 92 questions were asked again with the same text, and the
answer changed in 3; 261 of 1,385 named items (18.8%) were decided in more than one call; 47
questions or answers (2.1%) use words like "reverse" or "undo". The rule: when a later decision
on the same item gives a different answer, the earlier one gets the label `reversed`, isn't used as
a good example, and the later answer is the label. The pair is kept, because "what the owner changed
their mind about" is the best training signal for when to defer.

**Pending decisions** (decided). A decision with an open item has no label and is left out of
training and scoring until it resolves. After 30 days open it counts as `stale`, reported on its own,
neither good nor bad.

## 3. One model or several

The target tried: will the owner take the recommended option. 1,755 questions sorted by time, the
first 1,404 to train, the last 351 (from 2026-12-13) held out.

| Model | Agreement | AUC |
|---|---|---|
| Always take the recommended option (baseline) | 67.0% | |
| General, linear, record features | 67.8% | 0.59 |
| General, trees, record features | 66.1% | 0.52 |
| General, linear, word counts of the question and options | 66.7% | 0.56 |
| Nearest 7 past questions by word overlap | 67.2% | 0.57 |
| General, linear, words plus record features | 67.5% | 0.60 |
| One linear model per kind (8 kinds had enough data) | 61.0% | 0.49 |

Record features were the kind, the number of options, position in the call, lengths, the hour, the
repository, the owner-only flag and the running rate of past answers. Over every single-select
question, "take the recommended option, else the first" agrees with the owner on 289 of 441 held-out
questions (65.5%); 9.5% of held-out answers are the owner's own text, which no option-picker can match.

What this says:

- **No model beats the baseline.** The best gains 0.8 points on 351 questions, which is noise.
- **Per-kind models are worse** than one general model. The largest kind has 304 training questions
  and the smallest 27. Several models aren't supported by the data yet.
- **Past questions rarely repeat.** The nearest past question has a median word similarity of 0.18,
  and under 1% are above 0.5. Retrieval by word overlap finds little; meaning-based retrieval isn't
  tested yet.
- **Confidence doesn't separate yet.** At a confidence of 0.85 or more, the best model covers 8% of
  questions and agrees on 82% of them (28 questions). That is too few and too low to answer alone.

The owner departs from the recommendation for reasons that are in the content and the session's
context, not in the shape of the question. A model has to read the question to do better.

**Verdict: one general model, with a gate in front of it.** Not per-kind models, and not a router
with specialists yet. The kind is a feature and a reporting slice. Split out a specialist only when
a kind has at least 500 labeled decisions and its own model beats the general one on held-out data.

### Everything in tot: what changes

The owner decided that the gate and the chooser both live in tot. The gate fits tot as it is: record
features, a linear or tree model, a calibrated threshold, the eval and the CI gate. The chooser does
not, so tot changes. A decision record (`docs/decisions/0002`) comes first, and these follow it:

| Where | Today | After |
|---|---|---|
| `README.md`, first line | "No LLMs" | small models that decide; a language model may read the input, and only picks among given options or scores them |
| `AGENTS.md`, "Never an LLM; never generates text or acts" | no language model at all | a small open language model is allowed to choose or score. tot still never writes free text as an answer and never acts |
| `AGENTS.md`, "Every decision is explainable: features, score, threshold" | per-feature contributions | unchanged for linear and tree models; a retrieval decision also shows the past decisions it used and their similarity |
| `AGENTS.md`, "CPU inference in Rust, no Python" | holds | holds for inference and the daily path. Training may use other tools until a Rust trainer exists, as `tools/export` already does for tree models |
| `AGENTS.md`, "same input, same answer everywhere" | bit-identical on x86 and ARM | kept for linear and tree models. For embeddings and language models the rule becomes: same answer on one machine and build, and the eval reports any difference between CPUs |
| `AGENTS.md`, "No secret or real user data in datasets" | holds | holds. The real decisions stay outside the repository; the committed example is synthetic, text included |
| `docs/features.md` | string and record features | adds text features: a tokenizer, an embedding model named by its hash, and a version id that covers both |
| `docs/datasets.md` | `input` string or `record` | adds a text field with options, and says which datasets may never be committed |
| `docs/model-format.md` | trees and linear in tot's JSON | adds a model kind that points at weights in safetensors and at a retrieval index, both by hash |
| `docs/explanations.md` | contributions per feature | adds the retrieval explanation |
| `docs/evals.md` | metrics per model | adds the time split, coverage at a confidence, and agreement apart from the baseline |
| New crate | | retrieval: embed, index, search, with property tests and fuzzed loaders |
| Dependencies | no model runtime | candle or burn, chosen by measurement, under the existing rules: one version of every crate, TLS on `ring` |

The models tot already ships don't change: they stay linear or tree models with exact explanations.
A caller that needs "no language model" asks for a model kind, and tot refuses any other.

## 4. Delegation stages

| Stage | What the model does | Enter when |
|---|---|---|
| 0. Shadow | Predicts silently; a local log holds its answer beside the owner's | the eval exists |
| 1. Suggest only | Shows its suggestion and confidence with the question; the owner still answers | shadow agreement is above the baseline on 200 or more decisions |
| 2. Answer at high confidence | Answers when above the threshold, defers otherwise; every answer goes to an audit log the owner can undo from | agreement of 90% or more in the confident band, on 200 or more held-out decisions, split by time (the owner's bar) |
| 3. Wider | Lower threshold, more kinds | each kind passes stage 2's test on its own |

Shadow comes first because a visible suggestion changes what the owner picks, which would spoil the
measurement.

Decisions that stay with the owner by default, whatever the confidence: irreversible ones, anything
outward-facing, money, privacy or license, and first releases. The keyword flag marks 26.6% of
questions this way today. The list is a rule set, checked before the model runs, that the model
can't override.

The owner decided the list is a configuration. Each category has one of three settings: `owner` (the
model never answers), `shadow` (the model predicts silently and the log holds its answer beside the
owner's) or `delegated` (the model may answer at the bar). Every change of a setting and every answer
given under `delegated` goes to the audit log. The default is `owner` for all five. The owner wants
to try license, privacy and public wording: those move to `shadow` first, and to `delegated` only
when that category alone passes the bar.

Where things stand against these bars: today's best is 82% agreement on 8% of questions. Stage 2 is
not reachable with the current features. Stage 0 and the baseline are.

Every stage reports agreement on held-out decisions split by time, by kind, with coverage, and with
the owner-only kinds shown separately. A model that falls under its bar goes back a stage.

## 5. A language model trained on the owner's work

The owner also asks whether to train a language model on their own work and decisions, from scratch
or by post-training a small open model, all written and run in Rust.

The data: 1.1 million characters typed by the owner, about 1.4 million characters of question and
option text, 3,777 decisions, and 3,742 pairs of a chosen option against a rejected one. The
hardware: an Apple-silicon Mac (M3 Max, 16 cores, 128 GB of unified memory).

| Option | Data needed against data held | Cost | On this Mac | Quality to expect | Fit with the decision models |
|---|---|---|---|---|---|
| Train from scratch | Orders of magnitude more text than the 1.1 million characters held | Very high | Not feasible for a useful model | A model that can't read a question | None |
| Post-train a small open model (LoRA or QLoRA; or preference training such as DPO) | Thousands of examples; 3,777 decisions and 3,742 pairs are at the low end | A training run plus the eval work; not measured | Expected to be feasible for a small model in 128 GB of unified memory; not measured | Unknown until measured; with this little data it can overfit and copy the recommendation | Becomes the chooser, behind the gate |
| Retrieval plus a small model, no training | Works from the first example; each new decision helps at once | Low: an index and a prompt | Feasible | Unknown until measured; today's word-overlap retrieval found little | Becomes the chooser, behind the gate; easy to audit, since it shows the past decisions it used |
| Small tot models only | Enough for a gate | Lowest | Trivial | Measured above: equal to the baseline | The gate, not the chooser |

Two cautions on preference training. The implemented-or-not label is 96% positive, so it gives DPO
almost no pairs; the usable pairs are the chosen option against the rejected ones. And 71% of those
pairs say "the recommended option wins", so a model can score well by learning only that. The eval
must report agreement on the questions where the owner did not take the recommendation.

**Running it all in Rust.** From the projects' documentation, not measured here:

- Inference exists. candle runs open models on Apple silicon, quantized ones included; mistral.rs
  builds a server on it and loads LoRA adapters; burn runs models on several backends and imports
  ONNX. The tokenizer and weight-file libraries that most models use are written in Rust.
- Training is partial. Both candle and burn have automatic differentiation and optimizers, and burn
  has a training loop, so a LoRA trainer can be written. What is missing is what the Python tools
  give ready-made: a maintained LoRA or QLoRA trainer for current models, 4-bit training, a DPO
  trainer, chat-template and data handling, and eval tooling. Apple's MLX does LoRA on this hardware
  but is not Rust.
- So "inference in Rust" is ready to try, and "training in Rust" means writing a trainer first.

**Decided.** Not from scratch. Retrieval plus a small open model comes first, run in Rust inside
tot, behind the gate, and measured against the baseline on the same time split. Post-training comes
only if retrieval falls short and the dataset has grown: LoRA first, preference training after.
Training may use other tools until a Rust trainer exists. The weights and the data stay on the
owner's machine.

## 6. A research and training pipeline in Rust

The owner's direction: while building this model and the others, consider tinkworks tools that make
research and training possible in Rust from end to end, building what is missing but using what
exists. This covers the decision model and the others tot plans: culprit ranking, the idle model,
alert noise, lane model choice, the release notes check, reviewer ranking, hidden dependencies,
issue readiness and release timing (#112 to #120), and test selection and flaky-or-real before them.

The maturity notes below come from the projects' documentation and from tot's own
`docs/research/model-formats.md`. None was measured for this plan; the first step is to run each
one on the decision dataset.

| Stage | Crates that exist | Maturity | Gap | Do |
|---|---|---|---|---|
| Data loading and transforms | `arrow`, `parquet`, `csv`, `serde_json`, `polars` | mature | none for this size of data | use |
| Dataframes | `polars`, `datafusion` | mature; both change their APIs often | none | use `polars`; `datafusion` only if SQL is wanted |
| Arrays and numerics | `ndarray`, `nalgebra`, `faer` | mature | no single standard, each library converts | use `ndarray` |
| Tokenizers | `tokenizers` | mature; the reference implementation is Rust | none | use |
| Embeddings | `candle` (text encoders in its examples), `burn`, `ort` and `fastembed` (wrap C++) | `candle` and `burn` active, below 1.0 | no small library that pins a model by hash and says how results differ across CPUs | use `candle`; build the pinning in tot |
| Vector search | `hnsw_rs`, `instant-distance` (pure Rust); `usearch` (C++ with bindings); `lance` | usable | at a few thousand decisions an exact scan is enough; no index is needed yet | exact search in tot first; an index when a measured exact scan is too slow |
| Classic training: linear, trees, boosted trees | `linfa`, `smartcore`; `gbdt`, `perpetual`; `xgboost` and `lightgbm` bindings (C++) | `linfa` and `smartcore` usable, below 1.0; pure-Rust boosting less proven than XGBoost | tot trains in Python today and exports; no Rust trainer writes tot's format | build: `tot train` on `linfa` and a Rust booster, with parity tests against the Python export |
| Neural training, LoRA, DPO | `candle` and `burn`: automatic differentiation, optimizers; `burn` has a training loop | active, below 1.0 | no maintained LoRA or QLoRA trainer for current models, no 4-bit training, no DPO trainer, no chat-template handling | build a trainer; contribute the adapter layers upstream where the project takes them |
| Evaluation and calibration | tot's `eval` and `gate`; `linfa` metrics | tot's is in use | calibration (reliability table, isotonic or Platt), coverage at a confidence, time splits | build in tot |
| Experiment tracking | none native to Rust; clients for MLflow exist | thin | a local, append-only record of each run: dataset version, parameters, code revision, metrics, model hash | build, small |
| Dataset versioning | tot's manifest and version id; `lance`, `delta-rs`, `iceberg-rust` for tables | tot's is in use | private datasets outside the repository need the same version id and a check that they never get committed | extend tot's |
| Model registry and serving | tot's model files, `tot-attest`, `safetensors`; `axum`; `mistral.rs` for language models | in use, or mature | a registry entry for weights too large to commit: hash, dataset version, eval report | extend tot's; no server until something needs one |
| Notebook-like exploration | `evcxr` (a Jupyter kernel and REPL), `polars`, `plotters`, `charming` | usable; compile time makes each cell slow | fast turnaround and charts | use; don't build. Reports from the run tracker cover most of the need |

**Tools worth building**, in the order that makes this decision model the first user of each. Names
are working names for the owner to change.

| Order | Tool | Scope | First user |
|---|---|---|---|
| 1 | `tot train` | train linear and tree models in Rust, straight into tot's format, with parity tests | the answer-or-defer gate |
| 2 | calibration and time-split eval in `tot eval` | reliability, coverage at a confidence, split by time | the gate's threshold |
| 3 | `runz`, a run tracker | a local append-only log of runs, and a command that compares two | every eval of the decision models |
| 4 | `tot-retrieve` | pinned embedding model, exact search, the retrieval explanation | the chooser |
| 5 | `lorz`, a LoRA and DPO trainer | adapters for a small open model, trained and merged in Rust, on the GPU layer of section 7 | the chooser, only if retrieval falls short |

The owner decided to start all five now, the trainer in parallel with the rest. Where each lives:

- In tot: `tot train`, the eval work and `tot-retrieve`. They read and write tot's formats.
- Own repositories: `runz` and `lorz`. Neither is about decision models: any tinkworks repository
  that trains or measures can use the tracker, and the trainer is a large piece with its own
  dependencies and release cycle. The owner creates the repositories.

The trainer is the largest piece. Until it trains its first adapter, training outside Rust is allowed.

Everything else is used as it is. A fix that a crate needs goes upstream first.

## 7. Training and inference on the GPU, in Rust

The owner's direction: the Rust pipeline leans on Rune's GPU crates and makes its own where there
are gaps, so that training and inference use the GPU fully from Rust-native code.

Rune is the UI framework some tinkworks apps are built with. Its crates were read on 2026-12-21 at
revision `85ff08c` (their manifests and module documentation; nothing was built or run).

### What Rune has

| Crate | What it offers | Use for models |
|---|---|---|
| `rune-gpu` | Its own GPU backends with no `wgpu`, `wgpu-hal` or `naga`: Metal on macOS and iOS, DX12, Vulkan, WebGPU on the web, and a no-GPU backend for tests. Adapter selection, limits, features, memory policy, device-loss handling. Compute pipelines with indirect dispatch and a saved pipeline cache (shown by `examples/gpu-compute`). A device can be made without a window. | Yes: the device, buffers, compute pipelines and Metal path that kernels run on |
| `rune-wgsl` | A WGSL parser, validator and struct layouter with no dependencies and no `unsafe`, translating to MSL, HLSL and SPIR-V at run time | Yes: kernels are written once in WGSL and compiled for each backend |
| `rune-wgsl-gpu` | Installs `rune-wgsl` into `rune-gpu` for callers that compile their own shaders, standalone compute included | Yes: the entry point for a compute-only user |
| `rune-vk-ffi` | Minimal Vulkan bindings for Linux and Android | Indirectly, under `rune-gpu` on Linux |
| `rune-objc` | Objective-C and Metal bindings | Indirectly, under `rune-gpu` on the Mac |
| `rune-alloc`, `rune-libm` | Containers and hashing with no dependencies; maths without the platform's libm | Small helpers; the second gives the same maths on every CPU |
| `rune-render-core`, `rune-render-fx`, `rune-fx`, `rune-present`, `rune-paint` | The UI renderer, effects and presentation | No: drawing, not numerics |

Rune has no tensors, no matrix or attention kernels, no automatic differentiation, no optimizer, no
quantization and no weight loading. It has the layer under all of those.

### What that means for candle and burn

Neither can run "on Rune's device" as it is. candle's devices are a fixed set (CPU, CUDA, Metal
through its own bindings), so it can't take another GPU layer. burn's GPU backend is built on `wgpu`,
which Rune removed; using it would put a second GPU stack beside Rune's. burn does let a backend be
written from outside, and its automatic differentiation and optimizers work over any backend.

### The plan, gap by gap

| Gap | Decision |
|---|---|
| Tensors on GPU buffers; kernels for matrix multiply, attention, normalization, softmax, embedding lookup | Build a tinkworks crate, working name `tenz`, on `rune-gpu` and `rune-wgsl`. Kernels in WGSL, each checked against a CPU reference |
| Automatic differentiation | Use burn's, by giving `tenz` a burn backend. Write our own only if burn can't build under the constraints below |
| Optimizer (AdamW) | Use burn's over the same backend |
| Quantization | Later. The Mac has 128 GB of unified memory, so a small model should fit unquantized; that is to be measured. When needed: 8-bit and 4-bit weights unpacked in the kernel, built in `tenz`; training over a 4-bit base, built in `lorz` |
| Loading safetensors | Use the `safetensors` crate; build the upload of a mapped file into GPU buffers in `tenz` |
| Metal on the owner's Mac | Use `rune-gpu`'s native Metal backend. Nothing to build; gaps found go to Rune |
| A compute-only build of `rune-gpu`, half-precision floats, large buffers, reading results back, timing queries | Ask Rune (below), and contribute where Rune takes it |
| A CPU path | Keep it. candle or burn on the CPU stays the reference that every GPU kernel is tested against, and tot's "CPU inference" rule holds: the GPU is a feature that is off by default |

Who uses it: `lorz` trains on `tenz` through burn's automatic differentiation. tot's embeddings
(`tot-retrieve`) and the chooser run on `tenz` behind a feature, with the CPU as fallback and
reference. GPU floats differ between machines, so the eval reports the difference between the GPU
and CPU answers, as section 3 says for embeddings.

### Asks to Rune, as text

Not filed. The owner decides whether and how they go upstream.

1. A documented way to use `rune-gpu` and `rune-wgsl-gpu` for compute alone, with no window and
   without the UI crates' default features.
2. Storage buffers large enough for model weights, and the limits reported per backend.
3. Half-precision floats in compute shaders on each backend, with the feature reported.
4. Reading a buffer back to the CPU as a public call.
5. Timing queries for compute passes, to measure kernels.
6. A statement of which parts of `rune-gpu`'s API are stable for outside users, since the crates
   are at version 0.0.1 and used by revision.

### Toolchain

Rune builds on Rust 1.99.1 and edition 2024. tot is on 1.99.1 too. The owner's rule is that
libraries others consume stay on 1.99, so `tenz`, `lorz` and `runz` are built and tested on 1.99.1
and use no newer feature. Two things follow:

- Every dependency must build on 1.99.1. burn, `safetensors` and `tokenizers` have to be checked
  first; one that needs a newer compiler is pinned to an older release or left out.
- Rune is used by revision, and one revision across tinkworks, so that two repositories never
  carry two copies of `rune-gpu`.

## Steps

1. Extraction: a tool that turns local session logs into decision records, checked against the seed.
2. waaagh records the link from a decision to its work.
3. Outcome labels: the four grades, with a hand-checked sample.
4. The dataset format: record and text fields in tot, the real data private, a synthetic example public.
5. The eval: split by time, against the baseline, by kind, with calibration and coverage.
6. `tot train` and the run tracker; the trainer starts in its own repository.
7. The first model: the gate, trained in Rust.
8. The owner-only rule set and its configuration.
9. Shadow, then suggest-only, with the agreement log.
10. The rule change in tot: the decision record and the documents in section 3.
11. Text features, embeddings and retrieval in tot.
12. The chooser: retrieval plus a small open model, measured.
13. Post-training with LoRA, only if the chooser falls short.
14. Answer at 90% agreement with an audit log.
15. The GPU layer: `tenz` on Rune's GPU crates, then `lorz` and tot's inference on it.

## Open questions

None. The owner answered every question on 2026-12-21; the answers are under "Decided".

## Limits of this measurement

- The kinds come from keywords, not from labels.
- The implemented label links by issue number or by session, and doesn't check the work against the
  chosen option.
- Some user turns sent by other sessions may be counted as the owner's; turns that open with a
  machine tag were removed.
- Plain questions and corrections were counted but not modeled.
- One time split, 351 held-out questions: differences under about 5 points are noise.
