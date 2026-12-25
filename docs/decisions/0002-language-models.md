# 0002. A small language model may choose among given options

Status: decided by the owner on 2026-12-21, in [#141](https://github.com/tinkworks/tot/issues/141);
recorded by [#154](https://github.com/tinkworks/tot/issues/154). Nothing it allows is built yet.

## Context

The owner wants models that make the routine decisions they make today in sessions with a coding
assistant: pick one of the options a question offers, or defer to the owner. The plan is
[docs/decision-models.md](../decision-models.md).

Its [first measurement](../decision-models.md#3-one-model-or-several), on the owner's machine, held
out the 351 newest of 1,755 questions. Always taking the recommended option agreed with the owner on
67.0% of them. The best linear or tree model reached 67.8%, which is noise on 351 questions. The owner
departs from the recommendation for reasons in the content of the question, so a model has to read the
question to do better.

tot's rules forbade the models that can: "No LLMs", and "the same answer everywhere", which
embeddings and language models don't promise across CPUs. The choice was to change tot or to start a
new repository.

## Decision

The decision models live in tot, the chooser included, and tot's rules change:

| Rule | Before | Now |
| --- | --- | --- |
| Language models | None | A small open language model may read the input. It only picks among given options or scores them. |
| Python | CPU inference in Rust, no Python | The same for inference and the daily path. Training may use other tools until a Rust trainer exists. |
| Same input, same answer | Everywhere | Everywhere for linear and tree models. For embeddings and language models, on one machine and build, and the eval reports the differences between CPUs. |
| Explanations | Features, score, threshold | The same, and a decision made with retrieval also shows the past decisions it used and their similarity. |

Retrieval plus a small open model comes first. Training one further (LoRA) comes only if that falls
short.

## What it does not change

- tot never writes free text as an answer, and never acts.
- No secret or real user data enters a dataset, test or log here. The owner's session logs, the
  datasets built from them and the weights trained on them stay on the owner's machine. This
  repository gets code, a schema and synthetic examples, their text included.
- The models tot ships today stay linear or tree models, and those keep every rule they had: exact
  explanations, and the same bits on every platform.
- Hosted mek's anti-abuse weights and thresholds stay out of this repository.
- [Decision 0001](0001-model-format.md) stands: the format of linear and tree models, Rust only, no
  downloads from build.rs.

## "No language model" stays a guarantee

A caller that must not run a language model names the kinds it allows, and tot refuses any other:
`LoadedModel::require_kind` in the library, `--kind` in `tot score`
([model-format.md](../model-format.md#asking-for-a-kind)). The caller lists what it allows, not what
it forbids, so a kind added later is refused without a change on its side.

Today the loader reads only linear and tree models, so every caller has the guarantee. A new kind
needs a new format version, which older readers refuse, and its own name in `Kind`.

## Reasons

- **The measurement.** Neither record features nor word counts beat the baseline; what is left to try
  is a model that reads the question.
- **One home.** The gate that answers or defers is a linear or tree model on record features, which
  tot already has, along with the datasets, the eval and the CI gate the chooser needs.
- **Choosing is still deciding.** A model that picks from a given list has a fixed set of answers, so
  it can be scored, given a threshold and gated like the others. One that writes text can't.

## Left open

- The runtime. [decision-models.md](../decision-models.md#everything-in-tot-what-changes) names
  candle and burn, to be chosen by measurement.
- The model, and how small "small" is.
- The format of a model whose weights and retrieval index are separate files pinned by hash.

## Consequences

- Text features, embeddings and retrieval ([#155](https://github.com/tinkworks/tot/issues/155)) and
  then the chooser can start.
- The eval has to report differences between CPUs before a model that has them is gated.
- The [moderation research](../research/moderation-models.md#after-decision-0002) left out some models
  under the old rule. A note there says what changes.
