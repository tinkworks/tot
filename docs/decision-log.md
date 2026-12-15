# Decision log: the record of one decision

Every moderation decision needs a record a person can read and appeal. `DecisionRecord`
(`tot_model::decision_log`) is that record: one model's answer to one input, versioned JSON,
kept with the action it justified (mek's rule: every action attributable, and as reversible
as possible — the record is what an appeal is argued from).

## What it carries, and what it never carries

| Field | Meaning |
| --- | --- |
| `version` | The record format's version (1). Any other version is refused. |
| `input_id` | The input's id — a request id, a content hash — supplied by the caller. Never the input's content. |
| `model` | The model's id (`sha256:...` for a loaded tot-format model). |
| `model_version` | The model's version as the caller names it (a release name, a feature-set tag such as `tot-string-features-v2`). |
| `score` | The raw margin the decision summed to. |
| `threshold` | The threshold the score was compared with. |
| `positive` | The verdict: `score >= threshold`. Checked against the two numbers, never taken on trust. |
| `features` | The named features the decision read, with their values. |
| `drivers` | The features that drove it, most first, bounded by the caller's `ExplainConfig`: a contribution per feature for a linear model, a split count per feature for trees ([explanations.md](explanations.md#drivers)). |

Nothing else is recorded: not the candidate, not its surrounding text, not a name or path
from its context — only the caller's id for the input and the numbers the decision was made
from. Keeping the record still has to be the caller's choice: a feature value can itself be
sensitive, and where records are stored is not this type's decision. What the record does
guarantee is that the list above is all there is.

`DecisionRecord::from_decision` makes one from a [`Decision`]
([explanations.md](explanations.md)), resolving driver indices through the caller's feature
names; `to_json` writes it (sorted keys, trailing newline, the same bytes everywhere, as a
report file does) and `parse` reads it back. Both directions refuse: an empty id, model or
version; a number that is not finite; a driver no name covers; a feature recorded twice; a
verdict that disagrees with the score and threshold; a version this tot does not read; and
any field the format does not define, so a record carrying somebody's content field is
refused outright rather than quietly stored.

## Example: a stranger's request, explained

A candidate on a request from a stranger is scored by the string features
([features.md](features.md)); the record kept for that request reads, to a person:

```
decision for req-123: positive (score 3 >= threshold 0)
model sha256:model (tot-string-features-v2)
drivers:
  name_secret_word: +2
  provider_prefix: +2
features: 54 recorded
```

That is `DecisionRecord::explain` verbatim for the record a unit test builds
(`decision_log::tests::a_strangers_request_explained`): the candidate's name called it a
secret and it carried a known key prefix, two points each against a bias of −1. The full
record also holds all 54 feature values, so the appeal can be checked feature by feature —
without the record holding the candidate itself.
