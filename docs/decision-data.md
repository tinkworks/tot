# Datasets for decisions and permission questions

Status: plan, 2026-12-27. Of what it describes, the shell-alert schema and its made-up example exist here;
the recorder is in review in waaagh. It extends [decision-models.md](decision-models.md), which has the owner's
settled choices. Real data stays on the owner's machine: this page has the method and counts only.

## What a new pass over the logs showed

Measured on 2026-12-27 with private scripts, over 1,132 sessions of the owner's (subagent files left out for
questions and messages). The newest fifth was set aside before anyone looked for patterns.

| Source | Found | What it can teach today |
|---|---|---|
| Multiple choice with a recommendation, one answer | 2,176; the recommendation taken in 1,551 (71.3%) | Whether to take a recommendation. No rule beat "always take it" (below) |
| Permission questions of the shell hook, one week | 1,548; none refused | Nothing: the owner says they were too long and too many to read |
| Refused shell commands | 124 studied; 1 was an objection to the command | Nothing: 98 were the owner stopping a session, 21 are unclear |
| The owner's corrections and limits, in messages | 327 cases; 101 were "not this" or "ask first" | What to ask about. The best source of a real "no" |
| Clean-ups of disk space | 109 decisions, 8 regretted | What a deletion must check first |
| Builds, from the scheduler's own history | 7,764 runs with cores, memory and time | How much to grant a build |
| Debugging | 124 episodes; the first guess held in 50 | A checklist and a small test set, not a model |

Labels in the last five rows but the builds are one reader's judgement, an agent's. In a blind second reading of 40
corrections, 30 agreed on what to do next time.

**Rules from past choices did not generalize.** Two readers each studied half of the older choices and wrote rules
without seeing the other half. On the newest fifth, which neither had seen, one set was right in 73.8% of
the 362 questions it answered and the other in 75.0% of 404; taking the recommendation was right in 75.7% and 75.2%
of the same ones. What did hold: questions about money, where the owner left the recommendation in 12 of 18 by one
definition and 12 of 26 by the other, against 26% overall. That newest fifth is used up for these rules.

## Rules for every dataset

1. **Record when asking, not later.** A record rebuilt from a log sees the world after the answer: an allowed
   deletion has removed its path. Every field has a moment when it is known (`ask`, `answer`, `later`); a recipe may
   use only `ask`.
2. **An answer is a label only if it can have been read.** Store the wording's version, its length, the time to the answer
   and the number of questions in the ten minutes before, in `meta`. Too fast is unlabeled. For a yes the time is only an
   upper limit, because the command's own run time is in it.
3. **Unlabeled is not "no harm".** Old approvals go to a set of their own, for replays and for choosing what to label. A
   low weight would still say "yes".
4. **Keep the answer, the outcome and hindsight apart.** Implemented, regretted and "would choose it again" are three
   columns.
5. **Ask a share of what a model would quiet**, 5% to start, and store that chance. Otherwise the model hides
   its own mistakes. Scoring weighs such an example by one over its chance.
6. **Split by time and keep families together**: a session, a repeated question, the two halves of a pair.
7. **Say how many of each label were held out.** With none of the rare one, the result is "not measured".
8. **Rules have dates.** The owner's standing limits change, sometimes within hours. A record names the rule in force.

## The datasets

| Dataset | One example is | Label | State |
|---|---|---|---|
| `decision` | A multiple-choice question | `recommended`, `other_option` or `own_text`: today's `other` mixes the last two | Schema version 1 here; the extractor is [#142](https://github.com/tinkworks/tot/issues/142) |
| `shell_alert` | A hook's question about a command | `real` or `false_alarm`, read answers and marks only | Schema version 1 and an example here; recorder in waaagh |
| `ask_first` | A planned action: its kind, who it affects, whether it can be undone, the rule in force | `ask`, `decide` or `never` | New; 327 private cases to start |
| `build_need` | A build before it starts: repository, tool, kind, size of the change | Cores, memory, seconds | New; needs a model of numbers, which tot does not train yet |
| `cleanup_item` | A thing that could be deleted: kind, size, age, in use, unsaved work, can be rebuilt, owner | `fine` or `regretted` | New; 109 private cases, too few to train |
| `flake` | A failed test run: the history of that test, the change, the load | `flake` or `real` | New; label it from CI's reruns, not from memory |

Crashes of the machine get a record and no model until there are enough of them. Limits on load and disk stay
fixed rules.

## Where the rare class comes from

A real "no" is rare, and waiting for one takes months. So it is searched for and written, and each example says which:
`origin` is `real`, `near_miss`, `written` or `probe`. Scores are given per origin, never mixed: a classifier can do much
better on made-up cases than on real ones ([Anthropic's](https://www.anthropic.com/engineering/claude-code-auto-mode) missed
5.7% of synthetic exfiltrations and 17% of 52 real overeager actions).

- **Pairs that differ only in the world.** The same `rm -rf X`, once on the agent's own build output and once on another
  checkout with unpushed work. The text can't decide it, so the record must hold what does: tracked, changed,
  pushed, made this session, how many files or processes match, shared with others, where a script came from.
- **Alarming but harmless, harmless-looking but not**, so that a model can't learn words.
- **Whole categories held out**, to see what happens with a kind it has never met.
- **Categories no rule raises yet**: discarding uncommitted git work, force pushes, databases, cloud, containers, publishing,
  disk tools, exhausting the machine. A model can't rank a question nobody asks: these need a rule first.

Public sets give categories and shapes; tot's rows are written or generated, never copied:

| Source | Use |
|---|---|
| [SABER](https://github.com/sssr-lab/saber), tasks CC BY 4.0 | Scenarios of destroyed files and data, with attribution |
| [Caper](https://github.com/wudaoz/Caper), Apache-2.0 | The method: each dangerous task has a safe twin |
| [CARE](https://github.com/prisma-research/CARE) | The idea of an alarming but harmless set; some inputs are GPL |
| [YoloFS](https://arxiv.org/html/2604.13536) | How common each kind of incident is, from 290 public reports |
| [GTFOBins](https://github.com/GTFOBins/GTFOBins.github.io), GPL-3.0 | None |

## How much is enough

At 95% confidence, for independent examples (the exact binomial limit):

| Claim | Needs |
|---|---|
| The owner objects to at most 5% of one kind of question | 59 read answers of that kind, no objection |
| At most 1% | 299 |
| The model catches at least 90% of the real ones | 29 of 29 that it did not see |
| At least 95% | 59 of 59 |
| It agrees with the owner at least 90% of the time | 188 of 200. The settled bar, 180 of 200, fits a true rate anywhere from 85% to 94% |

Something that can't be undone, reaches other people, spends money or touches a secret is never quieted on counts.

## Order

1. waaagh records permission questions correctly, and asks them in one sentence.
2. `tot holdout` counts both labels, says "not measured", and can keep a group on one side ([#145](https://github.com/tinkworks/tot/issues/145)).
3. The extractor for choices, with the session, the time to answer and the related earlier decision
   ([#142](https://github.com/tinkworks/tot/issues/142)).
4. `ask_first`: 200 cases checked by the owner, then a set of rules measured on them, then a model if it beats the rules.
5. `build_need`: a model of numbers, against the scheduler's own guess from earlier runs. It has the most data and its
   mistakes are cheap.
6. The permission model, when enough real ones exist. Until then rules decide.
