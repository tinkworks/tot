# The check policy

Issue #21. Check inputs more closely the lower the sender's access, as far as it is affordable.
[`tot_model::policy`](../crates/tot-model/src/policy.rs) maps a trust level and a cost budget to the
checks (models) that run, and says why for every check. `tot plan` prints it.

## What it is, and is not

tot advises how much checking something needs. It does not decide anyone's trust: the level is an
input, set by people (mek's ladder is moved by people above both levels, never by a model). The
policy has no output that changes a level, and no way to lower a required check: a budget too
small for the required checks runs them anyway and says it is over budget.

Reports from people who are not vouched, and which of them a maintainer sees, are a separate
decision that this does not make.

## The policy

A JSON file ([`models/policy.example.json`](../models/policy.example.json) is one): a `version` (1) and a
list of `checks`. A check has:

| Field | Meaning |
| --- | --- |
| `name` | ASCII letters, digits, `-`, `_`, `.`; at most 64 bytes; unique |
| `cost_ns` | what one run costs, in nanoseconds, from a measured row of [benchmarks.md](benchmarks.md#what-a-check-costs); at most 2^40 |
| `applies_through` | the highest level it runs for; every lower level runs it too |
| `required_through` | optional: the highest level it is required for; at most `applies_through` |

The levels, lowest first: `stranger`, `vetted`, `contributor`, `collaborator`, `maintainer`, `owner`.
A file with an unknown field, level or version, too many checks (256), a repeated name or a cost over
the limit is refused with its reason; no input panics the reader (property tests, and the
`policy_parse` fuzz target).

## The rules

`plan(level, budget_ns)` takes the checks in this order: the highest `applies_through` first, then
the cheapest, then as the policy lists them. For each:

1. above `applies_through` for this level: skipped, and the plan says where it stops;
2. required at this level: runs and is charged, whatever the budget;
3. otherwise it runs if its cost fits what is left of the budget; the first that does not fit is
   skipped with all the optional checks after it.

The answer depends on the policy, the level and the budget only, and all sums are checked
(`saturating`/`checked`), so the same input gives the same plan everywhere.

What the property tests hold for every generated policy, level and budget:

- **Less trust never means fewer checks.** The checks run for a level are all run for every level
  below it, at the same budget. The order is what makes it true: every check that applies to a
  higher level is taken before any that applies only below it, so a lower level's plan is the
  higher one's plus more.
- **A bigger budget never drops a check.**
- **A budget never skips a required check, and the plan says so.** `Plan::over_budget` is true exactly
  when the checks run cost more than the budget, and `explain` ends with "over budget by N ns".
  Optional checks never cause it by themselves. A required check that comes after optional ones in
  the order is paid after them, so a plan can be over budget although the required checks alone
  would have fit: reserving their cost first would let a lower level's reserve push out a check a
  higher level runs.
- Every check appears once with a reason, and the same input gives the same plan.

## Example runs

`models/policy.example.json`: `secret` (the shipped classifier, cost measured at
[K2](benchmarks.md#what-a-check-costs)) required through `contributor`, and two placeholders for
models that do not exist yet. The placeholder costs are made up for the example; no policy uses
them. Budget 50,000 ns:

```text
$ tot plan models/policy.example.json --level stranger --budget-ns 50000
level stranger, budget 50000 ns, 107284 ns spent
run secret (7284 ns): required at this level
run moderation-placeholder (40000 ns): fits the budget, 47284 ns spent with it
run trust-score-placeholder (60000 ns): required at this level
over budget by 57284 ns: the required checks alone cost 67284 ns, more than the budget; they run anyway

$ tot plan models/policy.example.json --level vetted --budget-ns 50000
level vetted, budget 50000 ns, 47284 ns spent
run secret (7284 ns): required at this level
run moderation-placeholder (40000 ns): fits the budget, 47284 ns spent with it
skip trust-score-placeholder (60000 ns): only 2716 ns of the budget is left

$ tot plan models/policy.example.json --level contributor --budget-ns 50000
level contributor, budget 50000 ns, 47284 ns spent
run secret (7284 ns): required at this level
run moderation-placeholder (40000 ns): fits the budget, 47284 ns spent with it
skip trust-score-placeholder (60000 ns): runs only through vetted

$ tot plan models/policy.example.json --level collaborator --budget-ns 50000
level collaborator, budget 50000 ns, 47284 ns spent
run secret (7284 ns): fits the budget, 7284 ns spent with it
run moderation-placeholder (40000 ns): fits the budget, 47284 ns spent with it
skip trust-score-placeholder (60000 ns): runs only through vetted

$ tot plan models/policy.example.json --level maintainer --budget-ns 50000
level maintainer, budget 50000 ns, 7284 ns spent
run secret (7284 ns): fits the budget, 7284 ns spent with it
skip moderation-placeholder (40000 ns): runs only through collaborator
skip trust-score-placeholder (60000 ns): runs only through vetted

$ tot plan models/policy.example.json --level owner --budget-ns 50000
level owner, budget 50000 ns, 7284 ns spent
run secret (7284 ns): fits the budget, 7284 ns spent with it
skip moderation-placeholder (40000 ns): runs only through collaborator
skip trust-score-placeholder (60000 ns): runs only through vetted
```

An e2e test checks that this block is exactly what the binary prints, line for line, in both directions.

## Open (owner's)

- **The real policy:** which models run at which level, which are required, and each level's
  budget. This is a product call; the type and the rules are here, the numbers are not.
- **The moderation and trust models** (milestones 4 and 5, #19 and #20) do not exist, so their
  costs are unmeasured ([benchmarks-pending.md](benchmarks-pending.md)). Add a row for each when it
  ships and use that number as its `cost_ns`.
- **Hosted anti-abuse weights and thresholds** never enter this repository; a policy here holds
  names, costs and levels only.
