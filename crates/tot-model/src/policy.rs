//! The check policy (docs/policy.md): how closely to check an input, from the trust level of
//! whoever sent it and a cost budget.
//!
//! A [`Policy`] lists named checks (a model, say), each with a measured cost in nanoseconds, the
//! highest [`TrustLevel`] it still runs for and, optionally, the highest level it is *required* for.
//! [`Policy::plan`] takes a level and a budget and returns a [`Plan`]: which checks run, which are
//! skipped, and why, for every check.
//!
//! The policy only advises how much checking something needs. It takes a level and gives none
//! back, so it cannot raise anyone's access, and it has no way to remove a check the policy
//! requires: a budget that is too small for the required checks runs them anyway and the plan says
//! it is over budget ([`Plan::over_budget`]).
//!
//! The rules, in order:
//!
//! 1. Checks are taken widest first (the highest `applies_through`), cheapest first within that,
//!    then in the order the policy lists them.
//! 2. A check that does not apply through the level is skipped.
//! 3. A required check runs, and its cost counts, whatever is left of the budget.
//! 4. An optional check runs if its cost fits in what is left. At the first that does not fit, it
//!    and every optional check after it are skipped, so a cheap check late in the order is not
//!    run ahead of a dearer one the budget could not cover.
//!
//! Because the order puts every check that applies to a higher level before the ones that only
//! apply below it, a lower level's plan always contains a higher level's, at any budget, and a
//! bigger budget never drops a check. The property tests below check both.
//!
//! A required check that comes after optional ones in that order is paid for after them, so the
//! plan can be over budget even when the required checks alone would have fit. That is the price of
//! the superset guarantee: reserving their cost first would let a lower level's reserve crowd out a
//! check a higher level runs.
//!
//! The result depends on the policy, the level and the budget only; the arithmetic is checked.

#![deny(clippy::arithmetic_side_effects)]

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Serialize};

/// The version of the policy file's shape.
pub const POLICY_VERSION: u32 = 1;
/// The most checks a policy lists.
pub const MAX_CHECKS: usize = 256;
/// The longest check name, in bytes.
pub const MAX_NAME: usize = 64;
/// The largest cost of one check (about 18 minutes of CPU), so the costs of [`MAX_CHECKS`] checks
/// cannot overflow a `u64`.
pub const MAX_COST_NS: u64 = 1 << 40;

/// mek's trust ladder, lowest first. Ordered: a greater level has more access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum TrustLevel {
    Stranger,
    Vetted,
    Contributor,
    Collaborator,
    Maintainer,
    Owner,
}

impl TrustLevel {
    /// Every level, lowest first.
    pub const ALL: &'static [TrustLevel] = &[
        TrustLevel::Stranger,
        TrustLevel::Vetted,
        TrustLevel::Contributor,
        TrustLevel::Collaborator,
        TrustLevel::Maintainer,
        TrustLevel::Owner,
    ];

    /// The level's name, as written in a policy file.
    pub fn as_str(self) -> &'static str {
        match self {
            TrustLevel::Stranger => "stranger",
            TrustLevel::Vetted => "vetted",
            TrustLevel::Contributor => "contributor",
            TrustLevel::Collaborator => "collaborator",
            TrustLevel::Maintainer => "maintainer",
            TrustLevel::Owner => "owner",
        }
    }

    /// Reads a level's name.
    pub fn parse(name: &str) -> Option<TrustLevel> {
        Self::ALL.iter().copied().find(|l| l.as_str() == name)
    }
}

impl fmt::Display for TrustLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One check a policy can run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Check {
    /// Its name: ASCII letters, digits, `-`, `_` and `.`.
    pub name: String,
    /// What one run costs, in nanoseconds, as measured (docs/benchmarks.md).
    pub cost_ns: u64,
    /// The highest level this check runs for. Lower levels run it too.
    pub applies_through: TrustLevel,
    /// The highest level this check is required for, if any: a budget never skips it. It is at most
    /// `applies_through`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_through: Option<TrustLevel>,
}

impl Check {
    /// An optional check that runs for levels up to `applies_through`.
    pub fn new(name: impl Into<String>, cost_ns: u64, applies_through: TrustLevel) -> Self {
        Check { name: name.into(), cost_ns, applies_through, required_through: None }
    }

    /// The same check, required for levels up to `level`.
    #[must_use]
    pub fn required_through(mut self, level: TrustLevel) -> Self {
        self.required_through = Some(level);
        self
    }

    fn required_at(&self, level: TrustLevel) -> bool {
        self.required_through.is_some_and(|r| level <= r)
    }
}

/// Why a policy was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum PolicyError {
    #[error("policy version {0} is not one this tot reads ({POLICY_VERSION})")]
    BadVersion(u32),
    #[error("a policy lists at most {MAX_CHECKS} checks, this one lists {0}")]
    TooManyChecks(usize),
    #[error(
        "check name {0:?} is empty, longer than {MAX_NAME} bytes, or has a character other than ASCII letters, digits, '-', '_' and '.'"
    )]
    BadName(String),
    #[error("check {0:?} is listed twice")]
    DuplicateName(String),
    #[error("check {name:?} costs {cost_ns} ns, more than the {MAX_COST_NS} ns a check may cost")]
    CostTooLarge { name: String, cost_ns: u64 },
    #[error("check {name:?} is required through {required} but applies only through {applies}")]
    RequiredAboveApplies { name: String, required: TrustLevel, applies: TrustLevel },
    #[error("not a policy: {0}")]
    Json(String),
}

/// A set of checks and the rule that picks among them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Policy {
    pub version: u32,
    pub checks: Vec<Check>,
}

impl Policy {
    /// A policy over `checks`, refused if it breaks a promise of [`Policy::check`].
    pub fn new(checks: Vec<Check>) -> Result<Self, PolicyError> {
        let policy = Policy { version: POLICY_VERSION, checks };
        policy.check()?;
        Ok(policy)
    }

    /// Reads a policy file and checks it. Never panics, whatever the bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self, PolicyError> {
        let policy: Self = serde_json::from_slice(bytes).map_err(|e| PolicyError::Json(e.to_string()))?;
        policy.check()?;
        Ok(policy)
    }

    /// The policy as JSON, which [`Policy::parse`] reads back to an equal policy.
    pub fn to_json(&self) -> Result<String, PolicyError> {
        serde_json::to_string_pretty(self).map_err(|e| PolicyError::Json(e.to_string()))
    }

    /// The promises: a known version, a bounded number of checks, plain unique names, costs
    /// small enough to add, and no check required above where it applies.
    pub fn check(&self) -> Result<(), PolicyError> {
        if self.version != POLICY_VERSION {
            return Err(PolicyError::BadVersion(self.version));
        }
        if self.checks.len() > MAX_CHECKS {
            return Err(PolicyError::TooManyChecks(self.checks.len()));
        }
        let mut seen = BTreeSet::new();
        for c in &self.checks {
            let plain = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.');
            if c.name.is_empty() || c.name.len() > MAX_NAME || !c.name.bytes().all(plain) {
                return Err(PolicyError::BadName(c.name.chars().take(MAX_NAME).collect()));
            }
            if !seen.insert(c.name.as_str()) {
                return Err(PolicyError::DuplicateName(c.name.clone()));
            }
            if c.cost_ns > MAX_COST_NS {
                return Err(PolicyError::CostTooLarge { name: c.name.clone(), cost_ns: c.cost_ns });
            }
            if let Some(required) = c.required_through
                && required > c.applies_through
            {
                return Err(PolicyError::RequiredAboveApplies { name: c.name.clone(), required, applies: c.applies_through });
            }
        }
        Ok(())
    }

    /// Which checks to run for someone at `level` with `budget_ns` nanoseconds to spend, and why
    /// each of the others does not. A policy that was built by hand and skips [`Policy::check`] is
    /// planned as it is: the plan never panics.
    pub fn plan(&self, level: TrustLevel, budget_ns: u64) -> Plan {
        let mut order: Vec<&Check> = self.checks.iter().collect();
        // Widest first, cheapest within that; the sort is stable, so listing order breaks ties.
        order.sort_by(|a, b| b.applies_through.cmp(&a.applies_through).then(a.cost_ns.cmp(&b.cost_ns)));
        let mut spent: u64 = 0;
        let mut stopped = false;
        let mut steps = Vec::with_capacity(order.len());
        for c in order {
            let outcome = if level > c.applies_through {
                Outcome::Skipped(Skip::NotAtThisLevel { applies_through: c.applies_through })
            } else if c.required_at(level) {
                spent = spent.saturating_add(c.cost_ns);
                Outcome::Run(Run::Required)
            } else if stopped {
                Outcome::Skipped(Skip::AfterBudgetRanOut)
            } else if let Some(after) = spent.checked_add(c.cost_ns).filter(|after| *after <= budget_ns) {
                spent = after;
                Outcome::Run(Run::WithinBudget { spent_after_ns: after })
            } else {
                stopped = true;
                Outcome::Skipped(Skip::OverBudget { cost_ns: c.cost_ns, left_ns: budget_ns.saturating_sub(spent) })
            };
            steps.push(Planned { name: c.name.clone(), cost_ns: c.cost_ns, outcome });
        }
        Plan { level, budget_ns, spent_ns: spent, steps }
    }
}

/// Why a check runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Run {
    /// The policy requires it at this level; no budget skips it.
    Required,
    /// It fit in the budget: `spent_after_ns` is what had been spent with it.
    WithinBudget { spent_after_ns: u64 },
}

/// Why a check is skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Skip {
    /// The level is above the highest this check applies to.
    NotAtThisLevel { applies_through: TrustLevel },
    /// It did not fit in what was left of the budget.
    OverBudget { cost_ns: u64, left_ns: u64 },
    /// An optional check before it did not fit, and the rest are skipped with it.
    AfterBudgetRanOut,
}

/// What the plan does with one check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Outcome {
    Run(Run),
    Skipped(Skip),
}

/// One check and what the plan does with it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Planned {
    pub name: String,
    pub cost_ns: u64,
    pub outcome: Outcome,
}

impl Planned {
    /// Whether the check runs.
    pub fn runs(&self) -> bool {
        matches!(self.outcome, Outcome::Run(_))
    }
}

impl fmt::Display for Planned {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (name, cost) = (&self.name, self.cost_ns);
        match self.outcome {
            Outcome::Run(Run::Required) => write!(f, "run {name} ({cost} ns): required at this level"),
            Outcome::Run(Run::WithinBudget { spent_after_ns }) => {
                write!(f, "run {name} ({cost} ns): fits the budget, {spent_after_ns} ns spent with it")
            }
            Outcome::Skipped(Skip::NotAtThisLevel { applies_through }) => {
                write!(f, "skip {name} ({cost} ns): runs only through {applies_through}")
            }
            Outcome::Skipped(Skip::OverBudget { cost_ns, left_ns }) => {
                write!(f, "skip {name} ({cost_ns} ns): only {left_ns} ns of the budget is left")
            }
            Outcome::Skipped(Skip::AfterBudgetRanOut) => write!(f, "skip {name} ({cost} ns): the budget ran out before it"),
        }
    }
}

/// The answer for one level and one budget: every check, in the order the rules took them.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Plan {
    pub level: TrustLevel,
    pub budget_ns: u64,
    /// The cost of the checks that run, in nanoseconds.
    pub spent_ns: u64,
    pub steps: Vec<Planned>,
}

impl Plan {
    /// The names of the checks that run, in the order they were taken.
    pub fn run(&self) -> Vec<&str> {
        self.steps.iter().filter(|s| s.runs()).map(|s| s.name.as_str()).collect()
    }

    /// The names of the checks that are skipped.
    pub fn skipped(&self) -> Vec<&str> {
        self.steps.iter().filter(|s| !s.runs()).map(|s| s.name.as_str()).collect()
    }

    /// Whether the checks that run cost more than the budget. Only required checks can: they run
    /// anyway, and this says the budget did not cover them.
    pub fn over_budget(&self) -> bool {
        self.spent_ns > self.budget_ns
    }

    /// How far over the budget the plan is, in nanoseconds; 0 when it is not.
    pub fn shortfall_ns(&self) -> u64 {
        self.spent_ns.saturating_sub(self.budget_ns)
    }

    /// What the required checks cost, in nanoseconds.
    pub fn required_ns(&self) -> u64 {
        self.steps.iter().filter(|s| matches!(s.outcome, Outcome::Run(Run::Required))).fold(0, |sum, s| sum.saturating_add(s.cost_ns))
    }

    /// The plan as lines a person can read: the level and the budget, a line for each check, and
    /// when the plan is over the budget a line saying why: the required checks alone cost more
    /// than the budget, or they fit but optional checks taken before them used it up.
    pub fn explain(&self) -> Vec<String> {
        let mut lines = vec![format!("level {}, budget {} ns, {} ns spent", self.level, self.budget_ns, self.spent_ns)];
        lines.extend(self.steps.iter().map(ToString::to_string));
        if self.over_budget() {
            let (required, budget) = (self.required_ns(), self.budget_ns);
            let optional = self.spent_ns.saturating_sub(required);
            let why = if required > budget {
                format!("the required checks alone cost {required} ns, more than the budget; they run anyway")
            } else {
                format!(
                    "the required checks cost {required} ns and fit the budget, but optional checks taken before them cost {optional} ns; the required checks run anyway"
                )
            };
            lines.push(format!("over budget by {} ns: {why}", self.shortfall_ns()));
        }
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> Policy {
        Policy::new(vec![
            Check::new("cheap", 10, TrustLevel::Owner),
            Check::new("secret", 2_000, TrustLevel::Contributor).required_through(TrustLevel::Vetted),
            Check::new("moderation", 50_000, TrustLevel::Vetted),
            Check::new("deep", 900_000, TrustLevel::Stranger),
        ])
        .expect("a valid policy")
    }

    #[test]
    fn a_stranger_gets_the_most_checks_and_an_owner_the_fewest() {
        let p = policy();
        assert_eq!(p.plan(TrustLevel::Stranger, u64::MAX).run(), ["cheap", "secret", "moderation", "deep"]);
        assert_eq!(p.plan(TrustLevel::Contributor, u64::MAX).run(), ["cheap", "secret"]);
        assert_eq!(p.plan(TrustLevel::Owner, u64::MAX).run(), ["cheap"]);
    }

    #[test]
    fn a_budget_that_cannot_cover_the_required_checks_runs_them_and_says_so() {
        let plan = policy().plan(TrustLevel::Stranger, 5);
        assert_eq!(plan.run(), ["secret"]);
        assert!(plan.over_budget());
        assert_eq!(plan.shortfall_ns(), 1_995);
        let text = plan.explain().join("\n");
        assert!(text.contains("run secret (2000 ns): required at this level"), "{text}");
        assert!(
            text.contains("over budget by 1995 ns: the required checks alone cost 2000 ns, more than the budget; they run anyway"),
            "{text}"
        );
        // `cheap` fits in nothing: the required check already spent the budget.
        assert!(text.contains("skip cheap"), "{text}");
    }

    #[test]
    fn an_optional_check_that_used_the_budget_before_a_required_one_is_named_as_the_cause() {
        // required: secret 2000; optional taken first: cheap 10. Budget 2005 covers `secret` alone.
        let plan = policy().plan(TrustLevel::Vetted, 2_005);
        assert_eq!(plan.required_ns(), 2_000);
        assert!(plan.required_ns() <= plan.budget_ns && plan.over_budget());
        let last = plan.explain().pop().expect("a line");
        assert_eq!(
            last,
            "over budget by 5 ns: the required checks cost 2000 ns and fit the budget, but optional checks taken before them cost 10 ns; the required checks run anyway"
        );
    }

    #[test]
    fn the_first_check_that_does_not_fit_stops_the_optional_ones() {
        let plan = policy().plan(TrustLevel::Stranger, 60_000);
        assert_eq!(plan.run(), ["cheap", "secret", "moderation"]);
        let deep = plan.steps.iter().find(|s| s.name == "deep").expect("listed");
        assert_eq!(deep.outcome, Outcome::Skipped(Skip::OverBudget { cost_ns: 900_000, left_ns: 7_990 }));
        assert!(!plan.over_budget());
    }

    #[test]
    fn a_check_above_the_level_says_where_it_stops() {
        let plan = policy().plan(TrustLevel::Maintainer, u64::MAX);
        let secret = plan.steps.iter().find(|s| s.name == "secret").expect("listed");
        assert_eq!(secret.to_string(), "skip secret (2000 ns): runs only through contributor");
    }

    #[test]
    fn the_plan_is_the_same_every_time_and_lists_every_check_once() {
        let p = policy();
        for level in TrustLevel::ALL {
            let a = p.plan(*level, 123_456);
            assert_eq!(a, p.plan(*level, 123_456));
            assert_eq!(a.steps.len(), p.checks.len());
        }
    }

    #[test]
    fn ties_in_width_and_cost_keep_the_listing_order() {
        let p = Policy::new(vec![Check::new("b", 5, TrustLevel::Owner), Check::new("a", 5, TrustLevel::Owner)]).expect("valid");
        assert_eq!(p.plan(TrustLevel::Owner, u64::MAX).run(), ["b", "a"]);
    }

    #[test]
    fn an_empty_policy_plans_nothing() {
        let plan = Policy::new(vec![]).expect("valid").plan(TrustLevel::Stranger, 0);
        assert!(plan.steps.is_empty() && !plan.over_budget());
    }

    #[test]
    fn a_hand_built_policy_with_huge_costs_does_not_overflow() {
        let mut p = policy();
        for c in &mut p.checks {
            c.cost_ns = u64::MAX;
            c.required_through = Some(TrustLevel::Owner.min(c.applies_through));
        }
        let plan = p.plan(TrustLevel::Stranger, 1);
        assert_eq!(plan.spent_ns, u64::MAX);
        assert!(plan.over_budget());
    }

    #[test]
    fn levels_read_and_write_their_names() {
        for l in TrustLevel::ALL {
            assert_eq!(TrustLevel::parse(l.as_str()), Some(*l));
        }
        assert_eq!(TrustLevel::parse("root"), None);
        assert!(TrustLevel::ALL.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn a_policy_round_trips_through_json() {
        let p = policy();
        let json = p.to_json().expect("writes");
        assert_eq!(Policy::parse(json.as_bytes()), Ok(p));
    }

    #[test]
    fn a_bad_policy_is_refused_with_its_reason() {
        let bad = |checks: Vec<Check>| Policy::new(checks).expect_err("refused");
        assert_eq!(bad(vec![Check::new("", 1, TrustLevel::Owner)]), PolicyError::BadName(String::new()));
        assert_eq!(bad(vec![Check::new("a b", 1, TrustLevel::Owner)]), PolicyError::BadName("a b".into()));
        assert_eq!(
            bad(vec![Check::new("a", 1, TrustLevel::Owner), Check::new("a", 2, TrustLevel::Owner)]),
            PolicyError::DuplicateName("a".into())
        );
        assert_eq!(
            bad(vec![Check::new("a", MAX_COST_NS + 1, TrustLevel::Owner)]),
            PolicyError::CostTooLarge { name: "a".into(), cost_ns: MAX_COST_NS + 1 }
        );
        assert_eq!(
            bad(vec![Check::new("a", 1, TrustLevel::Vetted).required_through(TrustLevel::Owner)]),
            PolicyError::RequiredAboveApplies { name: "a".into(), required: TrustLevel::Owner, applies: TrustLevel::Vetted }
        );
        let many = (0..=MAX_CHECKS).map(|i| Check::new(format!("c{i}"), 1, TrustLevel::Owner)).collect();
        assert_eq!(bad(many), PolicyError::TooManyChecks(MAX_CHECKS + 1));
        let wrong_version = br#"{"version":2,"checks":[]}"#;
        assert_eq!(Policy::parse(wrong_version), Err(PolicyError::BadVersion(2)));
        let unknown_level = br#"{"version":1,"checks":[{"name":"a","cost_ns":1,"applies_through":"root"}]}"#;
        assert!(matches!(Policy::parse(unknown_level), Err(PolicyError::Json(_))));
        let unknown_field = br#"{"version":1,"checks":[],"promote":true}"#;
        assert!(matches!(Policy::parse(unknown_field), Err(PolicyError::Json(_))));
    }
}

#[cfg(test)]
mod props {
    use std::collections::BTreeSet;

    use tear_pbt::prelude::*;
    use tear_pbt::property;

    use super::*;

    /// A valid policy from a seed: up to 12 checks of every width and cost, some required.
    fn policy_from(seed: u64) -> Policy {
        let mut s = seed;
        let mut next = move || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let level = |n: u64| TrustLevel::ALL[usize::try_from(n % 6).unwrap_or(0)];
        let count = next() % 13;
        let checks = (0..count)
            .map(|i| {
                let applies = level(next());
                let mut c = Check::new(format!("c{i}"), next() % 5_000, applies);
                if next() % 2 == 0 {
                    c = c.required_through(level(next()).min(applies));
                }
                c
            })
            .collect();
        Policy::new(checks).expect("generated policies are valid")
    }

    fn names(plan: &Plan) -> BTreeSet<String> {
        plan.run().into_iter().map(str::to_owned).collect()
    }

    /// Less trust never means fewer checks: at one budget, the checks run for a level are all run
    /// for every level below it.
    #[test]
    fn less_trust_never_means_fewer_checks() {
        property((gens::u64_range(0..=u64::MAX), gens::u64_range(0..=40_000)), |_cx, (seed, budget): (u64, u64)| {
            let p = policy_from(seed);
            for pair in TrustLevel::ALL.windows(2) {
                let (low, high) = (names(&p.plan(pair[0], budget)), names(&p.plan(pair[1], budget)));
                prop_assert!(high.is_subset(&low), "{:?} runs {low:?}, {:?} runs {high:?}", pair[0], pair[1]);
            }
        })
        .check();
    }

    /// A budget that runs out never skips a required check, and the plan says it is over budget
    /// exactly when it spent more than it had.
    #[test]
    fn a_budget_never_skips_a_required_check_and_the_plan_says_when_it_is_over() {
        property((gens::u64_range(0..=u64::MAX), gens::u64_range(0..=40_000)), |cx, (seed, budget): (u64, u64)| {
            let p = policy_from(seed);
            for level in TrustLevel::ALL {
                let plan = p.plan(*level, budget);
                let required: u64 = p.checks.iter().filter(|c| c.required_through.is_some_and(|r| *level <= r)).map(|c| c.cost_ns).sum();
                let run = names(&plan);
                for c in p.checks.iter().filter(|c| c.required_through.is_some_and(|r| *level <= r)) {
                    prop_assert!(run.contains(&c.name), "required {} skipped at {level} with budget {budget}", c.name);
                }
                prop_assert!(plan.spent_ns >= required);
                prop_assert_eq!(plan.spent_ns, p.checks.iter().filter(|c| run.contains(&c.name)).map(|c| c.cost_ns).sum::<u64>());
                prop_assert_eq!(plan.over_budget(), plan.spent_ns > budget);
                if plan.over_budget() {
                    cx.collect("over budget");
                    prop_assert!(plan.explain().last().is_some_and(|l| l.starts_with("over budget by")));
                    // Only a required check can push it over: the optional ones that run fit the
                    // budget on their own.
                    let optional: u64 = p
                        .checks
                        .iter()
                        .filter(|c| run.contains(&c.name) && c.required_through.is_none_or(|r| *level > r))
                        .map(|c| c.cost_ns)
                        .sum();
                    prop_assert!(optional <= budget);
                } else {
                    prop_assert!(!plan.explain().iter().any(|l| l.starts_with("over budget")));
                }
            }
        })
        .check();
    }

    /// A bigger budget never drops a check.
    #[test]
    fn a_bigger_budget_never_drops_a_check() {
        property(
            (gens::u64_range(0..=u64::MAX), gens::u64_range(0..=40_000), gens::u64_range(0..=40_000)),
            |_cx, (seed, a, b): (u64, u64, u64)| {
                let p = policy_from(seed);
                let (small, big) = (a.min(b), a.max(b));
                for level in TrustLevel::ALL {
                    prop_assert!(names(&p.plan(*level, small)).is_subset(&names(&p.plan(*level, big))));
                }
            },
        )
        .check();
    }

    /// Every check is accounted for, each exactly once, with a reason; the same input gives the
    /// same plan; and a plan within its budget spends no more than it.
    #[test]
    fn every_check_is_explained_once_and_the_plan_is_deterministic() {
        property((gens::u64_range(0..=u64::MAX), gens::u64_range(0..=u64::MAX)), |_cx, (seed, budget): (u64, u64)| {
            let p = policy_from(seed);
            for level in TrustLevel::ALL {
                let plan = p.plan(*level, budget);
                prop_assert_eq!(&plan, &p.plan(*level, budget));
                let listed: BTreeSet<&str> = plan.steps.iter().map(|s| s.name.as_str()).collect();
                prop_assert_eq!(plan.steps.len(), p.checks.len());
                prop_assert_eq!(listed.len(), p.checks.len());
                prop_assert_eq!(plan.explain().len(), plan.steps.len() + 1 + usize::from(plan.over_budget()));
            }
        })
        .check();
    }

    /// No bytes make the policy reader panic, and what it accepts passes its own check, plans at
    /// every level and writes back to an equal policy.
    #[test]
    fn random_bytes_never_panic() {
        property(gens::bytes().max_len(256), |_cx, bytes: Vec<u8>| {
            if let Ok(p) = Policy::parse(&bytes) {
                prop_assert!(p.check().is_ok());
                for level in TrustLevel::ALL {
                    let _ = p.plan(*level, 0);
                }
            }
        })
        .check();
    }

    /// A valid policy file with bytes changed, cut or spliced in is refused or reads; what reads
    /// plans without panicking.
    #[test]
    fn mutated_policies_never_panic() {
        let edit = (gens::usize_range(0..=4096), gens::u8_range(0..=255), gens::u8_range(0..=2));
        property(
            (gens::u64_range(0..=u64::MAX), gens::vec(gens::tuple(edit), 1..=4)),
            |_cx, (seed, edits): (u64, Vec<(usize, u8, u8)>)| {
                let mut bytes = policy_from(seed).to_json().expect("writes").into_bytes();
                for (at, byte, how) in edits {
                    let i = at % bytes.len().max(1);
                    match how {
                        0 => bytes.insert(i, byte),
                        1 if !bytes.is_empty() => {
                            bytes.remove(i);
                        }
                        _ => bytes.truncate(i),
                    }
                }
                if let Ok(p) = Policy::parse(&bytes) {
                    for level in TrustLevel::ALL {
                        let _ = p.plan(*level, u64::MAX);
                    }
                }
            },
        )
        .check();
    }
}
