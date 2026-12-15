//! The [`Model`] trait and what it returns: a [`Decision`], which always carries the
//! [`Explanation`] its margin was summed from (docs/explanations.md).
//!
//! A decision has no public fields and one constructor, [`Decision::new`], which takes the
//! explanation and computes the margin from it, so there is no way to return a decision without an
//! explanation, or with one that does not add up to its margin.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::error::EvalError;
use crate::file::Side;

/// A decision model: typed features in, a [`Decision`] out.
///
/// Implementations follow two rules, which the crate's tests check for its own models:
///
/// - **Deterministic.** The same model and input give the same decision, bit for bit, on every
///   platform: no clock, no randomness, no state between calls, sums in one fixed order, no fused
///   multiply-add.
/// - **Never panics.** An input the model cannot decide is an [`EvalError`].
pub trait Model {
    /// The features the model takes. A loaded tot-format model takes `[f64]`, one value per
    /// feature; a model with named features takes its own struct and maps it to those values.
    type Input: ?Sized;

    fn decide(&self, input: &Self::Input) -> Result<Decision, EvalError>;
}

/// How many drivers to show when a caller's config does not say: see [`ExplainConfig`].
pub const DEFAULT_DRIVERS: usize = 8;

/// How much of an explanation to show. The [`Explanation`] itself always keeps every term; this
/// only bounds [`Decision::drivers`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct ExplainConfig {
    /// How many drivers to rank, most important first. Default [`DEFAULT_DRIVERS`] (8): enough
    /// to show what dominated a decision, short enough for one log line or one UI row; the full
    /// explanation is still there when a reader wants every term.
    pub drivers: usize,
}

impl ExplainConfig {
    /// A config that ranks the top `drivers` features.
    pub const fn new(drivers: usize) -> ExplainConfig {
        ExplainConfig { drivers }
    }
}

impl Default for ExplainConfig {
    fn default() -> ExplainConfig {
        ExplainConfig { drivers: DEFAULT_DRIVERS }
    }
}

/// A model's answer: the raw margin, the threshold it was compared with, which side it fell on,
/// and the explanation the margin was summed from.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    // `pub(crate)` so the crate's own tests read them as fields; outside the crate only the
    // accessors and `Decision::new` reach them.
    pub(crate) margin: f64,
    pub(crate) margin_threshold: f64,
    pub(crate) positive: bool,
    pub(crate) explanation: Explanation,
}

/// How the margin was reached. Summing it in its order gives the margin bit for bit: `bias` then
/// each `contributions[i]`, or `base_score` then each path's `value`.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Explanation {
    /// `contributions[i]` is `weights[i] * x[i]` (`x[i]` read at the input precision), rounded,
    /// exactly as it was added.
    Linear { bias: f64, contributions: Vec<f64> },
    /// One path per tree, in file order.
    Trees { base_score: f64, paths: Vec<TreePath> },
}

/// One tree's walk from its root to a leaf.
#[derive(Clone, Debug, PartialEq)]
pub struct TreePath {
    /// The splits taken, root first.
    pub steps: Vec<Step>,
    /// The leaf's index in the tree's `nodes`.
    pub leaf: u32,
    /// The leaf's value: what this tree added to the margin.
    pub value: f64,
}

/// One split on a path.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The split's index in the tree's `nodes`.
    pub node: u32,
    pub feature: u32,
    pub threshold: f64,
    /// The input's value for `feature` as compared: rounded to `f32` when the model's input
    /// precision is `f32` (NaN when missing).
    pub value: f64,
    /// Where the walk went: left when `value < threshold`, right when not, the split's `missing`
    /// side when `value` is NaN.
    pub went: Side,
}

/// A feature that drove a decision, as [`Decision::drivers`] ranks it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Driver {
    /// A linear model: the feature's contribution to the margin, exactly as added.
    Contribution { feature: u32, value: f64 },
    /// A tree ensemble: how many splits on the paths taken tested the feature. Trees store no
    /// value on internal nodes, so an exact per-feature share of the margin is not available.
    Splits { feature: u32, count: u32 },
}

impl Driver {
    pub fn feature(&self) -> u32 {
        match *self {
            Driver::Contribution { feature, .. } | Driver::Splits { feature, .. } => feature,
        }
    }
}

impl Decision {
    /// The only way to make a decision: from its explanation and the threshold. The margin is the
    /// explanation summed in its order, so the two always agree bit for bit.
    ///
    /// Refuses an explanation with no terms ([`EvalError::EmptyExplanation`]), a threshold that is
    /// not finite ([`EvalError::ThresholdNotFinite`]), and a sum that is not finite
    /// ([`EvalError::MarginNotFinite`]), which also covers any term that is not finite.
    pub fn new(explanation: Explanation, margin_threshold: f64) -> Result<Decision, EvalError> {
        let margin = match &explanation {
            Explanation::Linear { contributions, .. } if contributions.is_empty() => return Err(EvalError::EmptyExplanation),
            Explanation::Trees { paths, .. } if paths.is_empty() => return Err(EvalError::EmptyExplanation),
            Explanation::Linear { bias, contributions } => {
                let mut m = *bias;
                for c in contributions {
                    m += c;
                }
                m
            }
            Explanation::Trees { base_score, paths } => {
                let mut m = *base_score;
                for p in paths {
                    m += p.value;
                }
                m
            }
        };
        if !margin_threshold.is_finite() {
            return Err(EvalError::ThresholdNotFinite);
        }
        if !margin.is_finite() {
            return Err(EvalError::MarginNotFinite);
        }
        Ok(Decision { margin, margin_threshold, positive: margin >= margin_threshold, explanation })
    }

    /// The raw margin: the explanation's sum.
    pub fn margin(&self) -> f64 {
        self.margin
    }

    /// The threshold the margin was compared with.
    pub fn margin_threshold(&self) -> f64 {
        self.margin_threshold
    }

    /// `margin >= margin_threshold`.
    pub fn positive(&self) -> bool {
        self.positive
    }

    /// Every term the margin was summed from.
    pub fn explanation(&self) -> &Explanation {
        &self.explanation
    }

    /// The `k` features that drove the decision most, most first ([`ExplainConfig::drivers`]
    /// sets `k`; [`DEFAULT_DRIVERS`] is 8).
    ///
    /// - **Linear:** features with a nonzero contribution, by its size (absolute value).
    /// - **Trees:** features tested on the paths taken, by how many splits tested them.
    ///
    /// Ties go to the lower feature index, so the order is deterministic.
    pub fn drivers(&self, k: usize) -> Vec<Driver> {
        let index = |i: usize| u32::try_from(i).unwrap_or(u32::MAX);
        let mut drivers: Vec<Driver> = match &self.explanation {
            Explanation::Linear { contributions, .. } => contributions
                .iter()
                .enumerate()
                .filter(|(_, c)| **c != 0.0)
                .map(|(i, c)| Driver::Contribution { feature: index(i), value: *c })
                .collect(),
            Explanation::Trees { paths, .. } => {
                let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
                for step in paths.iter().flat_map(|p| &p.steps) {
                    let n = counts.entry(step.feature).or_insert(0);
                    *n = n.saturating_add(1);
                }
                counts.into_iter().map(|(feature, count)| Driver::Splits { feature, count }).collect()
            }
        };
        // Stable sort on a key that ignores the index keeps the ascending feature order of ties.
        drivers.sort_by(|a, b| match (a, b) {
            (Driver::Contribution { value: x, .. }, Driver::Contribution { value: y, .. }) => y.abs().total_cmp(&x.abs()),
            (Driver::Splits { count: x, .. }, Driver::Splits { count: y, .. }) => y.cmp(x),
            _ => std::cmp::Ordering::Equal,
        });
        drivers.truncate(k);
        drivers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(feature: u32) -> Step {
        Step { node: 0, feature, threshold: 0.0, value: 1.0, went: Side::Right }
    }

    #[test]
    fn the_margin_is_the_explanation_summed_in_order() {
        let d = Decision::new(Explanation::Linear { bias: 0.1, contributions: vec![0.2, 0.3] }, 0.6).expect("decision");
        assert_eq!(d.margin().to_bits(), 0x3FE3_3333_3333_3334, "bias, then each contribution");
        assert!(d.positive(), "0.6000000000000001 >= 0.6");
        assert_eq!(d.margin_threshold(), 0.6);
        let path = |value| TreePath { steps: vec![], leaf: 0, value };
        let d = Decision::new(Explanation::Trees { base_score: 0.1, paths: vec![path(0.2), path(0.3)] }, 1.0).expect("decision");
        assert_eq!(d.margin().to_bits(), 0x3FE3_3333_3333_3334);
        assert!(!d.positive());
    }

    #[test]
    fn a_decision_needs_an_explanation_with_terms_and_finite_numbers() {
        let linear = |contributions: Vec<f64>| Explanation::Linear { bias: 0.0, contributions };
        assert_eq!(Decision::new(linear(vec![]), 0.0), Err(EvalError::EmptyExplanation));
        assert_eq!(Decision::new(Explanation::Trees { base_score: 0.0, paths: vec![] }, 0.0), Err(EvalError::EmptyExplanation));
        assert_eq!(Decision::new(linear(vec![1.0]), f64::NAN), Err(EvalError::ThresholdNotFinite));
        assert_eq!(Decision::new(linear(vec![1.0]), f64::INFINITY), Err(EvalError::ThresholdNotFinite));
        assert_eq!(Decision::new(linear(vec![f64::NAN]), 0.0), Err(EvalError::MarginNotFinite));
        assert_eq!(Decision::new(linear(vec![f64::INFINITY, f64::NEG_INFINITY]), 0.0), Err(EvalError::MarginNotFinite));
        assert_eq!(Decision::new(linear(vec![f64::MAX, f64::MAX]), 0.0), Err(EvalError::MarginNotFinite));
    }

    #[test]
    fn linear_drivers_rank_by_size_and_skip_zeros() {
        let d =
            Decision::new(Explanation::Linear { bias: 5.0, contributions: vec![1.0, -3.0, 0.0, 3.0, -0.0, 0.5] }, 0.0).expect("decision");
        let c = |feature, value| Driver::Contribution { feature, value };
        assert_eq!(d.drivers(DEFAULT_DRIVERS), vec![c(1, -3.0), c(3, 3.0), c(0, 1.0), c(5, 0.5)]);
        assert_eq!(d.drivers(2), vec![c(1, -3.0), c(3, 3.0)]);
        assert_eq!(d.drivers(0), vec![]);
    }

    #[test]
    fn tree_drivers_count_splits_on_the_paths_taken() {
        let path = |features: &[u32]| TreePath { steps: features.iter().map(|f| step(*f)).collect(), leaf: 1, value: 0.0 };
        let d = Decision::new(Explanation::Trees { base_score: 0.0, paths: vec![path(&[4, 2]), path(&[2, 7, 4]), path(&[])] }, 0.0)
            .expect("decision");
        let s = |feature, count| Driver::Splits { feature, count };
        assert_eq!(d.drivers(DEFAULT_DRIVERS), vec![s(2, 2), s(4, 2), s(7, 1)]);
        assert_eq!(d.drivers(1), vec![s(2, 2)]);
        assert_eq!(d.drivers(1)[0].feature(), 2);
    }

    #[test]
    fn the_config_defaults_to_eight_drivers() {
        assert_eq!(ExplainConfig::default().drivers, 8);
        let parsed: ExplainConfig = serde_json::from_str("{}").expect("empty config");
        assert_eq!(parsed, ExplainConfig::default());
        let parsed: ExplainConfig = serde_json::from_str(r#"{"drivers":3}"#).expect("config");
        assert_eq!(parsed.drivers, 3);
        assert!(serde_json::from_str::<ExplainConfig>(r#"{"k":3}"#).is_err(), "unknown fields are refused");
    }
}
