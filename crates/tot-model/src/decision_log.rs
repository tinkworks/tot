//! The decision record (docs/decision-log.md): one model's answer to one input, kept so a
//! person can read it and appeal it later. It carries the input's id — never its content —
//! the model and its version, the features the decision read, the score, the threshold,
//! the verdict and the drivers, and nothing else. Versioned JSON, like a report file
//! ([`crate::metrics::file`]): [`DecisionRecord::to_json`] writes it, [`DecisionRecord::parse`]
//! reads it back and refuses any other version.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{Decision, Driver, ExplainConfig};

/// The version of the record's shape. Any change a reader of version 1 would misread (a field
/// renamed, removed or with a new meaning) is a new version.
pub const RECORD_VERSION: u32 = 1;

/// One named feature value, as the decision read it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct NamedValue {
    pub name: String,
    pub value: f64,
}

/// One driver of the decision, named: a linear model's contribution to the score, or how
/// often a tree ensemble tested the feature on the paths taken.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
#[non_exhaustive]
pub enum RecordDriver {
    Contribution { feature: String, value: f64 },
    Splits { feature: String, count: u32 },
}

/// Why a decision record was refused.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum RecordError {
    #[error("{0} must not be empty")]
    Empty(&'static str),
    #[error("the {0} is not finite")]
    NonFinite(String),
    #[error("driver feature {0} has no name in the caller's feature names")]
    UnknownFeature(u32),
    #[error("feature {0:?} is recorded twice")]
    DuplicateFeature(String),
    #[error("decision record version {0} is not one this tot reads ({RECORD_VERSION})")]
    BadVersion(u32),
    #[error("positive does not match score >= threshold")]
    VerdictMismatch,
    #[error("not a decision record: {0}")]
    Json(String),
}

/// One model's answer to one input, in a form a person can read and appeal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct DecisionRecord {
    /// [`RECORD_VERSION`].
    pub version: u32,
    /// The input's id (a request id, a content hash), never its content.
    pub input_id: String,
    /// The model's id (`sha256:...` for a loaded tot-format model).
    pub model: String,
    /// The model's version as the caller names it (a release, a feature-set tag).
    pub model_version: String,
    /// The raw margin the decision summed to.
    pub score: f64,
    /// The threshold the score was compared with.
    pub threshold: f64,
    /// `score >= threshold`.
    pub positive: bool,
    /// The features the decision read, named.
    pub features: Vec<NamedValue>,
    /// The features that drove it, most first, named ([`ExplainConfig`]'s bound).
    pub drivers: Vec<RecordDriver>,
}

impl DecisionRecord {
    /// Records `decision`: its score, threshold and verdict, its drivers (at most
    /// `config.drivers`, named through `feature_names`), and the named `features` the
    /// decision read. Refuses an empty id, model or version, a driver whose feature index
    /// `feature_names` does not name, and any number that is not finite.
    pub fn from_decision(
        input_id: &str,
        model: &str,
        model_version: &str,
        decision: &Decision,
        feature_names: &[&str],
        features: &[(String, f64)],
        config: ExplainConfig,
    ) -> Result<Self, RecordError> {
        let mut drivers = Vec::new();
        for driver in decision.drivers(config.drivers) {
            let name = |index: u32| -> Result<String, RecordError> {
                feature_names
                    .get(usize::try_from(index).unwrap_or(usize::MAX))
                    .map(|n| (*n).to_owned())
                    .ok_or(RecordError::UnknownFeature(index))
            };
            drivers.push(match driver {
                Driver::Contribution { feature, value } => RecordDriver::Contribution { feature: name(feature)?, value },
                Driver::Splits { feature, count } => RecordDriver::Splits { feature: name(feature)?, count },
            });
        }
        let record = Self {
            version: RECORD_VERSION,
            input_id: input_id.to_owned(),
            model: model.to_owned(),
            model_version: model_version.to_owned(),
            score: decision.margin(),
            threshold: decision.margin_threshold(),
            positive: decision.positive(),
            features: features.iter().map(|(name, value)| NamedValue { name: name.clone(), value: *value }).collect(),
            drivers,
        };
        record.check()?;
        Ok(record)
    }

    /// The record as pretty JSON, every object's keys sorted, ending in a newline: the same
    /// bytes on every platform, as [`crate::metrics::file::ReportFile::to_json`] writes.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut v = serde_json::to_value(self).unwrap_or_default();
        v.sort_all_objects();
        let mut s = serde_json::to_string_pretty(&v).unwrap_or_default();
        s.push('\n');
        s
    }

    /// Reads a record and checks it: the version first, then the fields (see [`Self::check`]).
    pub fn parse(bytes: &[u8]) -> Result<Self, RecordError> {
        let record: Self = serde_json::from_slice(bytes).map_err(|e| RecordError::Json(e.to_string()))?;
        record.check()?;
        Ok(record)
    }

    /// The record's promises: a known version, non-empty ids, finite numbers, named features
    /// recorded once, and a verdict that matches the score and threshold.
    pub fn check(&self) -> Result<(), RecordError> {
        if self.version != RECORD_VERSION {
            return Err(RecordError::BadVersion(self.version));
        }
        for (what, value) in [("input_id", &self.input_id), ("model", &self.model), ("model_version", &self.model_version)] {
            if value.is_empty() {
                return Err(RecordError::Empty(what));
            }
        }
        for (what, value) in [("score", self.score), ("threshold", self.threshold)] {
            if !value.is_finite() {
                return Err(RecordError::NonFinite(what.to_owned()));
            }
        }
        if self.positive != (self.score >= self.threshold) {
            return Err(RecordError::VerdictMismatch);
        }
        let mut seen = BTreeSet::new();
        for f in &self.features {
            if f.name.is_empty() {
                return Err(RecordError::Empty("feature name"));
            }
            if !f.value.is_finite() {
                return Err(RecordError::NonFinite(format!("value of feature {}", f.name)));
            }
            if !seen.insert(f.name.clone()) {
                return Err(RecordError::DuplicateFeature(f.name.clone()));
            }
        }
        for driver in &self.drivers {
            let (feature, value) = match driver {
                RecordDriver::Contribution { feature, value } => (feature, Some(*value)),
                RecordDriver::Splits { feature, .. } => (feature, None),
            };
            if feature.is_empty() {
                return Err(RecordError::Empty("driver feature"));
            }
            if let Some(value) = value
                && !value.is_finite()
            {
                return Err(RecordError::NonFinite(format!("contribution of {feature}")));
            }
        }
        Ok(())
    }

    /// The record as a person reads it: what was decided, by which model, and what drove it.
    #[must_use]
    pub fn explain(&self) -> String {
        let verdict = if self.positive {
            format!("positive (score {} >= threshold {})", self.score, self.threshold)
        } else {
            format!("negative (score {} < threshold {})", self.score, self.threshold)
        };
        let mut out = format!("decision for {}: {verdict}\nmodel {} ({})\n", self.input_id, self.model, self.model_version);
        if self.drivers.is_empty() {
            out.push_str("drivers: none (no feature moved the score)\n");
        } else {
            out.push_str("drivers:\n");
            for driver in &self.drivers {
                match driver {
                    RecordDriver::Contribution { feature, value } => out.push_str(&format!("  {feature}: {value:+}\n")),
                    RecordDriver::Splits { feature, count } => {
                        out.push_str(&format!("  {feature}: tested {count}x on the decision paths\n"));
                    }
                }
            }
        }
        out.push_str(&format!("features: {} recorded\n", self.features.len()));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{self, Context};
    use crate::{Explanation, Side, Step, TreePath};

    const NAMES: [&str; 3] = ["provider_prefix", "len_bytes", "entropy_bytes"];

    fn features() -> Vec<(String, f64)> {
        vec![("provider_prefix".to_owned(), 1.0), ("len_bytes".to_owned(), 12.0), ("entropy_bytes".to_owned(), 2.5)]
    }

    /// Bias −1, contributions 2, 0, −0.5: margin 0.5 at threshold 0.
    fn linear() -> Decision {
        Decision::new(Explanation::Linear { bias: -1.0, contributions: vec![2.0, 0.0, -0.5] }, 0.0).expect("decision")
    }

    fn record(decision: &Decision) -> DecisionRecord {
        DecisionRecord::from_decision(
            "req-123",
            "sha256:model",
            "tot-string-features-v2",
            decision,
            &NAMES,
            &features(),
            ExplainConfig::default(),
        )
        .expect("record")
    }

    #[test]
    fn a_linear_decision_records_its_drivers_named() {
        let r = record(&linear());
        assert_eq!(r.version, RECORD_VERSION);
        assert_eq!((r.score.to_bits(), r.threshold.to_bits(), r.positive), (0.5f64.to_bits(), 0.0f64.to_bits(), true));
        assert_eq!(
            r.drivers,
            [
                RecordDriver::Contribution { feature: "provider_prefix".to_owned(), value: 2.0 },
                RecordDriver::Contribution { feature: "entropy_bytes".to_owned(), value: -0.5 },
            ]
        );
        assert_eq!(r.features.len(), 3);
        assert_eq!(r.features[1], NamedValue { name: "len_bytes".to_owned(), value: 12.0 });
    }

    #[test]
    fn a_negative_decision_records_splits_for_trees() {
        let decision = Decision::new(
            Explanation::Trees {
                base_score: 0.1,
                paths: vec![TreePath {
                    steps: vec![
                        Step { node: 0, feature: 2, threshold: 1.0, value: 2.5, went: Side::Right },
                        Step { node: 1, feature: 2, threshold: 3.0, value: 2.5, went: Side::Left },
                        Step { node: 2, feature: 0, threshold: 0.5, value: 1.0, went: Side::Right },
                    ],
                    leaf: 3,
                    value: -0.9,
                }],
            },
            0.5,
        )
        .expect("decision");
        let r = record(&decision);
        assert!(!r.positive, "0.1 − 0.9 < 0.5");
        assert_eq!(
            r.drivers,
            [
                RecordDriver::Splits { feature: "entropy_bytes".to_owned(), count: 2 },
                RecordDriver::Splits { feature: "provider_prefix".to_owned(), count: 1 },
            ]
        );
    }

    #[test]
    fn drivers_are_bounded_by_the_config() {
        let r = DecisionRecord::from_decision("req-1", "m", "v", &linear(), &NAMES, &features(), ExplainConfig::new(1)).expect("record");
        assert_eq!(r.drivers, [RecordDriver::Contribution { feature: "provider_prefix".to_owned(), value: 2.0 }]);
    }

    #[test]
    fn refusals_name_what_is_wrong() {
        let d = linear();
        assert_eq!(
            DecisionRecord::from_decision("", "m", "v", &d, &NAMES, &features(), ExplainConfig::default()),
            Err(RecordError::Empty("input_id"))
        );
        assert_eq!(
            DecisionRecord::from_decision("r", "m", "v", &d, &["provider_prefix"], &features(), ExplainConfig::default()),
            Err(RecordError::UnknownFeature(2))
        );
        let mut bad = features();
        bad[0].1 = f64::NAN;
        assert_eq!(
            DecisionRecord::from_decision("r", "m", "v", &d, &NAMES, &bad, ExplainConfig::default()),
            Err(RecordError::NonFinite("value of feature provider_prefix".to_owned()))
        );
    }

    #[test]
    fn the_json_round_trips_and_tampering_is_refused() {
        let r = record(&linear());
        assert_eq!(DecisionRecord::parse(r.to_json().as_bytes()), Ok(r.clone()));
        let tampered = r.to_json().replace("\"version\": 1", "\"version\": 2");
        assert_eq!(DecisionRecord::parse(tampered.as_bytes()), Err(RecordError::BadVersion(2)));
        let mut flipped = r.clone();
        flipped.positive = false;
        assert_eq!(flipped.check(), Err(RecordError::VerdictMismatch));
        let extra = r.to_json().replace("\"positive\": true", "\"positive\": true, \"content\": \"sk-secret\"");
        assert!(matches!(DecisionRecord::parse(extra.as_bytes()), Err(RecordError::Json(_))), "an unrecorded field is refused");
    }

    #[test]
    fn explain_reads_as_the_appeal_text() {
        let r = record(&linear());
        assert_eq!(
            r.explain(),
            "decision for req-123: positive (score 0.5 >= threshold 0)\n\
             model sha256:model (tot-string-features-v2)\n\
             drivers:\n\
             \x20\x20provider_prefix: +2\n\
             \x20\x20entropy_bytes: -0.5\n\
             features: 3 recorded\n"
        );
    }

    /// The worked example in docs/decision-log.md: a stranger's request scored by the string
    /// features, through a hand-built linear explanation over them.
    #[test]
    fn a_strangers_request_explained() {
        let ctx = Context::new().name(b"api_key");
        let x = features::extract(b"sk-9fK2xQ8mZp4Rt7Yw3Nb6Vc1Xa5Sd8Fg0Hj2", &ctx);
        let mut contributions = vec![0.0; features::NAMES.len()];
        contributions[features::index("provider_prefix").expect("name")] = 2.0;
        contributions[features::index("name_secret_word").expect("name")] = 2.0;
        let decision = Decision::new(Explanation::Linear { bias: -1.0, contributions }, 0.0).expect("decision");
        assert!(decision.positive(), "−1 + 2 + 2");
        let named: Vec<(String, f64)> = x.iter().map(|(n, v)| (n.to_owned(), v)).collect();
        let r = DecisionRecord::from_decision(
            "req-123",
            "sha256:model",
            features::TAG,
            &decision,
            features::NAMES,
            &named,
            ExplainConfig::default(),
        )
        .expect("record");
        assert_eq!(r.features.len(), features::NAMES.len());
        assert_eq!(
            r.explain(),
            "decision for req-123: positive (score 3 >= threshold 0)\n\
             model sha256:model (tot-string-features-v2)\n\
             drivers:\n\
             \x20\x20name_secret_word: +2\n\
             \x20\x20provider_prefix: +2\n\
             features: 54 recorded\n"
        );
        assert!(!r.to_json().contains("sk-9fK2"), "the record carries no content: {}", r.to_json());
        assert_eq!(r.input_id, "req-123");
    }
}
