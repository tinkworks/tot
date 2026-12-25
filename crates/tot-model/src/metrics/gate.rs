//! The regression gate (docs/evals.md, "The regression gate"): a fresh report compared with the
//! model's baseline, metric by metric, for all rows and every slice.
//!
//! A report is compared only with a baseline made the same way: the dataset version, the positive
//! label, the threshold, the costs and the slices must match ([`ReportFile::check_matches`]). The
//! model id may differ: a retrained model is what the gate is for, and it is judged by its metrics.
//! A metric that is worse than the baseline's by more than its tolerance is a regression, and so
//! is one that the baseline had and the report no longer has (`null`, undefined). Anything else
//! passes; a better value is reported, so a person can accept it as the new baseline.

use std::collections::BTreeMap;
use std::fmt;

use super::file::{FileError, ReportFile};
use super::{Metrics, Report};

/// The per-model tolerances, in the model's eval directory, next to the baseline: a JSON object
/// from metric names to tolerances, each overriding [`Metric::default_tolerance`].
pub const TOLERANCES_FILE: &str = "tolerances.json";

/// A metric the gate compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Metric {
    Precision,
    Recall,
    F1,
    FalsePositiveRate,
    RocAuc,
    PrAuc,
    Brier,
    CostPerExample,
}

/// Every metric the gate compares, in the order it reports them.
pub const METRICS: &[Metric] = &[
    Metric::Precision,
    Metric::Recall,
    Metric::F1,
    Metric::FalsePositiveRate,
    Metric::RocAuc,
    Metric::PrAuc,
    Metric::Brier,
    Metric::CostPerExample,
];

impl Metric {
    /// The name in messages and in [`TOLERANCES_FILE`].
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Metric::Precision => "precision",
            Metric::Recall => "recall",
            Metric::F1 => "f1",
            Metric::FalsePositiveRate => "false_positive_rate",
            Metric::RocAuc => "roc_auc",
            Metric::PrAuc => "pr_auc",
            Metric::Brier => "brier",
            Metric::CostPerExample => "cost_per_example",
        }
    }

    /// The metric named `name`.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        METRICS.iter().copied().find(|m| m.name() == name)
    }

    /// Whether a higher value is better: precision, recall, F1 and the areas. The false-positive
    /// rate, the Brier score and the cost are better lower.
    #[must_use]
    pub fn higher_is_better(self) -> bool {
        !matches!(self, Metric::FalsePositiveRate | Metric::Brier | Metric::CostPerExample)
    }

    /// How much worse than the baseline a value may be and pass, without a per-model override:
    /// 0.01 for the rates, the areas and the Brier score, all between 0 and 1. The cost is in the
    /// caller's unit, so no one number fits every model: 0, any increase fails, unless the model
    /// states its own.
    #[must_use]
    pub fn default_tolerance(self) -> f64 {
        match self {
            Metric::CostPerExample => 0.0,
            _ => 0.01,
        }
    }

    /// The metric's value in `m`; `None` when it is undefined, or for the cost, not reported.
    #[must_use]
    pub fn of(self, m: &Metrics) -> Option<f64> {
        match self {
            Metric::Precision => m.precision,
            Metric::Recall => m.recall,
            Metric::F1 => m.f1,
            Metric::FalsePositiveRate => m.false_positive_rate(),
            Metric::RocAuc => m.roc.auc,
            Metric::PrAuc => m.pr.auc,
            Metric::Brier => m.calibration.brier,
            Metric::CostPerExample => m.cost.and_then(|c| c.per_example),
        }
    }
}

impl fmt::Display for Metric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// How much worse than the baseline each metric may be.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Tolerances {
    overrides: BTreeMap<Metric, f64>,
}

/// Why a tolerances file was refused.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum ToleranceError {
    #[error("not a JSON object of metric names to numbers: {0}")]
    Json(String),
    #[error("{0:?} is not a metric the gate compares (one of: {names})", names = names())]
    UnknownMetric(String),
    #[error("the tolerance of {metric} is not a finite number of 0 or more")]
    Bad { metric: Metric },
}

fn names() -> String {
    METRICS.iter().map(|m| m.name()).collect::<Vec<_>>().join(", ")
}

impl Tolerances {
    /// Reads a [`TOLERANCES_FILE`]: `{"f1": 0.02, "cost_per_example": 0.5}`. A metric it leaves out
    /// keeps its default. Refuses an unknown name and a tolerance that is negative or not a number.
    pub fn parse(bytes: &[u8]) -> Result<Self, ToleranceError> {
        let map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(bytes).map_err(|e| ToleranceError::Json(e.to_string()))?;
        let mut overrides = BTreeMap::new();
        for (name, value) in map {
            let metric = Metric::named(&name).ok_or(ToleranceError::UnknownMetric(name))?;
            match value.as_f64() {
                Some(t) if t.is_finite() && t >= 0.0 => {
                    overrides.insert(metric, t);
                }
                _ => return Err(ToleranceError::Bad { metric }),
            }
        }
        Ok(Self { overrides })
    }

    /// The tolerance of `metric`: the override, else the default.
    #[must_use]
    pub fn of(&self, metric: Metric) -> f64 {
        self.overrides.get(&metric).copied().unwrap_or_else(|| metric.default_tolerance())
    }
}

/// Where in a report a value is: all rows, or one slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Scope {
    All,
    Slice { column: String, value: Option<String> },
}

impl fmt::Display for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Scope::All => f.write_str("all"),
            Scope::Slice { column, value: Some(v) } => write!(f, "slice {column}={v:?}"),
            Scope::Slice { column, value: None } => write!(f, "slice {column} missing"),
        }
    }
}

/// One metric that moved: from the baseline's value to the report's.
#[derive(Clone, Debug, PartialEq)]
pub struct Change {
    pub metric: Metric,
    pub scope: Scope,
    pub baseline: Option<f64>,
    pub current: Option<f64>,
    pub tolerance: f64,
}

fn value(v: Option<f64>) -> String {
    v.map_or_else(|| "undefined".to_owned(), |x| x.to_string())
}

/// A difference to six decimals, without trailing zeros: `0.20000000000000007` is `0.2`. The values
/// themselves are printed exactly.
fn rounded(x: f64) -> String {
    let s = format!("{x:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".to_owned() } else { s.to_owned() }
}

impl fmt::Display for Change {
    /// `f1 (all): 0.7272727272727273 -> 0.6, worse by 0.127273 (tolerance 0.01)`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}): {} -> {}", self.metric, self.scope, value(self.baseline), value(self.current))?;
        match (self.baseline, self.current) {
            (Some(b), Some(c)) => {
                let worse = if self.metric.higher_is_better() { b - c } else { c - b };
                let (how, by) = if worse > 0.0 { ("worse", worse) } else { ("better", -worse) };
                write!(f, ", {how} by {} (tolerance {})", rounded(by), self.tolerance)
            }
            (Some(_), None) => write!(f, ", no longer defined (tolerance {})", self.tolerance),
            _ => Ok(()),
        }
    }
}

/// What the gate found for one model.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Verdict {
    /// The configuration fields that differ from the baseline's (the model id aside): the two
    /// can't be compared, and no metric was.
    pub mismatches: Vec<FileError>,
    /// The baseline's model id and the report's, when they differ: a retrained model, judged by its
    /// metrics.
    pub model_changed: Option<(String, String)>,
    /// Metrics worse than the baseline by more than their tolerance, or no longer defined.
    pub regressions: Vec<Change>,
    /// Metrics better than the baseline, or defined where the baseline's was not.
    pub improvements: Vec<Change>,
}

impl Verdict {
    /// Whether the report passes: comparable with the baseline, and no regression.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.mismatches.is_empty() && self.regressions.is_empty()
    }
}

/// Compares `current` with `baseline` under `tolerances`: the configuration first, then every
/// metric of [`METRICS`] for all rows and each slice.
///
/// Precision and F1 are not compared where there is no positive: they are 0 with a false positive
/// and undefined without one, so the first false positive would read as an improvement and the last
/// one gone as a regression. The false-positive rate says it right.
#[must_use]
pub fn compare(baseline: &ReportFile, current: &Report, tolerances: &Tolerances) -> Verdict {
    let mut verdict = Verdict::default();
    if let Err(errors) = baseline.check_matches(current) {
        verdict.mismatches = errors.into_iter().filter(|e| !matches!(e, FileError::Mismatch { which: "model", .. })).collect();
    }
    let base = &baseline.report;
    if base.model != current.model {
        verdict.model_changed = Some((base.model.clone(), current.model.clone()));
    }
    if !verdict.mismatches.is_empty() {
        return verdict;
    }
    // The slices matched, column and value, in order.
    let scopes = std::iter::once((Scope::All, &base.all, &current.all)).chain(
        base.slices
            .iter()
            .zip(&current.slices)
            .map(|(b, c)| (Scope::Slice { column: b.column.clone(), value: b.value.clone() }, &b.metrics, &c.metrics)),
    );
    for (scope, b, c) in scopes {
        let no_positives = b.positives == 0 && c.positives == 0;
        for &metric in METRICS {
            if no_positives && matches!(metric, Metric::Precision | Metric::F1) {
                continue;
            }
            let tolerance = tolerances.of(metric);
            let change = Change { metric, scope: scope.clone(), baseline: metric.of(b), current: metric.of(c), tolerance };
            match (change.baseline, change.current) {
                (Some(old), Some(new)) => {
                    let worse = if metric.higher_is_better() { old - new } else { new - old };
                    if worse > tolerance {
                        verdict.regressions.push(change);
                    } else if worse < 0.0 {
                        verdict.improvements.push(change);
                    }
                }
                (Some(_), None) => verdict.regressions.push(change),
                (None, Some(_)) => verdict.improvements.push(change),
                (None, None) => {}
            }
        }
    }
    verdict
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::{Config, Costs, Row, report};
    use super::*;

    const MODEL: &str = "sha256:e1af88531200e15485ee514ba1c1192ba693932e194202289e5409ed36ffab7f";
    const DATASET: &str = "sha256:a09649988c9df9e3356f8d70ea6497b566873d0f967be5c535a30c6555d269a9";

    fn baseline() -> ReportFile {
        let code = BTreeMap::from([("source".to_owned(), "code".to_owned())]);
        let empty = BTreeMap::new();
        let rows = [Row::new(2.0, "yes", &code), Row::new(0.5, "no", &code), Row::new(-1.0, "yes", &empty), Row::new(-3.0, "no", &empty)];
        let cfg = Config::new(MODEL, DATASET, "yes", 0.0).with_costs(Costs::new(1.0, 5.0)).with_slices(vec!["source".into()]);
        ReportFile::new(report(&rows, &cfg).expect("report"), 0, None, None).expect("file")
    }

    #[test]
    fn the_same_report_passes_with_nothing_to_say() {
        let b = baseline();
        assert_eq!(compare(&b, &b.report, &Tolerances::default()), Verdict::default());
    }

    #[test]
    fn worse_beyond_the_tolerance_fails_and_within_it_passes() {
        let b = baseline();
        let f1 = b.report.all.f1.expect("f1");
        let mut r = b.report.clone();
        r.all.f1 = Some(f1 - 0.02);
        let v = compare(&b, &r, &Tolerances::default());
        assert!(!v.passed());
        assert_eq!(v.regressions.len(), 1);
        let msg = v.regressions[0].to_string();
        assert!(msg.starts_with(&format!("f1 (all): {f1} -> {}, worse by ", f1 - 0.02)), "{msg}");
        assert!(msg.ends_with("(tolerance 0.01)"), "{msg}");

        r.all.f1 = Some(f1 - 0.005);
        let v = compare(&b, &r, &Tolerances::default());
        assert!(v.passed(), "{v:?}");
        assert_eq!(v.improvements, []);

        let loose = Tolerances::parse(br#"{"f1": 0.05}"#).expect("tolerances");
        r.all.f1 = Some(f1 - 0.02);
        assert!(compare(&b, &r, &loose).passed(), "a model's own tolerance");
    }

    #[test]
    fn lower_is_better_for_brier_and_cost() {
        let b = baseline();
        let mut r = b.report.clone();
        r.slices[0].metrics.calibration.brier = r.slices[0].metrics.calibration.brier.map(|x| x + 0.5);
        if let Some(c) = &mut r.all.cost {
            c.per_example = c.per_example.map(|x| x + 0.25);
        }
        let v = compare(&b, &r, &Tolerances::default());
        let named: Vec<String> = v.regressions.iter().map(|c| format!("{} ({})", c.metric, c.scope)).collect();
        assert_eq!(named, ["cost_per_example (all)", "brier (slice source missing)"]);

        let mut r = b.report.clone();
        r.all.calibration.brier = r.all.calibration.brier.map(|x| x - 0.1);
        let v = compare(&b, &r, &Tolerances::default());
        assert!(v.passed());
        assert_eq!(v.improvements.len(), 1);
        assert!(v.improvements[0].to_string().contains(", better by "), "{}", v.improvements[0]);
    }

    /// A slice of ordinary rows only: its first false positive is a regression, by the
    /// false-positive rate, and one fewer an improvement, though precision and F1 go from
    /// undefined to 0 and back.
    #[test]
    fn false_positives_are_judged_by_their_rate_where_there_is_no_positive() {
        let ordinary = BTreeMap::from([("group".to_owned(), "newcomer".to_owned())]);
        let empty = BTreeMap::new();
        let of = |margin: f64| {
            let rows = [Row::new(margin, "no", &ordinary), Row::new(-1.0, "no", &ordinary), Row::new(2.0, "yes", &empty)];
            report(&rows, &Config::new(MODEL, DATASET, "yes", 0.0).with_slices(vec!["group".into()])).expect("report")
        };
        let (clean, flagged) = (of(-0.5), of(0.5));
        let slice = |v: &[Change]| -> Vec<String> {
            v.iter().map(ToString::to_string).filter(|c| c.contains("newcomer") && !c.starts_with("brier")).collect()
        };
        let file = |r: &Report| ReportFile::new(r.clone(), 0, None, None).expect("file");

        let v = compare(&file(&clean), &flagged, &Tolerances::default());
        assert!(!v.passed());
        assert_eq!(slice(&v.regressions), ["false_positive_rate (slice group=\"newcomer\"): 0 -> 0.5, worse by 0.5 (tolerance 0.01)"]);
        assert_eq!(slice(&v.improvements), [""; 0]);

        let v = compare(&file(&flagged), &clean, &Tolerances::default());
        assert!(v.passed(), "{v:?}");
        assert_eq!(slice(&v.improvements), ["false_positive_rate (slice group=\"newcomer\"): 0.5 -> 0, better by 0.5 (tolerance 0.01)"]);
    }

    #[test]
    fn a_metric_that_is_no_longer_defined_is_a_regression() {
        let b = baseline();
        let mut r = b.report.clone();
        r.all.precision = None;
        let v = compare(&b, &r, &Tolerances::default());
        assert_eq!(v.regressions.len(), 1);
        assert!(v.regressions[0].to_string().contains("-> undefined, no longer defined"), "{}", v.regressions[0]);
    }

    #[test]
    fn a_retrained_model_is_judged_by_its_metrics() {
        let b = baseline();
        let mut r = b.report.clone();
        r.model = format!("sha256:{}", "0".repeat(64));
        let v = compare(&b, &r, &Tolerances::default());
        assert!(v.passed());
        assert_eq!(v.model_changed, Some((MODEL.to_owned(), r.model.clone())));
    }

    #[test]
    fn another_configuration_is_not_compared() {
        let b = baseline();
        let mut r = b.report.clone();
        r.threshold = 0.5;
        r.all.f1 = Some(0.0);
        let v = compare(&b, &r, &Tolerances::default());
        assert!(!v.passed());
        assert_eq!(v.mismatches, [FileError::Mismatch { which: "threshold", found: "0".into(), expected: "0.5".into() }]);
        assert!(v.regressions.is_empty(), "nothing compared");
    }

    #[test]
    fn differences_are_rounded_and_values_exact() {
        assert_eq!(rounded(0.200_000_000_000_000_07), "0.2");
        assert_eq!(rounded(0.066_666_666_666_666_65), "0.066667");
        assert_eq!(rounded(1.0), "1");
        assert_eq!(rounded(0.0), "0");
        let c = Change { metric: Metric::Recall, scope: Scope::All, baseline: Some(0.8), current: Some(0.6), tolerance: 0.01 };
        assert_eq!(c.to_string(), "recall (all): 0.8 -> 0.6, worse by 0.2 (tolerance 0.01)");
    }

    #[test]
    fn tolerances_files_are_checked() {
        assert_eq!(Tolerances::parse(b"{}").expect("empty"), Tolerances::default());
        let t = Tolerances::parse(br#"{"cost_per_example": 0.5, "roc_auc": 0}"#).expect("tolerances");
        assert_eq!((t.of(Metric::CostPerExample), t.of(Metric::RocAuc), t.of(Metric::F1)), (0.5, 0.0, 0.01));
        assert!(matches!(Tolerances::parse(br#"{"accuracy": 0.1}"#), Err(ToleranceError::UnknownMetric(n)) if n == "accuracy"));
        assert_eq!(Tolerances::parse(br#"{"f1": -0.1}"#), Err(ToleranceError::Bad { metric: Metric::F1 }));
        assert_eq!(Tolerances::parse(br#"{"f1": "0.1"}"#), Err(ToleranceError::Bad { metric: Metric::F1 }));
        assert!(matches!(Tolerances::parse(b"[0.1]"), Err(ToleranceError::Json(_))));
        for m in METRICS {
            assert_eq!(Metric::named(m.name()), Some(*m));
        }
    }
}
