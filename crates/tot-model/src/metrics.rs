//! Metrics for a binary decision model over scored rows: precision, recall, F1 and the
//! false-positive rate at a threshold, ROC and PR curves with their AUC, a reliability table and the
//! Brier score, and the cost of the errors at the threshold. Reported for all rows and per slice (a `meta` column), as text or
//! JSON. The rules, ties and undefined cases included, are docs/evals.md.
//!
//! The input is one [`Row`] per example: the model's margin, the example's label and its `meta`.
//! The caller scores the rows; `tot eval` does it with a [`StringModel`](crate::features::StringModel)
//! over a dataset.
//!
//! Every number is computed in one fixed order that does not depend on the order of the rows:
//! the rows are sorted by margin (descending, with [`f64::total_cmp`], `-0.0` read as `0.0`),
//! then by label, and every sum runs in that order. The ROC area is summed in integers. The
//! report of the same rows is the same bits on every run and every platform.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::math::logistic;

pub mod file;
pub mod gate;

/// The version of the report's shape ([`Report::version`]). Any change a reader of version 1 would
/// misread (a field renamed, removed or with a new meaning) is a new version.
pub const REPORT_VERSION: u32 = 1;

/// How many equal-width bins the reliability table has over `[0, 1]`.
pub const CALIBRATION_BINS: u32 = 10;

/// One scored example.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Row<'a> {
    /// The model's raw margin (log-odds). Must be finite.
    pub margin: f64,
    /// The example's label; it is positive when it equals [`Config::positive`].
    pub label: &'a str,
    /// The example's `meta`, read for the slice columns.
    pub meta: &'a BTreeMap<String, String>,
}

impl<'a> Row<'a> {
    /// A scored example.
    #[must_use]
    pub fn new(margin: f64, label: &'a str, meta: &'a BTreeMap<String, String>) -> Self {
        Self { margin, label, meta }
    }
}

/// What a false positive and a false negative each cost, in the caller's unit.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Costs {
    pub false_positive: f64,
    pub false_negative: f64,
}

impl Costs {
    /// The cost of one false positive and of one false negative.
    #[must_use]
    pub fn new(false_positive: f64, false_negative: f64) -> Self {
        Self { false_positive, false_negative }
    }
}

/// What to report on.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Config {
    /// The model's id, written into the report.
    pub model: String,
    /// The dataset's version id, written into the report.
    pub dataset: String,
    /// The label that counts as positive; every other label is negative.
    pub positive: String,
    /// The decision threshold on the margin: a row is predicted positive when
    /// `margin >= threshold`. Usually the model's `margin_threshold`.
    pub threshold: f64,
    /// The costs of the errors; the report has a cost section only when they are given.
    pub costs: Option<Costs>,
    /// The `meta` columns to slice by, reported in this order.
    pub slices: Vec<String>,
}

impl Config {
    /// A config with no costs and no slice columns; add them with [`Config::with_costs`] and
    /// [`Config::with_slices`].
    #[must_use]
    pub fn new(model: impl Into<String>, dataset: impl Into<String>, positive: impl Into<String>, threshold: f64) -> Self {
        Self { model: model.into(), dataset: dataset.into(), positive: positive.into(), threshold, costs: None, slices: Vec::new() }
    }

    /// Reports the cost of the errors too.
    #[must_use]
    pub fn with_costs(mut self, costs: Costs) -> Self {
        self.costs = Some(costs);
        self
    }

    /// Slices by these `meta` columns, reported in this order.
    #[must_use]
    pub fn with_slices(mut self, slices: Vec<String>) -> Self {
        self.slices = slices;
        self
    }
}

/// Why a report could not be made.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MetricsError {
    #[error("row {row}: the margin is not finite")]
    MarginNotFinite { row: usize },
    #[error("the threshold is not finite")]
    ThresholdNotFinite,
    #[error("the {which} cost {value} is not a finite number of 0 or more")]
    BadCost { which: &'static str, value: f64 },
    #[error("slice column {0:?} is given twice")]
    DuplicateSlice(String),
}

/// An eval report: one model on one dataset version, for all rows and per slice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Report {
    /// [`REPORT_VERSION`].
    pub version: u32,
    pub model: String,
    pub dataset: String,
    pub positive_label: String,
    /// On the margin scale.
    pub threshold: f64,
    pub costs: Option<Costs>,
    pub all: Metrics,
    /// Per column in [`Config::slices`] order, then per value: a missing value (`null`) first,
    /// then by the value's UTF-8 bytes.
    pub slices: Vec<Slice>,
}

/// The rows whose `meta[column]` is `value` (`None`: rows without the column).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Slice {
    pub column: String,
    pub value: Option<String>,
    pub metrics: Metrics,
}

/// The metrics of one set of rows. `None` (JSON `null`) is an undefined value: docs/evals.md says
/// when each one is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Metrics {
    pub examples: u64,
    pub positives: u64,
    pub negatives: u64,
    pub confusion: Confusion,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub f1: Option<f64>,
    pub roc: Roc,
    pub pr: Pr,
    pub calibration: Calibration,
    /// Present when the config gives costs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<Cost>,
}

impl Metrics {
    /// The share of the negatives predicted positive, `FP / negatives`: on a slice of ordinary
    /// texts, how many the model would wrongly flag. `None` when there is no negative. Computed
    /// from the counts, so the JSON report, which has them, has no field for it.
    #[must_use]
    pub fn false_positive_rate(&self) -> Option<f64> {
        ratio(self.confusion.false_positives, self.negatives)
    }
}

/// Counts at the threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Confusion {
    pub true_positives: u64,
    pub false_positives: u64,
    pub true_negatives: u64,
    pub false_negatives: u64,
}

/// The ROC curve, one point per distinct margin, highest first, after a start point at `(0, 0)`
/// whose threshold is `null` (above every margin). Empty, with `auc` `null`, when there is no
/// positive or no negative.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Roc {
    pub auc: Option<f64>,
    pub points: Vec<RocPoint>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RocPoint {
    /// Rows with `margin >= threshold` are predicted positive; `null` for the start point.
    pub threshold: Option<f64>,
    pub false_positive_rate: f64,
    pub true_positive_rate: f64,
}

/// The precision–recall curve, one point per distinct margin, highest first, after a start point
/// at recall 0 with the first point's precision, threshold `null`. Empty, with `auc` `null`, when
/// there is no positive.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Pr {
    pub auc: Option<f64>,
    pub points: Vec<PrPoint>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PrPoint {
    pub threshold: Option<f64>,
    pub recall: f64,
    pub precision: f64,
}

/// The reliability table and the Brier score, on `logistic(margin)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Calibration {
    /// `None` when there are no rows.
    pub brier: Option<f64>,
    /// [`CALIBRATION_BINS`] bins, lowest first.
    pub bins: Vec<Bin>,
}

/// Rows with `lower <= p < upper` (`p <= 1` for the last bin).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Bin {
    pub lower: f64,
    pub upper: f64,
    pub count: u64,
    /// The mean of `p` over the bin; `None` when empty.
    pub mean_predicted: Option<f64>,
    /// The share of positives in the bin; `None` when empty.
    pub observed_rate: Option<f64>,
}

/// The cost of the errors at the threshold.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Cost {
    /// `false_positive * FP + false_negative * FN`.
    pub total: f64,
    /// `total / examples`; `None` when there are no rows.
    pub per_example: Option<f64>,
}

/// A row reduced to what the metrics read: the margin (`-0.0` made `0.0`) and whether it is
/// positive.
type Scored = (f64, bool);

/// Builds the report of `rows` under `config`.
pub fn report(rows: &[Row<'_>], config: &Config) -> Result<Report, MetricsError> {
    if !config.threshold.is_finite() {
        return Err(MetricsError::ThresholdNotFinite);
    }
    if let Some(c) = config.costs {
        for (which, value) in [("false-positive", c.false_positive), ("false-negative", c.false_negative)] {
            if !value.is_finite() || value < 0.0 {
                return Err(MetricsError::BadCost { which, value });
            }
        }
    }
    for (i, column) in config.slices.iter().enumerate() {
        if config.slices[..i].contains(column) {
            return Err(MetricsError::DuplicateSlice(column.clone()));
        }
    }
    let mut order: Vec<(Scored, usize)> = Vec::with_capacity(rows.len());
    for (i, row) in rows.iter().enumerate() {
        if !row.margin.is_finite() {
            return Err(MetricsError::MarginNotFinite { row: i });
        }
        // `+ 0.0` turns `-0.0` into `0.0`, so the two are one score.
        order.push(((row.margin + 0.0, row.label == config.positive), i));
    }
    // Highest margin first; among equal margins negatives first. Rows that compare equal here
    // add identical terms, so the order of the input cannot change a sum.
    order.sort_by(|((a, pa), _), ((b, pb), _)| b.total_cmp(a).then(pa.cmp(pb)));

    let all: Vec<Scored> = order.iter().map(|(s, _)| *s).collect();
    let mut slices = Vec::new();
    for column in &config.slices {
        let mut groups: BTreeMap<Option<&str>, Vec<Scored>> = BTreeMap::new();
        for (s, i) in &order {
            groups.entry(rows[*i].meta.get(column).map(String::as_str)).or_default().push(*s);
        }
        for (value, scored) in groups {
            slices.push(Slice {
                column: column.clone(),
                value: value.map(str::to_owned),
                metrics: metrics(&scored, config.threshold, config.costs),
            });
        }
    }
    Ok(Report {
        version: REPORT_VERSION,
        model: config.model.clone(),
        dataset: config.dataset.clone(),
        positive_label: config.positive.clone(),
        threshold: config.threshold,
        costs: config.costs,
        all: metrics(&all, config.threshold, config.costs),
        slices,
    })
}

fn count(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

fn ratio(a: u64, b: u64) -> Option<f64> {
    (b > 0).then_some(a as f64 / b as f64)
}

/// The metrics of rows already in report order (margin descending, negatives first in a tie).
fn metrics(rows: &[Scored], threshold: f64, costs: Option<Costs>) -> Metrics {
    let examples = count(rows.len());
    let positives = count(rows.iter().filter(|(_, p)| *p).count());
    let negatives = examples - positives;
    let mut c = Confusion { true_positives: 0, false_positives: 0, true_negatives: 0, false_negatives: 0 };
    for &(m, p) in rows {
        match (m >= threshold, p) {
            (true, true) => c.true_positives += 1,
            (true, false) => c.false_positives += 1,
            (false, false) => c.true_negatives += 1,
            (false, true) => c.false_negatives += 1,
        }
    }
    let (tp, fp, fn_) = (c.true_positives, c.false_positives, c.false_negatives);
    let cost = costs.map(|k| {
        let total = k.false_positive * fp as f64 + k.false_negative * fn_ as f64;
        Cost { total, per_example: (examples > 0).then_some(total / examples as f64) }
    });
    Metrics {
        examples,
        positives,
        negatives,
        confusion: c,
        precision: ratio(tp, tp + fp),
        recall: ratio(tp, positives),
        f1: ratio(2 * tp, 2 * tp + fp + fn_),
        roc: roc(rows, positives, negatives),
        pr: pr(rows, positives),
        calibration: calibration(rows),
        cost,
    }
}

/// The rows grouped by margin, highest first: `(margin, positives, negatives)` per group.
fn groups(rows: &[Scored]) -> Vec<(f64, u64, u64)> {
    let mut out: Vec<(f64, u64, u64)> = Vec::new();
    for &(m, p) in rows {
        match out.last_mut() {
            // `-0.0` was made `0.0`, so equal margins have equal bits.
            Some((last, pos, neg)) if last.total_cmp(&m).is_eq() => {
                if p {
                    *pos += 1;
                } else {
                    *neg += 1;
                }
            }
            _ => out.push((m, u64::from(p), u64::from(!p))),
        }
    }
    out
}

/// Trapezoids over the grouped points; a tied group is one diagonal step, which counts each
/// positive–negative tie as half a win. Twice the area times `P * N` is an integer, so it is summed
/// exactly and divided once.
fn roc(rows: &[Scored], positives: u64, negatives: u64) -> Roc {
    if positives == 0 || negatives == 0 {
        return Roc { auc: None, points: Vec::new() };
    }
    let mut points = vec![RocPoint { threshold: None, false_positive_rate: 0.0, true_positive_rate: 0.0 }];
    let (mut tp, mut fp, mut twice_area) = (0u64, 0u64, 0u128);
    for (m, gp, gn) in groups(rows) {
        let before = tp;
        tp += gp;
        fp += gn;
        twice_area += u128::from(gn) * u128::from(before + tp);
        points.push(RocPoint {
            threshold: Some(m),
            false_positive_rate: fp as f64 / negatives as f64,
            true_positive_rate: tp as f64 / positives as f64,
        });
    }
    let auc = twice_area as f64 / (2 * u128::from(positives) * u128::from(negatives)) as f64;
    Roc { auc: Some(auc), points }
}

/// Trapezoids over the grouped points, from recall 0 at the first point's precision.
fn pr(rows: &[Scored], positives: u64) -> Pr {
    if positives == 0 {
        return Pr { auc: None, points: Vec::new() };
    }
    let groups = groups(rows);
    let mut points = Vec::with_capacity(groups.len() + 1);
    let (mut tp, mut fp, mut sum) = (0u64, 0u64, 0.0f64);
    let mut last_precision = None;
    for (m, gp, gn) in groups {
        let before = tp;
        tp += gp;
        fp += gn;
        // `tp + fp > 0`: every group has a row.
        let precision = tp as f64 / (tp + fp) as f64;
        let prev = *last_precision.get_or_insert(precision);
        if points.is_empty() {
            points.push(PrPoint { threshold: None, recall: 0.0, precision });
        }
        sum += (tp - before) as f64 * (prev + precision);
        points.push(PrPoint { threshold: Some(m), recall: tp as f64 / positives as f64, precision });
        last_precision = Some(precision);
    }
    Pr { auc: Some(sum / (2 * positives) as f64), points }
}

/// Which bin `p` falls in: how many inner edges `i / bins` it is at or above.
fn bin_of(p: f64) -> usize {
    (1..CALIBRATION_BINS).filter(|i| p >= f64::from(*i) / f64::from(CALIBRATION_BINS)).count()
}

fn calibration(rows: &[Scored]) -> Calibration {
    let n = CALIBRATION_BINS as usize;
    let (mut counts, mut sums, mut hits) = (vec![0u64; n], vec![0.0f64; n], vec![0u64; n]);
    let mut squared = 0.0f64;
    for &(m, positive) in rows {
        let p = logistic(m);
        let y = if positive { 1.0 } else { 0.0 };
        squared += (p - y) * (p - y);
        let b = bin_of(p);
        counts[b] += 1;
        sums[b] += p;
        hits[b] += u64::from(positive);
    }
    let bins = (0..CALIBRATION_BINS)
        .zip(counts.iter().zip(&sums).zip(&hits))
        .map(|(i, ((&count, &sum), &hit))| Bin {
            lower: f64::from(i) / f64::from(CALIBRATION_BINS),
            upper: f64::from(i + 1) / f64::from(CALIBRATION_BINS),
            count,
            mean_predicted: (count > 0).then_some(sum / count as f64),
            observed_rate: ratio(hit, count),
        })
        .collect();
    Calibration { brier: (!rows.is_empty()).then_some(squared / rows.len() as f64), bins }
}

impl Report {
    /// The report as pretty JSON, ending in a newline. Field order is the structs' order; numbers
    /// are the shortest decimal that reads back to the same `f64`.
    pub fn to_json(&self) -> String {
        // Serializing these structs has no map with non-string keys and no failing `Serialize`.
        let mut s = serde_json::to_string_pretty(self).unwrap_or_default();
        s.push('\n');
        s
    }

    /// The report as text for a reader: the metrics without the curve points, six decimals.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "tot eval report, version {}", self.version);
        let _ = writeln!(out, "model:      {}", self.model);
        let _ = writeln!(out, "dataset:    {}", self.dataset);
        let _ = writeln!(out, "positive:   {}", self.positive_label);
        let _ = writeln!(out, "threshold:  {} (margin)", self.threshold);
        if let Some(c) = self.costs {
            let _ = writeln!(out, "costs:      false positive {}, false negative {}", c.false_positive, c.false_negative);
        }
        out.push('\n');
        text_metrics(&mut out, "all", &self.all);
        for s in &self.slices {
            let name = match &s.value {
                Some(v) => format!("slice {}={v:?}", s.column),
                None => format!("slice {} missing", s.column),
            };
            out.push('\n');
            text_metrics(&mut out, &name, &s.metrics);
        }
        out
    }
}

fn num(v: Option<f64>) -> String {
    v.map_or_else(|| "undefined".to_owned(), |v| format!("{v:.6}"))
}

fn text_metrics(out: &mut String, name: &str, m: &Metrics) {
    let c = &m.confusion;
    let _ = writeln!(out, "{name}: {} examples, {} positive, {} negative", m.examples, m.positives, m.negatives);
    let _ =
        writeln!(out, "  confusion:  TP {}  FP {}  TN {}  FN {}", c.true_positives, c.false_positives, c.true_negatives, c.false_negatives);
    let _ = writeln!(out, "  precision:  {}", num(m.precision));
    let _ = writeln!(out, "  recall:     {}", num(m.recall));
    let _ = writeln!(out, "  F1:         {}", num(m.f1));
    let _ = writeln!(out, "  FP rate:    {}", num(m.false_positive_rate()));
    let _ = writeln!(out, "  ROC AUC:    {}", num(m.roc.auc));
    let _ = writeln!(out, "  PR AUC:     {}", num(m.pr.auc));
    let _ = writeln!(out, "  Brier:      {}", num(m.calibration.brier));
    if let Some(cost) = m.cost {
        let _ = writeln!(out, "  cost:       total {:.6}, per example {}", cost.total, num(cost.per_example));
    }
    let _ = writeln!(out, "  reliability (p = logistic(margin)):");
    for b in &m.calibration.bins {
        let close = if b.upper >= 1.0 { ']' } else { ')' };
        let _ = writeln!(
            out,
            "    [{:.1}, {:.1}{close}  n {:>4}  mean p {:>10}  observed {:>10}",
            b.lower,
            b.upper,
            b.count,
            num(b.mean_predicted),
            num(b.observed_rate)
        );
    }
}

#[cfg(test)]
mod props;

#[cfg(test)]
mod tests;
