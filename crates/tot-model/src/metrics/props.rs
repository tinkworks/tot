//! Property tests (tear-pbt): a report over finite rows is deterministic, independent of
//! row order, and keeps the metrics' identities (confusion sums, exact ratios, calibration
//! bins, costs); bad numbers are refused, never panicked on; and a report file round-trips
//! through its JSON. A failure prints a `PBT_REPLAY=tpbt2_...` line that replays it.

use std::collections::BTreeMap;

use tear_pbt::prelude::*;
use tear_pbt::property;

use super::file::ReportFile;
use super::{CALIBRATION_BINS, Config, Costs, Metrics, MetricsError, Row, report};

/// Format-valid ids: `ReportFile::new` checks the shape, the metrics do not read them.
const MODEL_ID: &str = "sha256:e1af88531200e15485ee514ba1c1192ba693932e194202289e5409ed36ffab7f";
const DATASET_ID: &str = "sha256:a09649988c9df9e3356f8d70ea6497b566873d0f967be5c535a30c6555d269a9";

/// One generated row, owned: a margin, a label pick, and (column pick, value pick) pairs.
type Part = (f64, usize, Vec<(usize, usize)>);

fn owned(parts: &[Part]) -> Vec<(f64, String, BTreeMap<String, String>)> {
    const LABELS: [&str; 3] = ["spam", "ham", "other"];
    const COLUMNS: [&str; 2] = ["source", "kind"];
    const VALUES: [&str; 3] = ["code", "docs", "api"];
    parts
        .iter()
        .map(|(margin, pick, entries)| {
            let mut meta = BTreeMap::new();
            for (column, value) in entries {
                meta.insert(COLUMNS[*column].to_owned(), VALUES[*value].to_owned());
            }
            (*margin, LABELS[*pick].to_owned(), meta)
        })
        .collect()
}

fn rows(owned: &[(f64, String, BTreeMap<String, String>)]) -> Vec<Row<'_>> {
    owned.iter().map(|(margin, label, meta)| Row::new(*margin, label, meta)).collect()
}

/// The identities every `Metrics` must keep, checked the same way `metrics()` computes them.
fn check_metrics(m: &Metrics, costs: Option<Costs>) {
    let c = &m.confusion;
    prop_assert_eq!(m.examples, m.positives + m.negatives);
    prop_assert_eq!(c.true_positives + c.false_positives + c.true_negatives + c.false_negatives, m.examples);
    prop_assert_eq!(c.true_positives + c.false_negatives, m.positives);
    prop_assert_eq!(c.false_positives + c.true_negatives, m.negatives);
    let ratio = |a: u64, b: u64| (b > 0).then_some(a as f64 / b as f64);
    prop_assert_eq!(m.precision, ratio(c.true_positives, c.true_positives + c.false_positives));
    prop_assert_eq!(m.recall, ratio(c.true_positives, m.positives));
    prop_assert_eq!(m.f1, ratio(2 * c.true_positives, 2 * c.true_positives + c.false_positives + c.false_negatives));
    for v in [m.precision, m.recall, m.f1, m.roc.auc, m.pr.auc, m.calibration.brier].into_iter().flatten() {
        prop_assert!(v.is_finite() && (0.0..=1.0).contains(&v), "{v} is a rate, area or Brier score");
    }
    prop_assert_eq!(m.calibration.bins.len(), usize::try_from(CALIBRATION_BINS).unwrap_or(0));
    prop_assert_eq!(m.calibration.bins.iter().map(|b| b.count).sum::<u64>(), m.examples);
    prop_assert_eq!(m.calibration.brier.is_some(), m.examples > 0);
    match (costs, &m.cost) {
        (None, None) => {}
        (Some(k), Some(cost)) => {
            let total = k.false_positive * c.false_positives as f64 + k.false_negative * c.false_negatives as f64;
            prop_assert_eq!(cost.total.to_bits(), total.to_bits());
            prop_assert!(cost.total.is_finite() && cost.total >= 0.0);
            prop_assert_eq!(cost.per_example.is_some(), m.examples > 0);
        }
        _ => prop_assert!(false, "the cost section is present exactly when costs are given"),
    }
    for w in m.roc.points.windows(2) {
        prop_assert!(w[1].false_positive_rate >= w[0].false_positive_rate);
        prop_assert!(w[1].true_positive_rate >= w[0].true_positive_rate);
        prop_assert!((0.0..=1.0).contains(&w[1].false_positive_rate) && (0.0..=1.0).contains(&w[1].true_positive_rate));
    }
    for w in m.pr.points.windows(2) {
        prop_assert!(w[1].recall >= w[0].recall);
        prop_assert!((0.0..=1.0).contains(&w[1].precision));
    }
}

/// Finite rows: the report is built, deterministic, the same for the rows reversed, and
/// every `Metrics` in it keeps its identities; each slice column partitions the rows.
#[test]
fn finite_rows_report_deterministically_in_any_order() {
    let row = gens::tuple((
        gens::f64_range(-8.0..=8.0),
        gens::usize_range(0..=2usize),
        gens::vec(gens::tuple((gens::usize_range(0..=1usize), gens::usize_range(0..=2usize))), 0..=2),
    ));
    let input = (
        gens::vec(row, 0..=24),
        gens::f64_range(-2.0..=2.0),
        gens::usize_range(0..=1usize),
        gens::f64_range(0.0..=5.0),
        gens::f64_range(0.0..=5.0),
        gens::usize_range(0..=2usize),
    );
    property(input, |cx, (parts, threshold, use_costs, fp, fn_, slice_pick): (Vec<Part>, f64, usize, f64, f64, usize)| {
        let owned = owned(&parts);
        let rows = rows(&owned);
        let mut config = Config::new(MODEL_ID, DATASET_ID, "spam", threshold);
        if use_costs == 1 {
            config = config.with_costs(Costs::new(fp, fn_));
            cx.collect("costs");
        }
        config = config.with_slices(match slice_pick {
            0 => Vec::new(),
            1 => vec!["source".to_owned()],
            _ => vec!["source".to_owned(), "kind".to_owned()],
        });
        if slice_pick > 0 {
            cx.collect("slices");
        }
        if rows.is_empty() {
            cx.collect("empty");
        }
        let first = match report(&rows, &config) {
            Ok(r) => r,
            Err(e) => {
                prop_assert!(false, "finite input refused: {e}");
                return;
            }
        };
        prop_assert_eq!(&report(&rows, &config).expect("deterministic"), &first);
        let mut reversed = rows.clone();
        reversed.reverse();
        prop_assert_eq!(&report(&reversed, &config).expect("any order"), &first, "row order does not matter");
        check_metrics(&first.all, config.costs);
        for slice in &first.slices {
            check_metrics(&slice.metrics, config.costs);
        }
        for column in &config.slices {
            let total: u64 = first.slices.iter().filter(|s| &s.column == column).map(|s| s.metrics.examples).sum();
            prop_assert_eq!(total, first.all.examples, "the {column} slices partition the rows");
        }
    })
    .check();
}

/// Non-finite margins, thresholds and costs, and negative costs, are refused — and valid
/// input is accepted: the two must agree, with no panic either way.
#[test]
fn bad_numbers_are_refused_not_panicked_on() {
    let wild = gens::frequency([
        (1, gens::constant(f64::NAN)),
        (1, gens::constant(f64::INFINITY)),
        (1, gens::constant(f64::NEG_INFINITY)),
        (2, gens::f64_range(-8.0..=8.0)),
    ]);
    let cost = gens::frequency([(3, gens::f64_range(0.0..=5.0)), (1, gens::constant(-1.0)), (1, gens::constant(f64::NAN))]);
    let row = gens::tuple((
        wild.clone(),
        gens::usize_range(0..=2usize),
        gens::vec(gens::tuple((gens::usize_range(0..=1usize), gens::usize_range(0..=2usize))), 0..=2),
    ));
    let input = (gens::vec(row, 0..=12), wild.clone(), gens::usize_range(0..=1usize), cost.clone(), cost);
    property(input, |_cx, (parts, threshold, use_costs, fp, fn_): (Vec<Part>, f64, usize, f64, f64)| {
        let owned = owned(&parts);
        let rows = rows(&owned);
        let mut config = Config::new(MODEL_ID, DATASET_ID, "spam", threshold);
        if use_costs == 1 {
            config = config.with_costs(Costs::new(fp, fn_));
        }
        let costs_ok = use_costs == 0 || (fp.is_finite() && fn_.is_finite() && fp >= 0.0 && fn_ >= 0.0);
        let valid = parts.iter().all(|(m, _, _)| m.is_finite()) && threshold.is_finite() && costs_ok;
        match report(&rows, &config) {
            Ok(_) => prop_assert!(valid, "invalid input accepted"),
            Err(_) => prop_assert!(!valid, "valid input refused"),
        }
        let dup = Config::new(MODEL_ID, DATASET_ID, "spam", 0.0).with_slices(vec!["source".to_owned(), "source".to_owned()]);
        prop_assert_eq!(report(&rows, &dup), Err(MetricsError::DuplicateSlice("source".to_owned())));
    })
    .check();
}

/// A report file made from a generated report parses back to itself, and matches itself.
#[test]
fn a_report_file_round_trips() {
    let row = gens::tuple((
        gens::f64_range(-8.0..=8.0),
        gens::usize_range(0..=2usize),
        gens::vec(gens::tuple((gens::usize_range(0..=1usize), gens::usize_range(0..=2usize))), 0..=2),
    ));
    property(gens::vec(row, 0..=16), |cx, parts: Vec<Part>| {
        let owned = owned(&parts);
        let rows = rows(&owned);
        let config = Config::new(MODEL_ID, DATASET_ID, "spam", 0.0).with_costs(Costs::new(1.0, 5.0)).with_slices(vec!["source".to_owned()]);
        let report = match report(&rows, &config) {
            Ok(r) => r,
            Err(e) => {
                prop_assert!(false, "finite rows refused: {e}");
                return;
            }
        };
        let file = match ReportFile::new(
            report.clone(),
            1_765_800_000,
            Some("0123456789abcdef0123456789abcdef01234567".to_owned()),
            Some(false),
        ) {
            Ok(f) => f,
            Err(e) => {
                prop_assert!(false, "a finite report refused as a file: {e}");
                return;
            }
        };
        prop_assert_eq!(ReportFile::parse(file.to_json().as_bytes()), Ok(file.clone()));
        prop_assert_eq!(file.check_matches(&report), Ok(()));
        cx.collect("round-tripped");
    })
    .check();
}
