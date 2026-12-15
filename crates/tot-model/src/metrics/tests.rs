//! The metrics against values worked out by hand, the undefined cases, slicing, the golden report
//! of the toy model, and a property test of the AUCs.

use std::collections::BTreeMap;

use serde::Deserialize;
use tear_pbt::prelude::*;
use tear_pbt::property;

use super::*;
use crate::math::exp;
use crate::toy::{TOY, TOY_ID};
use crate::{Limits, ModelId, load};

const POS: &str = "yes";
const NEG: &str = "no";

fn no_meta() -> &'static BTreeMap<String, String> {
    static EMPTY: BTreeMap<String, String> = BTreeMap::new();
    &EMPTY
}

/// Rows with no `meta`: `(margin, positive)`.
fn rows(scored: &[(f64, bool)]) -> Vec<Row<'static>> {
    scored.iter().map(|&(margin, p)| Row { margin, label: if p { POS } else { NEG }, meta: no_meta() }).collect()
}

fn config(threshold: f64) -> Config {
    Config {
        model: "sha256:model".into(),
        dataset: "sha256:dataset".into(),
        positive: POS.into(),
        threshold,
        costs: None,
        slices: Vec::new(),
    }
}

fn all(scored: &[(f64, bool)], threshold: f64) -> Metrics {
    report(&rows(scored), &config(threshold)).expect("report").all
}

fn close(got: Option<f64>, want: f64) {
    let got = got.expect("defined");
    assert!((got - want).abs() <= 1e-15, "got {got}, want {want}");
}

/// Six rows, margins 3 to -2, alternating positive and negative, threshold 0.5:
///
/// ```text
/// margin  3  2  1  0 -1 -2
/// label   +  -  +  -  +  -        P = 3, N = 3
/// ```
///
/// - Predicted positive: margins 3, 2, 1. TP = 2 (3, 1), FP = 1 (2), FN = 1 (-1), TN = 2.
/// - Precision 2/3, recall 2/3, F1 = 2·2 / (2·2 + 1 + 1) = 2/3.
/// - ROC, highest first, as (FP, TP): (0,0) (0,1) (1,1) (1,2) (2,2) (2,3) (3,3). Each negative adds
///   a trapezoid of width 1 and heights TP before and after: 1·(1+1) + 1·(2+2) + 1·(3+3) = 12, twice
///   the area in counts, so AUC = 12 / (2·3·3) = 2/3. Checked by pairs: the positive at 3 beats 3
///   negatives, at 1 beats 2, at -1 beats 1: 6 of 9.
/// - PR, as (recall, precision): start (0, 1), then (1/3, 1) (1/3, 1/2) (2/3, 2/3) (2/3, 1/2)
///   (1, 3/5) (1, 1/2). Only the positives move recall, each by 1/3:
///   1/3·(1+1)/2 + 1/3·(1/2+2/3)/2 + 1/3·(1/2+3/5)/2 = (2 + 7/6 + 11/10) / 6 = (64/15) / 6 = 32/45.
/// - Costs 1 per false positive and 5 per false negative: 1·1 + 5·1 = 6 in all, 6/6 = 1 per example.
#[test]
fn six_rows_worked_by_hand() {
    let scored = [(3.0, true), (2.0, false), (1.0, true), (0.0, false), (-1.0, true), (-2.0, false)];
    let mut cfg = config(0.5);
    cfg.costs = Some(Costs { false_positive: 1.0, false_negative: 5.0 });
    let m = report(&rows(&scored), &cfg).expect("report").all;
    assert_eq!((m.examples, m.positives, m.negatives), (6, 3, 3));
    assert_eq!(m.confusion, Confusion { true_positives: 2, false_positives: 1, true_negatives: 2, false_negatives: 1 });
    assert_eq!(m.precision, Some(2.0 / 3.0));
    assert_eq!(m.recall, Some(2.0 / 3.0));
    assert_eq!(m.f1, Some(2.0 / 3.0));
    assert_eq!(m.roc.auc, Some(2.0 / 3.0), "12 / 18 and 2 / 3 round to the same double");
    let roc: Vec<(Option<f64>, f64, f64)> =
        m.roc.points.iter().map(|p| (p.threshold, p.false_positive_rate, p.true_positive_rate)).collect();
    let (third, two_thirds) = (1.0 / 3.0, 2.0 / 3.0);
    assert_eq!(
        roc,
        vec![
            (None, 0.0, 0.0),
            (Some(3.0), 0.0, third),
            (Some(2.0), third, third),
            (Some(1.0), third, two_thirds),
            (Some(0.0), two_thirds, two_thirds),
            (Some(-1.0), two_thirds, 1.0),
            (Some(-2.0), 1.0, 1.0),
        ]
    );
    close(m.pr.auc, 32.0 / 45.0);
    let pr: Vec<(f64, f64)> = m.pr.points.iter().map(|p| (p.recall, p.precision)).collect();
    assert_eq!(pr, vec![(0.0, 1.0), (third, 1.0), (third, 0.5), (two_thirds, two_thirds), (two_thirds, 0.5), (1.0, 0.6), (1.0, 0.5)]);
    assert_eq!(m.cost, Some(Cost { total: 6.0, per_example: Some(1.0) }));
}

/// Four rows on margins `ln 3`, `ln 3`, `0`, `-ln 3`, whose probabilities are 3/4, 3/4, 1/2, 1/4:
///
/// - Brier: positive at 3/4: (1/4)² = 1/16; negative at 3/4: (3/4)² = 9/16; positive at 1/2: 1/4;
///   negative at 1/4: 1/16. Sum 15/16, mean 15/64 = 0.234375.
/// - Reliability: bin 7 ([0.7, 0.8)) holds the two at 3/4, mean 3/4, one positive of two: 1/2; bin 5
///   holds 1/2, observed 1; bin 2 holds 1/4, observed 0. The other seven bins are empty.
/// - ROC: the tie at `ln 3` is one diagonal step from (0,0) to (1,1), area 1·(0+1); the negative
///   at `-ln 3` adds 1·(2+2): 5 / (2·2·2) = 0.625. By pairs: the tie is half a win, so 2.5 of 4.
#[test]
fn brier_and_reliability_worked_by_hand() {
    let ln3 = 3.0f64.ln();
    let m = all(&[(ln3, true), (ln3, false), (0.0, true), (-ln3, false)], 0.0);
    close(m.calibration.brier, 15.0 / 64.0);
    assert_eq!(m.calibration.bins.len(), 10);
    let counts: Vec<u64> = m.calibration.bins.iter().map(|b| b.count).collect();
    assert_eq!(counts, vec![0, 0, 1, 0, 0, 1, 0, 2, 0, 0]);
    let b = |i: usize| m.calibration.bins[i];
    close(b(7).mean_predicted, 0.75);
    assert_eq!(b(7).observed_rate, Some(0.5));
    assert_eq!(b(5).mean_predicted, Some(0.5));
    assert_eq!(b(5).observed_rate, Some(1.0));
    close(b(2).mean_predicted, 0.25);
    assert_eq!(b(2).observed_rate, Some(0.0));
    assert_eq!((b(0).mean_predicted, b(0).observed_rate), (None, None));
    assert_eq!((b(3).lower, b(3).upper), (0.3, 0.4), "edges are i / 10, printed as written");
    assert_eq!(m.roc.auc, Some(0.625));
}

#[test]
fn a_tie_between_classes_counts_half() {
    // (FP, TP): (0,0) → the tie at 1 → (1,1) → (2,1). Twice the area: 1·(0+1) + 1·(1+1) = 3; 3/4.
    assert_eq!(all(&[(1.0, true), (1.0, false), (0.0, false)], 0.0).roc.auc, Some(0.75));
    // `-0.0` and `0.0` are one score.
    let m = all(&[(0.0, true), (-0.0, false)], 0.0);
    assert_eq!(m.roc.auc, Some(0.5));
    assert_eq!(m.roc.points.len(), 2);
}

#[test]
fn no_rows_leaves_every_rate_undefined() {
    let mut cfg = config(0.0);
    cfg.costs = Some(Costs { false_positive: 1.0, false_negative: 1.0 });
    let m = report(&[], &cfg).expect("report").all;
    assert_eq!((m.examples, m.positives, m.negatives), (0, 0, 0));
    assert_eq!((m.precision, m.recall, m.f1), (None, None, None));
    assert_eq!((m.roc.auc, m.pr.auc, m.calibration.brier), (None, None, None));
    assert!(m.roc.points.is_empty() && m.pr.points.is_empty());
    assert!(m.calibration.bins.iter().all(|b| b.count == 0 && b.mean_predicted.is_none()));
    assert_eq!(m.cost, Some(Cost { total: 0.0, per_example: None }));
}

/// No positives: recall and both curves are undefined. One false positive at threshold 0.5:
/// precision 0/1 = 0, F1 = 0 / (0 + 1 + 0) = 0.
#[test]
fn no_positives() {
    let m = all(&[(1.0, false), (0.0, false)], 0.5);
    assert_eq!((m.precision, m.recall, m.f1), (Some(0.0), None, Some(0.0)));
    assert_eq!((m.roc.auc, m.pr.auc), (None, None));
    assert!(m.roc.points.is_empty() && m.pr.points.is_empty());
    assert!(m.calibration.brier.is_some());
    // Nothing predicted positive either: precision and F1 are 0/0 too.
    let m = all(&[(0.0, false)], 0.5);
    assert_eq!((m.precision, m.recall, m.f1), (None, None, None));
}

/// No negatives: ROC is undefined; precision is 1 at every threshold, so PR AUC is 1. At 0.5,
/// TP = 1 and FN = 1: recall 1/2, F1 = 2 / (2 + 0 + 1) = 2/3.
#[test]
fn no_negatives() {
    let m = all(&[(1.0, true), (0.0, true)], 0.5);
    assert_eq!((m.precision, m.recall, m.f1), (Some(1.0), Some(0.5), Some(2.0 / 3.0)));
    assert_eq!(m.roc.auc, None);
    assert_eq!(m.pr.auc, Some(1.0));
}

/// Every margin equal: one group, so ROC is the diagonal (AUC exactly 1/2) and PR is flat at the
/// share of positives, 1/3 (the trapezoid (0, 1/3) to (1, 1/3)). At a threshold equal to the
/// margin, every row is predicted positive.
#[test]
fn all_scores_equal() {
    let m = all(&[(0.7, true), (0.7, false), (0.7, false)], 0.7);
    assert_eq!(m.roc.auc, Some(0.5));
    assert_eq!(m.pr.auc, Some(1.0 / 3.0));
    assert_eq!(m.roc.points.len(), 2);
    assert_eq!(m.confusion, Confusion { true_positives: 1, false_positives: 2, true_negatives: 0, false_negatives: 0 });
}

#[test]
fn bad_input_is_an_error() {
    let r = rows(&[(0.0, true), (f64::NAN, false)]);
    assert_eq!(report(&r, &config(0.0)), Err(MetricsError::MarginNotFinite { row: 1 }));
    let r = rows(&[(f64::INFINITY, true)]);
    assert_eq!(report(&r, &config(0.0)), Err(MetricsError::MarginNotFinite { row: 0 }));
    assert_eq!(report(&[], &config(f64::NAN)), Err(MetricsError::ThresholdNotFinite));
    let mut cfg = config(0.0);
    cfg.costs = Some(Costs { false_positive: -1.0, false_negative: 1.0 });
    assert_eq!(report(&[], &cfg), Err(MetricsError::BadCost { which: "false-positive", value: -1.0 }));
    cfg.costs = Some(Costs { false_positive: 1.0, false_negative: f64::INFINITY });
    assert!(matches!(report(&[], &cfg), Err(MetricsError::BadCost { which: "false-negative", .. })));
    let mut cfg = config(0.0);
    cfg.slices = vec!["a".into(), "b".into(), "a".into()];
    assert_eq!(report(&[], &cfg), Err(MetricsError::DuplicateSlice("a".into())));
}

/// The order of the rows changes nothing, to the bit.
#[test]
fn row_order_does_not_change_the_report() {
    let scored: Vec<(f64, bool)> = (0..40).map(|i| (f64::from(i % 7) * 0.3 - 1.0 + f64::from(i) * 1e-3, i % 3 == 0)).collect();
    let mut cfg = config(0.1);
    cfg.costs = Some(Costs { false_positive: 0.1, false_negative: 0.7 });
    let want = report(&rows(&scored), &cfg).expect("report").to_json();
    let mut reversed = scored.clone();
    reversed.reverse();
    assert_eq!(report(&rows(&reversed), &cfg).expect("report").to_json(), want);
    let mut rotated = scored.clone();
    rotated.rotate_left(17);
    assert_eq!(report(&rows(&rotated), &cfg).expect("report").to_json(), want);
}

#[test]
fn slices_group_by_column_value() {
    let meta = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> { pairs.iter().map(|(k, v)| ((*k).into(), (*v).into())).collect() };
    let (web, mail, none) = (meta(&[("source", "web"), ("len", "long")]), meta(&[("source", "mail")]), meta(&[("len", "short")]));
    let r = |margin, p: bool, meta| Row { margin, label: if p { POS } else { NEG }, meta };
    let all_rows = vec![r(2.0, true, &web), r(1.0, false, &web), r(0.5, true, &mail), r(-1.0, false, &none), r(-2.0, false, &mail)];
    let mut cfg = config(0.0);
    cfg.slices = vec!["source".into(), "len".into()];
    let rep = report(&all_rows, &cfg).expect("report");
    let keys: Vec<(&str, Option<&str>, u64)> =
        rep.slices.iter().map(|s| (s.column.as_str(), s.value.as_deref(), s.metrics.examples)).collect();
    assert_eq!(
        keys,
        vec![
            ("source", None, 1),
            ("source", Some("mail"), 2),
            ("source", Some("web"), 2),
            ("len", None, 2),
            ("len", Some("long"), 2),
            ("len", Some("short"), 1),
        ],
        "columns in the config's order; the missing value first, then values by bytes"
    );
    assert_eq!(rep.all.examples, 5, "slices do not change the whole");
    // A slice's metrics are those of its rows alone.
    let mail_only = report(&[all_rows[2], all_rows[4]], &config(0.0)).expect("report").all;
    assert_eq!(rep.slices[1].metrics, mail_only);
    assert_eq!(rep.slices[1].metrics.roc.auc, Some(1.0));
}

#[test]
fn the_cost_section_appears_only_with_costs() {
    let r = rows(&[(1.0, false), (-1.0, true)]);
    let rep = report(&r, &config(0.0)).expect("report");
    assert_eq!(rep.all.cost, None);
    assert!(!rep.to_json().contains("\"cost\""));
    assert!(!rep.to_text().contains("cost"));
    let mut cfg = config(0.0);
    cfg.costs = Some(Costs { false_positive: 2.0, false_negative: 3.0 });
    // One false positive at 2 and one false negative at 3: 5 in all, 2.5 per example.
    let rep = report(&r, &cfg).expect("report");
    assert_eq!(rep.all.cost, Some(Cost { total: 5.0, per_example: Some(2.5) }));
    assert!(rep.to_text().contains("cost:       total 5.000000, per example 2.500000"));
}

/// One row of `tests/golden/eval/rows.json`: the toy model's three features, a label and `meta`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenRow {
    features: Vec<f64>,
    label: String,
    meta: BTreeMap<String, String>,
}

const GOLDEN_ROWS: &str = include_str!("../../tests/golden/eval/rows.json");
const GOLDEN_JSON: &str = include_str!("../../tests/golden/eval/report.json");
const GOLDEN_TEXT: &str = include_str!("../../tests/golden/eval/report.txt");

/// The toy model (docs/explanations.md) scored on the ten golden rows, sliced by `source`, at the
/// model's threshold, a false positive costing 1 and a false negative 10.
fn golden_report() -> Report {
    let model = load(TOY.as_bytes(), &ModelId::parse(TOY_ID).expect("pin"), &Limits::default()).expect("toy model");
    let golden: Vec<GoldenRow> = serde_json::from_str(GOLDEN_ROWS).expect("rows.json");
    let margins: Vec<f64> = golden.iter().map(|g| model.margin(&g.features).expect("margin")).collect();
    let rows: Vec<Row<'_>> = golden.iter().zip(&margins).map(|(g, &margin)| Row { margin, label: &g.label, meta: &g.meta }).collect();
    let cfg = Config {
        model: TOY_ID.into(),
        dataset: "tests/golden/eval/rows.json (a fixture, not a dataset)".into(),
        positive: "secret".into(),
        threshold: model.margin_threshold(),
        costs: Some(Costs { false_positive: 1.0, false_negative: 10.0 }),
        slices: vec!["source".into()],
    };
    report(&rows, &cfg).expect("report")
}

/// The JSON and text of the golden report are the committed files, byte for byte. To change them
/// on purpose: `cargo test -p tot-model print_golden_report -- --ignored --nocapture`.
#[test]
fn the_golden_report_matches_its_files() {
    let rep = golden_report();
    assert_eq!(rep.to_json(), GOLDEN_JSON, "tests/golden/eval/report.json");
    assert_eq!(rep.to_text(), GOLDEN_TEXT, "tests/golden/eval/report.txt");
    let v: serde_json::Value = serde_json::from_str(GOLDEN_JSON).expect("json");
    assert_eq!(v["version"], REPORT_VERSION);
}

/// A report written as JSON reads back to an equal value: the golden one, and one with undefined
/// metrics (`null`), no cost section and a missing slice value.
#[test]
fn a_report_round_trips_through_json() {
    let rep = golden_report();
    let back: Report = serde_json::from_str(&rep.to_json()).expect("parse the golden report");
    assert_eq!(back, rep);
    assert_eq!(back.to_json(), rep.to_json());

    let meta = BTreeMap::from([("source".to_string(), "mail".to_string())]);
    let r = [Row::new(0.5, POS, &meta), Row::new(-0.5, POS, no_meta())];
    let cfg = Config::new("sha256:model", "sha256:dataset", POS, 0.0).with_slices(vec!["source".into()]);
    let rep = report(&r, &cfg).expect("report");
    assert!(rep.all.roc.auc.is_none() && rep.all.cost.is_none() && rep.slices.iter().any(|s| s.value.is_none()));
    let back: Report = serde_json::from_str(&rep.to_json()).expect("parse");
    assert_eq!(back, rep);

    let cfg = cfg.with_costs(Costs::new(1.0, 5.0));
    let rep = report(&r, &cfg).expect("report");
    assert!(rep.costs.is_some() && rep.all.cost.is_some());
    assert_eq!(serde_json::from_str::<Report>(&rep.to_json()).expect("parse"), rep);
}

#[test]
#[ignore = "prints the golden report files for a deliberate change"]
fn print_golden_report() {
    let rep = golden_report();
    println!("-----8<----- report.json\n{}-----8<----- report.txt\n{}-----8<-----", rep.to_json(), rep.to_text());
}

/// AUCs lie in `[0, 1]` and don't move when the margins go through a strictly increasing map. The
/// margins are small integers, so `2x + 3`, `x³`, `exp` and `logistic` keep them distinct and in
/// order, and the grouping, and so every sum, is the same: the AUCs are equal to the bit.
#[test]
fn auc_is_bounded_and_invariant_under_monotone_maps() {
    let row = gens::tuple((gens::u8_range(0..=40), gens::u8_range(0..=1)));
    property(gens::vec(row, 0..=40), |cx, raw: Vec<(u8, u8)>| {
        let scored: Vec<(f64, bool)> = raw.iter().map(|&(m, p)| (f64::from(m) - 20.0, p == 1)).collect();
        let base = all(&scored, 0.0);
        for auc in [base.roc.auc, base.pr.auc].into_iter().flatten() {
            prop_assert!((0.0..=1.0).contains(&auc), "{auc}");
        }
        cx.collect(if base.roc.auc.is_some() { "roc defined" } else { "roc undefined" });
        let maps: [fn(f64) -> f64; 4] = [|x| 2.0 * x + 3.0, |x| x * x * x, exp, logistic];
        for f in maps {
            let mapped: Vec<(f64, bool)> = scored.iter().map(|&(m, p)| (f(m), p)).collect();
            let m = all(&mapped, f(0.0));
            prop_assert_eq!(m.roc.auc.map(f64::to_bits), base.roc.auc.map(f64::to_bits));
            prop_assert_eq!(m.pr.auc.map(f64::to_bits), base.pr.auc.map(f64::to_bits));
            prop_assert_eq!(m.confusion, base.confusion);
        }
    })
    .check();
}
