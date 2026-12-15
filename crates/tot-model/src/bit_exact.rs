//! Bit-exactness across platforms (decision 0001, answer 3): every committed golden model is
//! evaluated on every committed golden row, and each raw margin is compared by its bits
//! (`f64::to_bits`) with `tests/golden/bits.json`, whose SHA-256 is pinned below, so an edited
//! expectation fails here instead of passing quietly. CI runs this test on x86 and ARM Linux
//! (the `bit-exact` job of ci.yml), and `hosts.yml` runs the whole suite on macOS arm64.
//!
//! The models and rows are the ones the other tests here use: the benchmark's linear model and
//! trees (`golden`, rows read at `f64` and `f32`, with missing values and values just below an
//! `f32` threshold), and the `XGBoost` (`f32` inputs) and `LightGBM` (`f64`) exports (`exported`, rows
//! with missing values and each split's threshold and its neighbors). The linear and `golden` tree
//! bits are those `convert.py` computed in Python's doubles, and `LightGBM`'s those of the library
//! itself; the `XGBoost` bits differ from the library's in the last `f32` steps, so they are this
//! evaluator's, recorded once and held by the pin. A refused row (a missing value for a linear model)
//! is `null`.
//!
//! To change a model, a row or the arithmetic on purpose: print the new file with
//! `cargo test -p tot-model print_expected_bits -- --ignored --nocapture`, replace
//! `tests/golden/bits.json` with the lines between the markers, and update `BITS_SHA256`.

use std::collections::BTreeMap;

use ring::digest;

use crate::exported::{
    LIGHTGBM, LIGHTGBM_ID, LIGHTGBM_PARITY, LIGHTGBM_ZERO, LIGHTGBM_ZERO_EDGE, LIGHTGBM_ZERO_EDGE_ID, LIGHTGBM_ZERO_EDGE_PARITY,
    LIGHTGBM_ZERO_ID, LIGHTGBM_ZERO_PARITY, Parity, XGBOOST, XGBOOST_ID, XGBOOST_PARITY,
};
use crate::golden::{GBDT, GBDT_ID, LINEAR, LINEAR_ID, golden};
use crate::{Limits, LoadedModel, ModelId, load};

const BITS: &str = include_str!("../tests/golden/bits.json");
/// The SHA-256 of `tests/golden/bits.json`.
const BITS_SHA256: &str = "a7af07b1f95cbab7cdf6640820358a341c121b704077af222e01346719e1972f";

/// Each model's rows: `None` is a missing value.
type Rows = Vec<Vec<Option<f64>>>;

fn model(text: &str, id: &str) -> LoadedModel {
    load(text.as_bytes(), &ModelId::parse(id).expect("pin syntax"), &Limits::default()).expect("golden model loads")
}

/// Every model's name, the model and its rows, in one fixed order.
fn cases() -> Vec<(&'static str, LoadedModel, Rows)> {
    let g = golden();
    let wrap = |rows: &[Vec<f64>]| -> Rows { rows.iter().map(|r| r.iter().map(|v| Some(*v)).collect()).collect() };
    let mut with_extra = wrap(&g.rows);
    with_extra.extend(g.extra_rows.iter().cloned());
    let rows = |parity: &str| -> Rows { serde_json::from_str::<Parity>(parity).expect("parity file").rows };
    vec![
        ("linear_f64", model(LINEAR, LINEAR_ID), with_extra.clone()),
        ("trees_f32", model(GBDT, GBDT_ID), with_extra),
        ("xgboost_f32", model(XGBOOST, XGBOOST_ID), rows(XGBOOST_PARITY)),
        ("lightgbm_f64", model(LIGHTGBM, LIGHTGBM_ID), rows(LIGHTGBM_PARITY)),
        ("lightgbm_zero_f64", model(LIGHTGBM_ZERO, LIGHTGBM_ZERO_ID), rows(LIGHTGBM_ZERO_PARITY)),
        ("lightgbm_zero_edge_f64", model(LIGHTGBM_ZERO_EDGE, LIGHTGBM_ZERO_EDGE_ID), rows(LIGHTGBM_ZERO_EDGE_PARITY)),
    ]
}

/// The margin's bits as 16 hex digits, or `None` where the model refuses the row.
fn bits(m: &LoadedModel, row: &[Option<f64>]) -> Option<String> {
    let x: Vec<f64> = row.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let margin = m.margin(&x).ok()?;
    // `evaluate` goes through the explanation's own sums: it must agree with `margin` to the bit.
    assert_eq!(m.evaluate(&x).expect("evaluate").margin.to_bits(), margin.to_bits(), "evaluate and margin differ");
    Some(format!("{:016x}", margin.to_bits()))
}

fn computed() -> BTreeMap<&'static str, Vec<Option<String>>> {
    cases().into_iter().map(|(name, m, rows)| (name, rows.iter().map(|r| bits(&m, r)).collect())).collect()
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

#[test]
fn the_expected_bits_are_the_pinned_file() {
    assert_eq!(
        hex(digest::digest(&digest::SHA256, BITS.as_bytes()).as_ref()),
        BITS_SHA256,
        "tests/golden/bits.json changed: if on purpose, update BITS_SHA256 (see the module doc)"
    );
}

#[test]
fn every_golden_model_gives_the_same_bits_on_every_row() {
    let want: BTreeMap<String, Vec<Option<String>>> = serde_json::from_str(BITS).expect("bits.json");
    let got = computed();
    assert_eq!(want.keys().map(String::as_str).collect::<Vec<_>>(), got.keys().copied().collect::<Vec<_>>(), "the models differ");
    for (name, got) in &got {
        let want = &want[*name];
        assert_eq!(want.len(), got.len(), "{name}: the number of rows differs");
        for (i, (w, g)) in want.iter().zip(got).enumerate() {
            assert_eq!(w, g, "{name} row {i}: margin bits {g:?}, expected {w:?}");
        }
    }
}

/// The rows must keep exercising what the decision names: missing values routed by each side, and
/// values at an `f32` threshold. A fixture that lost them would pass while proving less.
#[test]
fn the_rows_include_missing_values_and_f32_edges() {
    for (name, m, rows) in cases() {
        assert!(rows.len() >= 20, "{name}: {} rows", rows.len());
        let refused = rows.iter().filter(|r| bits(&m, r).is_none()).count();
        let missing = rows.iter().filter(|r| r.iter().any(Option::is_none)).count();
        if name == "linear_f64" {
            assert!(missing > 0 && refused == missing, "{name}: a missing value must be refused ({missing}, {refused})");
        } else {
            assert!(missing > 0 && refused == 0, "{name}: missing values must be routed ({missing}, {refused})");
        }
    }
    // Rows that differ from their `f32` rounding are the ones the `f32` reading can send elsewhere.
    #[expect(clippy::cast_possible_truncation, reason = "the rounding is the point")]
    let rounds = |v: &f64| v.is_finite() && f64::from(*v as f32).to_bits() != v.to_bits();
    for (name, _, rows) in cases() {
        if name == "trees_f32" || name == "xgboost_f32" {
            let edge = rows.iter().flatten().flatten().filter(|v| rounds(v)).count();
            assert!(edge > 0, "{name}: no value that `f32` rounds");
        }
    }
}

#[test]
#[ignore = "prints bits.json for a deliberate change; see the module doc"]
fn print_expected_bits() {
    let mut out = String::from("{");
    for (i, (name, rows)) in computed().iter().enumerate() {
        out.push_str(if i == 0 { "\n" } else { ",\n" });
        out.push_str(&format!("  {name:?}: ["));
        for (j, b) in rows.iter().enumerate() {
            out.push_str(if j % 4 == 0 { "\n    " } else { " " });
            out.push_str(&b.as_ref().map_or_else(|| "null".into(), |b| format!("{b:?}")));
            out.push(',');
        }
        out.truncate(out.len() - 1);
        out.push_str("\n  ]");
    }
    out.push_str("\n}\n");
    println!("-----8<-----\n{out}-----8<-----");
}
