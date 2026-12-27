//! Parity tests of exported models (docs/exporters.md): a tiny `xgboost` model, exported to this
//! format by `tools/export/parity.py`, and three tiny `lightgbm` models from an exporter since
//! removed. Beside each is the library's own raw margin and the leaf each tree reached for every
//! test row. The rows include missing values and, for every split, its feature at the threshold and
//! just around it (and `lightgbm`'s zero band, in the two models trained with `zero_as_missing`).
//! This evaluator must reach the same leaf in every tree, so no row's decision flips; the margin may
//! differ only where the library adds in `f32` (`xgboost`).
//!
//! CI runs this without Python: the goldens are committed. `parity.py` regenerates the `xgboost`
//! ones; the `lightgbm` ones are frozen.

use serde::Deserialize;

use crate::{Explanation, Limits, LoadedModel, ModelId, id_of, load};

pub(crate) const XGBOOST: &str = include_str!("../tests/golden/exported/xgboost.json");
pub(crate) const XGBOOST_PARITY: &str = include_str!("../tests/golden/exported/xgboost-parity.json");
pub(crate) const LIGHTGBM: &str = include_str!("../tests/golden/exported/lightgbm.json");
pub(crate) const LIGHTGBM_PARITY: &str = include_str!("../tests/golden/exported/lightgbm-parity.json");
/// A `zero_as_missing` model: `Zero`-type splits, whose zero band goes to the default side.
pub(crate) const LIGHTGBM_ZERO: &str = include_str!("../tests/golden/exported/lightgbm-zero.json");
pub(crate) const LIGHTGBM_ZERO_PARITY: &str = include_str!("../tests/golden/exported/lightgbm-zero-parity.json");
/// One tree whose root is a `Zero` split at the band's upper edge that defaults right (exported as `-Z`).
pub(crate) const LIGHTGBM_ZERO_EDGE: &str = include_str!("../tests/golden/exported/lightgbm-zero-edge.json");
pub(crate) const LIGHTGBM_ZERO_EDGE_PARITY: &str = include_str!("../tests/golden/exported/lightgbm-zero-edge-parity.json");
pub(crate) const XGBOOST_ID: &str = "sha256:12729772863d8236799d18cb3dfc69bb79525ffcc61e65cc52b0c2031c2695dc";
pub(crate) const LIGHTGBM_ID: &str = "sha256:145fd3994744fa1ab581609fdc76adabd9d480bf73f00764213165a8af5e400f";
pub(crate) const LIGHTGBM_ZERO_ID: &str = "sha256:d9db1cb966ef61cc08adbc9c1330803a06fc22b5ebd427dcf317a64d5895eac0";
pub(crate) const LIGHTGBM_ZERO_EDGE_ID: &str = "sha256:3dadde9957eb2b02aadf2549a512657e0fe663ca4ac14e878c463c8061f582f3";

#[derive(Deserialize)]
pub(crate) struct Parity {
    /// The id `parity.py` computed from its own canonical form.
    id: String,
    /// `null` is a missing value.
    pub(crate) rows: Vec<Vec<Option<f64>>>,
    /// The library's raw margin for each row.
    margin: Vec<f64>,
    /// For each row, the node (in the exported tree) of the leaf the library reached in each tree.
    leaves: Vec<Vec<u32>>,
}

/// How far the evaluator is from the library over the rows.
#[derive(Debug)]
struct Report {
    rows: usize,
    /// The largest |margin - library's margin|.
    max_diff: f64,
    /// Trees, over all rows, where the evaluator reached another leaf than the library.
    leaves_differing: usize,
    /// Rows where `margin >= margin_threshold` differs from the library's.
    flips: usize,
}

fn parity(library: &str, text: &str, parity: &str, pin: &str) -> Report {
    let p: Parity = serde_json::from_str(parity).expect("parity file");
    let pin = ModelId::parse(pin).expect("pin syntax");
    assert_eq!(id_of(text.as_bytes(), &Limits::default()).as_ref(), Ok(&pin), "{library}: the exported file's id moved");
    assert_eq!(p.id, pin.to_string(), "{library}: parity.py's id differs from the evaluator's");
    let m: LoadedModel = load(text.as_bytes(), &pin, &Limits::default()).expect("exported model loads");
    assert_eq!(p.rows.len(), p.margin.len());
    assert_eq!(p.rows.len(), p.leaves.len());
    let threshold = m.margin_threshold();
    let mut r = Report { rows: p.rows.len(), max_diff: 0.0, leaves_differing: 0, flips: 0 };
    for (i, ((row, want), want_leaves)) in p.rows.iter().zip(&p.margin).zip(&p.leaves).enumerate() {
        let x: Vec<f64> = row.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        let e = m.evaluate(&x).unwrap_or_else(|err| panic!("{library} row {i}: {err}"));
        let Explanation::Trees { paths, .. } = &e.explanation else { panic!("{library}: not trees") };
        assert_eq!(paths.len(), want_leaves.len(), "{library} row {i}: tree count");
        let differing = paths.iter().zip(want_leaves).filter(|(path, want)| path.leaf != **want).count();
        if differing > 0 {
            eprintln!("{library} row {i}: {differing} trees reached another leaf than the library");
        }
        r.leaves_differing += differing;
        r.max_diff = r.max_diff.max((e.margin - want).abs());
        if e.positive != (*want >= threshold) {
            eprintln!("{library} row {i}: decision flipped, margin {} against the library's {want}", e.margin);
            r.flips += 1;
        }
    }
    eprintln!("{library} parity: {r:?}");
    r
}

#[test]
fn the_xgboost_export_reaches_xgboosts_leaves_and_decisions() {
    let r = parity("xgboost", XGBOOST, XGBOOST_PARITY, XGBOOST_ID);
    assert!(r.rows > 200, "{r:?}");
    assert_eq!(r.leaves_differing, 0, "{r:?}");
    assert_eq!(r.flips, 0, "{r:?}");
    // XGBoost sums its f32 leaves in f32, this evaluator in f64: a few f32 rounding steps apart over
    // 8 trees and margins of a few units.
    assert!(r.max_diff <= 1e-6, "{r:?}");
}

#[test]
fn the_lightgbm_export_matches_lightgbm_bit_for_bit() {
    let r = parity("lightgbm", LIGHTGBM, LIGHTGBM_PARITY, LIGHTGBM_ID);
    assert!(r.rows > 200, "{r:?}");
    assert_eq!(r.leaves_differing, 0, "{r:?}");
    assert_eq!(r.flips, 0, "{r:?}");
    // LightGBM adds its double leaves from zero in tree order, as the format does.
    assert_eq!(r.max_diff.to_bits(), 0.0f64.to_bits(), "{r:?}");
}

#[test]
fn the_lightgbm_zero_band_exports_match_lightgbm_bit_for_bit() {
    // `zero_as_missing` models: every row has the band's edges and inside at every split.
    for (name, text, rows, pin, min_rows) in [
        ("lightgbm-zero", LIGHTGBM_ZERO, LIGHTGBM_ZERO_PARITY, LIGHTGBM_ZERO_ID, 50),
        ("lightgbm-zero-edge", LIGHTGBM_ZERO_EDGE, LIGHTGBM_ZERO_EDGE_PARITY, LIGHTGBM_ZERO_EDGE_ID, 30),
    ] {
        let r = parity(name, text, rows, pin);
        assert!(r.rows > min_rows, "{name}: {r:?}");
        assert_eq!(r.leaves_differing, 0, "{name}: {r:?}");
        assert_eq!(r.flips, 0, "{name}: {r:?}");
        assert_eq!(r.max_diff.to_bits(), 0.0f64.to_bits(), "{name}: {r:?}");
    }
}
