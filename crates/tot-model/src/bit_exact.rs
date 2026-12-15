//! Bit-exactness across platforms (decision 0001, answer 3): every committed golden model is
//! evaluated on every committed golden row, and each raw margin is compared by its bits
//! (`f64::to_bits`) with `tests/golden/bits.json`, whose SHA-256 is pinned below, so an edited
//! expectation fails here instead of passing quietly. CI runs this test on x86 and ARM Linux
//! (the `bit-exact` job of ci.yml), and `hosts.yml` runs the whole suite on macOS arm64.
//! tot's own `exp` and `logistic`, which the eval metrics use for probabilities, are pinned the
//! same way (`EXP_LOGISTIC_BITS`), and so is its `ln` (`LN_BITS`); the string features are pinned in
//! `features::bit_exact`, which the same CI filter runs.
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

/// tot's own `exp` and `logistic` (`math.rs`), which the metrics use for probabilities
/// (docs/evals.md): `(x, exp(x) bits, logistic(x) bits)`. Recorded once from this code; each `exp` is
/// within 1 ulp of the correctly rounded value (`math::tests` checks known values against Python's
/// `decimal`). Inputs cover the subnormal results, both reduction branches and the saturation of
/// `logistic`; `-710` and `-709` are either side of where `logistic` switches from `1 / (1 + e^-x)` to `e^x`.
const EXP_LOGISTIC_BITS: &[(f64, u64, u64)] = &[
    (-745.0, 0x0000_0000_0000_0001, 0x0000_0000_0000_0001),
    (-740.0, 0x0000_0000_0000_0055, 0x0000_0000_0000_0055),
    (-710.0, 0x0003_3802_fd28_b3c3, 0x0003_3802_fd28_b3c3),
    (-709.0, 0x0008_bfe5_5de0_2338, 0x0008_bfe5_5de0_2338),
    (-700.0, 0x00d1_4f2b_0fb9_307f, 0x00d1_4f2b_0fb9_307f),
    (-40.0, 0x3c53_9792_499b_1a24, 0x3c53_9792_499b_1a25),
    (-20.0, 0x3e21_b486_55f3_7267, 0x3e21_b486_5556_b5d5),
    (-3.5, 0x3f9e_ec10_18e4_ff66, 0x3f9e_0406_81cc_ad94),
    (-1.0, 0x3fd7_8b56_362c_ef38, 0x3fd1_3656_1454_ba86),
    (-0.25, 0x3fe8_ebef_9eac_820b, 0x3fdc_054c_da87_68fa),
    (-1e-09, 0x3fef_ffff_ff76_8fa1, 0x3fdf_ffff_ffbb_47d0),
    (0.0, 0x3ff0_0000_0000_0000, 0x3fe0_0000_0000_0000),
    (1e-09, 0x3ff0_0000_0044_b830, 0x3fe0_0000_0022_5c18),
    (0.25, 0x3ff4_8b5e_3c3e_8186, 0x3fe1_fd59_92bc_4b83),
    (1.0, 0x4005_bf0a_8b14_576a, 0x3fe7_64d4_f5d5_a2bd),
    (3.5, 0x4040_8ec7_2139_6bdb, 0x3fef_0fdf_cbf1_9a93),
    (20.0, 0x41bc_eb08_8b68_e804, 0x3fef_ffff_fee4_b79a),
    (40.0, 0x438a_220d_3979_72ea, 0x3ff0_0000_0000_0000),
    (700.0, 0x7f0d_945d_f4f8_ec8e, 0x3ff0_0000_0000_0000),
    (709.0, 0x7fdd_422d_2be5_dc9b, 0x3ff0_0000_0000_0000),
];

#[test]
fn exp_and_logistic_give_the_same_bits_everywhere() {
    for &(x, exp, logistic) in EXP_LOGISTIC_BITS {
        assert_eq!(format!("{:016x}", crate::math::exp(x).to_bits()), format!("{exp:016x}"), "exp({x})");
        assert_eq!(format!("{:016x}", crate::math::logistic(x).to_bits()), format!("{logistic:016x}"), "logistic({x})");
    }
}

/// tot's own `ln` (`math.rs`), which the entropy features use (docs/features.md): `(x, ln(x) bits)`.
/// Recorded once from this code; each is within 1 ulp of the correctly rounded value (`math::tests`
/// checks known values against Python's `decimal`). Inputs cover a subnormal, both sides of 1, the
/// probabilities and counts an entropy takes, and the far end of the range.
const LN_BITS: &[(f64, u64)] = &[
    (5e-324, 0xc087_4385_446d_71c3),
    (1e-300, 0xc085_9634_47f8_7fb5),
    (0.0625, 0xc006_2e42_fefa_39ef),
    (0.25, 0xbff6_2e42_fefa_39ef),
    (1.0 / 3.0, 0xbff1_93ea_7aad_030b),
    (0.5, 0xbfe6_2e42_fefa_39ef),
    (0.999_999, 0xbeb0_c6f8_2d74_d230),
    (1.0, 0x0000_0000_0000_0000),
    (1.000_001, 0x3eb0_c6f7_13f3_3a1d),
    (3.0, 0x3ff1_93ea_7aad_030a),
    (15.0, 0x4005_aa16_394d_481f),
    (4096.0, 0x4020_a2b2_3f3b_ab73),
    (1e300, 0x4085_9634_47f8_7fb5),
];

#[test]
fn ln_gives_the_same_bits_everywhere() {
    for &(x, ln) in LN_BITS {
        assert_eq!(format!("{:016x}", crate::math::ln(x).to_bits()), format!("{ln:016x}"), "ln({x})");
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
