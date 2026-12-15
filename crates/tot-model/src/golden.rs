//! Golden tests: the runtime benchmark's toy models (bench/runtimes), converted to this format by
//! `tests/golden/convert.py`, which also computed each row's margin in Python's doubles in the
//! format's fixed order, and printed each file's id from its own canonical form. The evaluator must
//! match those margins bit for bit and the loader those ids, so a change to the canonical form or
//! the arithmetic shows here.
//!
//! The trees are read at `f32` input precision and the linear model at `f64`. The extra rows have
//! missing values (routed by each split's `missing` side, both of which occur) or values just below
//! an `f32` threshold (which the `f32` reading sends right); they have no rt-gen reference.

use serde::Deserialize;

use crate::{EvalError, Limits, LoadedModel, ModelId, id_of, load};

pub(crate) const LINEAR: &str = include_str!("../tests/golden/linear.json");
pub(crate) const GBDT: &str = include_str!("../tests/golden/gbdt.json");
pub(crate) const ROWS: &str = include_str!("../tests/golden/rows.json");
pub(crate) const LINEAR_ID: &str = "sha256:e39ef56576977021ca9d1c8371933540cc6de1748beef9c2c44cf10d1cb1b70a";
pub(crate) const GBDT_ID: &str = "sha256:908d41ee3e1ff7762b9a0b044f9df2c1f6d5898c0a482bb98589db058030bbf9";

#[derive(Deserialize)]
pub(crate) struct Golden {
    pub(crate) rows: Vec<Vec<f64>>,
    /// `null` is a missing value.
    pub(crate) extra_rows: Vec<Vec<Option<f64>>>,
    linear: Expected,
    gbdt: Expected,
}

#[derive(Deserialize)]
struct Expected {
    margin: Vec<f64>,
    /// rt-gen's probability: agrees with sigmoid(margin) to within 1e-5.
    reference: Vec<f64>,
    /// The margin for each extra row; `null` where the model refuses the row (a missing value
    /// given to a linear model).
    extra_margin: Vec<Option<f64>>,
}

fn check(text: &str, pin: &str, expected: &Expected, golden: &Golden) {
    let rows = &golden.rows;
    let pin = ModelId::parse(pin).expect("pin syntax");
    assert_eq!(id_of(text.as_bytes(), &Limits::default()).as_ref(), Ok(&pin), "the golden file's id moved");
    let m: LoadedModel = load(text.as_bytes(), &pin, &Limits::default()).expect("golden model loads");
    assert_eq!(rows.len(), expected.margin.len());
    for (i, ((x, want), reference)) in rows.iter().zip(&expected.margin).zip(&expected.reference).enumerate() {
        let got = m.margin(x).expect("margin");
        assert_eq!(got.to_bits(), want.to_bits(), "row {i}: {got} != {want}");
        let e = m.evaluate(x).expect("evaluate");
        assert_eq!(e.margin.to_bits(), want.to_bits(), "row {i}: evaluate");
        let p = 1.0 / (1.0 + (-got).exp());
        assert!((p - reference).abs() < 1e-5, "row {i}: probability {p}, rt-gen's {reference}");
    }
    assert_eq!(golden.extra_rows.len(), expected.extra_margin.len());
    for (i, (x, want)) in golden.extra_rows.iter().zip(&expected.extra_margin).enumerate() {
        let x: Vec<f64> = x.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        match want {
            Some(want) => {
                let got = m.margin(&x).expect("margin");
                assert_eq!(got.to_bits(), want.to_bits(), "extra row {i}: {got} != {want}");
                assert_eq!(m.evaluate(&x).expect("evaluate").margin.to_bits(), want.to_bits(), "extra row {i}: evaluate");
            }
            None => assert!(matches!(m.margin(&x), Err(EvalError::Missing { .. })), "extra row {i}"),
        }
    }
}

pub(crate) fn golden() -> Golden {
    serde_json::from_str(ROWS).expect("rows.json")
}

#[test]
fn the_benchmark_linear_model_gives_the_golden_margins() {
    let r = golden();
    check(LINEAR, LINEAR_ID, &r.linear, &r);
}

#[test]
fn the_benchmark_trees_give_the_golden_margins() {
    let r = golden();
    check(GBDT, GBDT_ID, &r.gbdt, &r);
}
