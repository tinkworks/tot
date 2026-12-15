//! Golden tests: the runtime benchmark's toy models (bench/runtimes), converted to this format by
//! `tests/golden/convert.py`, which also computed each row's margin in Python's doubles in the
//! format's fixed order, and printed each file's id from its own canonical form. The evaluator must
//! match those margins bit for bit and the loader those ids, so a change to the canonical form or
//! the arithmetic shows here.

use serde::Deserialize;

use crate::{Limits, Model, ModelId, id_of, load};

const LINEAR: &str = include_str!("../tests/golden/linear.json");
const GBDT: &str = include_str!("../tests/golden/gbdt.json");
const ROWS: &str = include_str!("../tests/golden/rows.json");

#[derive(Deserialize)]
struct Golden {
    rows: Vec<Vec<f64>>,
    linear: Expected,
    gbdt: Expected,
}

#[derive(Deserialize)]
struct Expected {
    margin: Vec<f64>,
    /// rt-gen's probability: agrees with sigmoid(margin) to within 1e-5.
    reference: Vec<f64>,
}

fn check(text: &str, pin: &str, expected: &Expected, rows: &[Vec<f64>]) {
    let pin = ModelId::parse(pin).expect("pin syntax");
    assert_eq!(id_of(text.as_bytes(), &Limits::default()).as_ref(), Ok(&pin), "the golden file's id moved");
    let m: Model = load(text.as_bytes(), &pin, &Limits::default()).expect("golden model loads");
    assert_eq!(rows.len(), expected.margin.len());
    for (i, ((x, want), reference)) in rows.iter().zip(&expected.margin).zip(&expected.reference).enumerate() {
        let got = m.margin(x).expect("margin");
        assert_eq!(got.to_bits(), want.to_bits(), "row {i}: {got} != {want}");
        let e = m.evaluate(x).expect("evaluate");
        assert_eq!(e.margin.to_bits(), want.to_bits(), "row {i}: evaluate");
        let p = 1.0 / (1.0 + (-got).exp());
        assert!((p - reference).abs() < 1e-5, "row {i}: probability {p}, rt-gen's {reference}");
    }
}

fn golden() -> Golden {
    serde_json::from_str(ROWS).expect("rows.json")
}

#[test]
fn the_benchmark_linear_model_gives_the_golden_margins() {
    let r = golden();
    check(LINEAR, "sha256:4dbd295b54253514a27bd4303c6e67c646a3639dc5c3b4a78ea16505c9a12a26", &r.linear, &r.rows);
}

#[test]
fn the_benchmark_trees_give_the_golden_margins() {
    let r = golden();
    check(GBDT, "sha256:200fbf8da34b5d96e19b9a962b056ded87310e6fb8535fe9dac3d0c7433f2ec0", &r.gbdt, &r.rows);
}
