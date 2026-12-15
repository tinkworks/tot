//! The toy model of #4: a [`Model`] over a typed input, wrapping a tiny committed golden model
//! (`tests/golden/toy.json`, hand-written, trained on nothing). It shows the pattern a real model
//! follows: its own `Input` struct, mapped to the file's features in their order, and decided by the
//! [`LoadedModel`] inside.
//!
//! The expected margins below were computed in Python's doubles in the format's fixed order
//! (`bias`, then each `weight * value`), so a change to the arithmetic or the file shows here.

use crate::{DEFAULT_DRIVERS, Decision, Driver, EvalError, Explanation, Limits, LoadedModel, Model, ModelId, id_of, load};

pub(crate) const TOY: &str = include_str!("../tests/golden/toy.json");
pub(crate) const TOY_ID: &str = "sha256:ffd8826f2cba14c9b20f651911497b223d7f9b1b43aac320493449dabb182edc";

/// A token, described by the features the toy model reads.
struct Token {
    length: u32,
    entropy_bits_per_char: f64,
    has_known_prefix: bool,
}

/// How random a token looks: positive when it looks random.
struct Randomness {
    model: LoadedModel,
}

impl Randomness {
    fn load() -> Randomness {
        let pin = ModelId::parse(TOY_ID).expect("pin syntax");
        Randomness { model: load(TOY.as_bytes(), &pin, &Limits::default()).expect("the toy model loads") }
    }
}

impl Model for Randomness {
    type Input = Token;

    fn decide(&self, t: &Token) -> Result<Decision, EvalError> {
        let x = [f64::from(t.length), t.entropy_bits_per_char, if t.has_known_prefix { 1.0 } else { 0.0 }];
        self.model.decide(&x)
    }
}

fn token(length: u32, entropy_bits_per_char: f64, has_known_prefix: bool) -> Token {
    Token { length, entropy_bits_per_char, has_known_prefix }
}

/// Every number of a decision as bits, so two decisions compare bit for bit (NaN and -0.0
/// included).
pub(crate) fn bits(d: &Decision) -> Vec<u64> {
    let mut out = vec![d.margin().to_bits(), d.margin_threshold().to_bits(), u64::from(d.positive())];
    match d.explanation() {
        Explanation::Linear { bias, contributions } => {
            out.push(bias.to_bits());
            out.extend(contributions.iter().map(|c| c.to_bits()));
        }
        Explanation::Trees { base_score, paths } => {
            out.push(base_score.to_bits());
            for p in paths {
                out.extend([u64::from(p.leaf), p.value.to_bits()]);
                for s in &p.steps {
                    out.extend([u64::from(s.node), u64::from(s.feature), s.threshold.to_bits(), s.value.to_bits()]);
                    out.push(u64::from(s.went == crate::Side::Right));
                }
            }
        }
    }
    out
}

#[test]
fn the_toy_file_is_pinned() {
    let pin = ModelId::parse(TOY_ID).expect("pin syntax");
    assert_eq!(id_of(TOY.as_bytes(), &Limits::default()).as_ref(), Ok(&pin), "the toy file's id moved");
    let m = Randomness::load();
    assert_eq!(m.model.feature_name(1), Some("entropy_bits_per_char"));
}

#[test]
fn the_toy_model_decides_typed_input_as_pinned() {
    let m = Randomness::load();
    // (token, margin bits, positive, contribution bits)
    let cases = [
        (token(40, 4.2, true), 0x4011_3333_3333_3334, true, [0x4000_0000_0000_0000, 0x4019_3333_3333_3334, 0x4000_0000_0000_0000]),
        (token(8, 2.5, false), 0xBFFD_9999_9999_9998, false, [0x3FD9_9999_9999_999A, 0x400E_0000_0000_0000, 0]),
        (token(20, 3.1, false), 0xBFD6_6666_6666_6660, false, [0x3FF0_0000_0000_0000, 0x4012_9999_9999_999A, 0]),
        (token(0, 0.0, false), 0xC018_0000_0000_0000, false, [0, 0, 0]),
        (token(64, 5.9, true), 0x4020_1999_9999_999A, true, [0x4009_9999_9999_999A, 0x4021_B333_3333_3334, 0x4000_0000_0000_0000]),
    ];
    for (t, margin, positive, contributions) in cases {
        let d = m.decide(&t).expect("decide");
        assert_eq!(d.margin().to_bits(), margin, "{}", d.margin());
        assert_eq!(d.positive(), positive);
        assert_eq!(d.margin_threshold(), 0.0);
        let Explanation::Linear { bias, contributions: got } = d.explanation() else { panic!("linear") };
        assert_eq!(*bias, -6.0);
        assert_eq!(got.iter().map(|c| c.to_bits()).collect::<Vec<_>>(), contributions);
    }
}

#[test]
fn the_toy_model_names_its_drivers() {
    let m = Randomness::load();
    let d = m.decide(&token(40, 4.2, true)).expect("decide");
    let named: Vec<(&str, f64)> = d
        .drivers(DEFAULT_DRIVERS)
        .iter()
        .map(|dr| {
            let Driver::Contribution { feature, value } = *dr else { panic!("linear drivers") };
            (m.model.feature_name(usize::try_from(feature).expect("index")).expect("named"), value)
        })
        .collect();
    // 1.5 * 4.2 = 6.300000000000001 first; length and prefix tie at 2.0 and keep feature order.
    assert_eq!(named, [("entropy_bits_per_char", 1.5 * 4.2), ("length", 2.0), ("has_known_prefix", 2.0)]);
    assert_eq!(d.drivers(1).len(), 1);
    // A token with nothing to say has no drivers, but its explanation still has every term.
    let d = m.decide(&token(0, 0.0, false)).expect("decide");
    assert_eq!(d.drivers(DEFAULT_DRIVERS), Vec::<Driver>::new());
    assert!(matches!(d.explanation(), Explanation::Linear { contributions, .. } if contributions.len() == 3));
}

#[test]
fn the_toy_model_is_deterministic() {
    let (a, b) = (Randomness::load(), Randomness::load());
    for t in [token(40, 4.2, true), token(7, 0.1, false), token(u32::MAX, 1e-300, true)] {
        let first = bits(&a.decide(&t).expect("decide"));
        for m in [&a, &b, &a] {
            assert_eq!(bits(&m.decide(&t).expect("decide")), first);
        }
    }
}

#[test]
fn the_toy_model_refuses_values_it_cannot_decide() {
    let m = Randomness::load();
    assert_eq!(m.decide(&token(8, f64::NAN, false)).map(|d| d.margin()), Err(EvalError::Missing { feature: 1 }));
    assert_eq!(m.decide(&token(8, f64::INFINITY, false)).map(|d| d.margin()), Err(EvalError::Infinite { feature: 1 }));
    assert_eq!(m.decide(&token(8, f64::MAX, true)).map(|d| d.margin()), Err(EvalError::MarginNotFinite));
}
