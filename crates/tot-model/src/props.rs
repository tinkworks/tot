//! Property tests (tear-pbt). A failure prints a `PBT_REPLAY=tpbt2_...` line that replays it.
//!
//! The loader never panics on random bytes or on a valid file with bytes changed, cut or
//! spliced; whatever it accepts evaluates without panicking; and a generated model's canonical
//! form is a fixed point whose margin matches its explanation bit for bit. Through the [`Model`]
//! trait, every input gives the same decision twice or the error its values call for, and every
//! decision's explanation is non-empty and ends where the evaluation did.

use tear_pbt::prelude::*;
use tear_pbt::property;

use crate::file::{Body, Node, Side};
use crate::{DEFAULT_DRIVERS, Driver, EvalError, Explanation, Limits, LoadedModel, Model, id_of, load};

/// splitmix64, so a seed draws the same model everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }

    /// A value with a fractional part, sometimes a zero of either sign, rarely a tiny one: the
    /// canonical form spells a tiny value in some 700 digits, so at one in 8 they were most of a
    /// case's time. `canonical_numbers_read_back_exactly` covers how every magnitude is spelled.
    fn value(&mut self) -> f64 {
        match self.below(64) {
            0..8 => 0.0,
            8..16 => -0.0,
            16 => f64::from(u32::try_from(self.below(1 << 20)).unwrap_or(0)) * 1e-300,
            _ => (self.next() >> 11) as f64 / (1u64 << 53) as f64 * 8.0 - 4.0,
        }
    }
}

/// A random valid model file: a linear model or 1 to 4 trees, each grown to depth at most 5 with
/// children numbered after their parents, read at `f32` or `f64` input precision (an `f32` model's
/// thresholds are `f32` values).
fn model_text(seed: u64) -> String {
    let mut r = Rng(seed);
    let features = r.below(6) + 1;
    let f32 = r.below(2) == 0;
    let precision = if f32 { "f32" } else { "f64" };
    let names = if r.below(2) == 0 {
        String::new()
    } else {
        let names: Vec<String> = (0..features).map(|i| format!("\"f{i}\"")).collect();
        format!(r#""feature_names":[{}],"#, names.join(","))
    };
    let body = if r.below(3) == 0 {
        let weights: Vec<String> = (0..features).map(|_| format!("{:?}", r.value())).collect();
        format!(r#"{{"linear":{{"bias":{:?},"weights":[{}]}}}}"#, r.value(), weights.join(","))
    } else {
        let trees: Vec<String> = (0..=r.below(4)).map(|_| tree(&mut r, features, f32)).collect();
        format!(r#"{{"trees":{{"base_score":{:?},"trees":[{}]}}}}"#, r.value(), trees.join(","))
    };
    format!(
        r#"{{"format":1,"features":{features},"input_precision":"{precision}",{names}"margin_threshold":{:?},"model":{body}}}"#,
        r.value()
    )
}

fn tree(r: &mut Rng, features: u64, f32: bool) -> String {
    // Breadth first: a node's children are pushed at the end, so they come after it.
    let mut nodes: Vec<String> = Vec::new();
    let mut queue = vec![0u32];
    let mut at = 0;
    while let Some(&depth) = queue.get(at) {
        let i = queue.len();
        if depth < 5 && r.below(3) != 0 {
            let missing = if r.below(2) == 0 { "left" } else { "right" };
            let threshold = if f32 { round_f32(r.value()) } else { r.value() };
            nodes.push(format!(
                r#"{{"split":{{"feature":{},"threshold":{:?},"left":{i},"right":{},"missing":"{missing}"}}}}"#,
                r.below(features),
                threshold,
                i + 1
            ));
            queue.push(depth + 1);
            queue.push(depth + 1);
        } else {
            nodes.push(format!(r#"{{"leaf":{:?}}}"#, r.value()));
        }
        at += 1;
    }
    format!(r#"{{"nodes":[{}]}}"#, nodes.join(","))
}

/// `v` rounded to the nearest `f32` and widened back: the test's own rounding, not the
/// evaluator's.
#[expect(clippy::cast_possible_truncation, reason = "rounding to f32 is the point")]
fn round_f32(v: f64) -> f64 {
    f64::from(v as f32)
}

/// Loads `bytes` under its own id, if it is a valid file.
fn try_load(bytes: &[u8]) -> Option<LoadedModel> {
    let id = id_of(bytes, &Limits::default()).ok()?;
    load(bytes, &id, &Limits::default()).ok()
}

/// An input with a value, a missing value or an infinity in each place.
fn input(r: &mut Rng, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| match r.below(10) {
            0 => f64::NAN,
            1 => f64::INFINITY,
            _ => r.value(),
        })
        .collect()
}

#[test]
fn generated_models_load_round_trip_and_explain_their_margin() {
    property((gens::u64_range(0..=u64::MAX), gens::u64_range(0..=u64::MAX)), |cx, (seed, x_seed): (u64, u64)| {
        let text = model_text(seed);
        let m = try_load(text.as_bytes());
        prop_assert!(m.is_some(), "{text}");
        let Some(m) = m else { return };
        // The canonical form loads under the same id, to the same model.
        let again = load(&m.canonical(), m.id(), &Limits::default());
        prop_assert_eq!(again.as_ref(), Ok(&m));
        let mut r = Rng(x_seed);
        for _ in 0..4 {
            let x = input(&mut r, m.features());
            let margin = m.margin(&x);
            let eval = m.evaluate(&x);
            prop_assert_eq!(margin.clone().map(f64::to_bits), eval.as_ref().map(|e| e.margin.to_bits()).map_err(Clone::clone));
            let Ok(eval) = eval else {
                cx.collect("refused input");
                continue;
            };
            cx.collect("evaluated");
            // Summing the explanation in its order gives the margin, bit for bit.
            let sum = match &eval.explanation {
                Explanation::Linear { bias, contributions } => contributions.iter().fold(*bias, |m, c| m + c),
                Explanation::Trees { base_score, paths } => paths.iter().fold(*base_score, |m, p| m + p.value),
            };
            prop_assert_eq!(sum.to_bits(), eval.margin.to_bits());
            prop_assert_eq!(eval.positive, eval.margin >= m.margin_threshold());
        }
    })
    .check();
}

/// Through [`Model::decide`], on random models and inputs with missing values and infinities:
/// nothing panics; the same input gives the same decision bit for bit; a refused input gets the
/// error its first bad value calls for (an infinity, or NaN given to a linear model); and every
/// decision has a non-empty explanation whose terms add up to the margin (linear) or whose paths
/// follow the tree's own links and end at the leaf whose value was added (trees). Drivers are at
/// most `k` and agree with the explanation.
#[test]
fn decisions_are_deterministic_and_explained() {
    property((gens::u64_range(0..=u64::MAX), gens::u64_range(0..=u64::MAX)), |cx, (seed, x_seed): (u64, u64)| {
        let Some(m) = try_load(model_text(seed).as_bytes()) else {
            prop_assert!(false, "generated model refused");
            return;
        };
        let mut r = Rng(x_seed);
        for _ in 0..4 {
            let x = input(&mut r, m.features());
            let got = m.decide(&x);
            let again = m.decide(&x);
            prop_assert_eq!(got.as_ref().map(crate::toy::bits), again.as_ref().map(crate::toy::bits));
            let linear = matches!(m.body(), Body::Linear(_));
            let refused = x.iter().enumerate().find_map(|(feature, v)| {
                if v.is_infinite() {
                    Some(EvalError::Infinite { feature })
                } else if linear && v.is_nan() {
                    Some(EvalError::Missing { feature })
                } else {
                    None
                }
            });
            let d = match (got, refused) {
                (Err(err), Some(want)) => {
                    prop_assert_eq!(err, want);
                    cx.collect("refused input");
                    continue;
                }
                (Ok(d), None) => d,
                (got, want) => {
                    prop_assert!(false, "{x:?}: got {got:?}, expected refusal {want:?}");
                    continue;
                }
            };
            cx.collect("decided");
            prop_assert_eq!(d.margin().to_bits(), m.margin(&x).map(f64::to_bits).unwrap_or_default());
            prop_assert_eq!(d.positive(), d.margin() >= d.margin_threshold());
            match (d.explanation(), m.body()) {
                (Explanation::Linear { bias, contributions }, Body::Linear(_)) => {
                    prop_assert!(!contributions.is_empty());
                    prop_assert_eq!(contributions.iter().fold(*bias, |s, c| s + c).to_bits(), d.margin().to_bits());
                }
                (Explanation::Trees { base_score, paths }, Body::Trees(trees)) => {
                    prop_assert!(!paths.is_empty());
                    prop_assert_eq!(paths.len(), trees.trees.len());
                    prop_assert_eq!(paths.iter().fold(*base_score, |s, p| s + p.value).to_bits(), d.margin().to_bits());
                    for (path, tree) in paths.iter().zip(&trees.trees) {
                        // Each step goes to the next step's node, the last one to the leaf.
                        let mut at = 0u32;
                        for step in &path.steps {
                            prop_assert_eq!(step.node, at);
                            let Some(Node::Split(s)) = tree.nodes.get(at as usize) else {
                                prop_assert!(false, "step at a node that is not a split");
                                return;
                            };
                            prop_assert_eq!(step.feature, s.feature);
                            at = if step.went == Side::Left { s.left } else { s.right };
                        }
                        prop_assert_eq!(path.leaf, at);
                        let leaf = tree.nodes.get(at as usize);
                        prop_assert!(matches!(leaf, Some(Node::Leaf(v)) if v.to_bits() == path.value.to_bits()), "{leaf:?}");
                    }
                }
                _ => prop_assert!(false, "the explanation is of another kind than the model"),
            }
            let all = d.drivers(usize::MAX);
            // Generated models have at most 6 features, so small `k`s are the ones that cut.
            for k in [0, 1, 2, 3, DEFAULT_DRIVERS] {
                prop_assert_eq!(d.drivers(k), all.iter().copied().take(k).collect::<Vec<_>>());
            }
            match d.explanation() {
                Explanation::Linear { contributions, .. } => {
                    let nonzero = contributions.iter().filter(|c| **c != 0.0).count();
                    prop_assert_eq!(all.len(), nonzero);
                    for dr in &all {
                        let Driver::Contribution { feature, value } = *dr else {
                            prop_assert!(false, "a linear driver that is not a contribution");
                            return;
                        };
                        prop_assert_eq!(contributions.get(feature as usize).map(|c| c.to_bits()), Some(value.to_bits()));
                    }
                }
                Explanation::Trees { paths, .. } => {
                    let steps: usize = paths.iter().map(|p| p.steps.len()).sum();
                    let counted: u64 = all.iter().map(|dr| if let Driver::Splits { count, .. } = dr { u64::from(*count) } else { 0 }).sum();
                    prop_assert_eq!(counted, steps as u64);
                }
            }
        }
    })
    .check();
}

/// An `f32` model reads `x` as `x` rounded to `f32`: its margin for `x` is, bit for bit, the margin
/// the same model at `f64` precision gives for the rounded input, and rounding the input first
/// changes nothing.
#[test]
fn f32_models_read_inputs_rounded_to_f32() {
    property((gens::u64_range(0..=u64::MAX), gens::u64_range(0..=u64::MAX)), |cx, (seed, x_seed): (u64, u64)| {
        let text = model_text(seed);
        if !text.contains(r#""input_precision":"f32""#) {
            cx.collect("f64 model");
            return;
        }
        let as_f64 = text.replace(r#""input_precision":"f32""#, r#""input_precision":"f64""#);
        let (Some(m32), Some(m64)) = (try_load(text.as_bytes()), try_load(as_f64.as_bytes())) else {
            prop_assert!(false, "{text}");
            return;
        };
        prop_assert!(m32.id() != m64.id());
        let mut r = Rng(x_seed);
        for _ in 0..4 {
            // Inputs off the f32 grid, so rounding matters.
            let x: Vec<f64> = input(&mut r, m32.features()).into_iter().map(|v| v * (1.0 + f64::EPSILON)).collect();
            let rounded: Vec<f64> = x.iter().map(|v| round_f32(*v)).collect();
            let got = m32.margin(&x).map(f64::to_bits);
            prop_assert_eq!(got.clone(), m64.margin(&rounded).map(f64::to_bits));
            prop_assert_eq!(got.clone(), m32.margin(&rounded).map(f64::to_bits));
            cx.collect(if got.is_ok() { "evaluated" } else { "refused input" });
        }
    })
    .check();
}

#[test]
fn random_bytes_never_panic() {
    property(gens::bytes().max_len(256), |_cx, bytes: Vec<u8>| {
        let _ = try_load(&bytes);
    })
    .check();
}

/// A valid file with bytes changed, cut or spliced in is refused or loads; whatever loads
/// evaluates without panicking.
#[test]
fn mutated_files_never_panic() {
    let edit = (gens::usize_range(0..=4096), gens::u8_range(0..=255), gens::u8_range(0..=3));
    property((gens::u64_range(0..=u64::MAX), gens::vec(gens::tuple(edit), 1..=4)), |cx, (seed, edits): (u64, Vec<(usize, u8, u8)>)| {
        let mut bytes = model_text(seed).into_bytes();
        for (at, byte, how) in edits {
            let i = at % bytes.len().max(1);
            match how {
                0 => bytes.insert(i, byte),
                1 if !bytes.is_empty() => {
                    bytes.remove(i);
                }
                2 => bytes.truncate(i),
                // Splice a token that is valid JSON somewhere: a big index, a deep nesting.
                _ => {
                    let token: &[u8] = match byte % 6 {
                        0 => b"4294967295",
                        1 => b"-1",
                        2 => b"1e308",
                        3 => b"[[[[[[[[[[[[[[[[",
                        4 => b"\"missing\":\"left\"",
                        _ => b"{\"leaf\":0},",
                    };
                    let i = i.min(bytes.len());
                    bytes.splice(i..i, token.iter().copied());
                }
            }
        }
        if let Some(m) = try_load(&bytes) {
            cx.collect("still loads");
            let mut r = Rng(seed);
            let _ = m.evaluate(&input(&mut r, m.features()));
        } else {
            cx.collect("refused");
        }
    })
    .check();
}

/// Every finite `f64` is spelled as its exact decimal, which reads back to the same bits, with no
/// trailing zero in the mantissa.
#[test]
fn canonical_numbers_read_back_exactly() {
    property(gens::u64_range(0..=u64::MAX), |cx, bits: u64| {
        let v = f64::from_bits(bits);
        if !v.is_finite() {
            cx.collect("not finite");
            return;
        }
        let mut w = String::new();
        crate::id::number(&mut w, v);
        let back: Result<f64, _> = serde_json::from_str(&w);
        prop_assert_eq!(back.map(f64::to_bits).ok(), Some(bits), "{w}");
        let mantissa = w.split('e').next().unwrap_or_default();
        prop_assert!(!mantissa.contains('.') || !mantissa.ends_with('0'), "{w}");
    })
    .check();
}
