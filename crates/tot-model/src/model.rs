//! A verified model and its evaluation: the raw margin, compared with the threshold, and the
//! explanation of how the margin was reached.
//!
//! Arithmetic is plain `f64` in one fixed order, with every product rounded before it is added
//! (Rust never fuses a multiply and an add unless asked, and nothing here asks), so the same
//! model and input give the same bits on every platform.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::Path;

use crate::error::{EvalError, LoadError};
use crate::file::{self, Body, File, Limits, Node, Side};
use crate::id::{self, ModelId};

/// A model whose file passed every check and whose id matched the pin. Only [`load`] and
/// [`load_file`] make one, so holding a value proves both.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    id: ModelId,
    file: File,
}

/// Which kind of model a file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Linear,
    Trees,
}

/// The result of one evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    /// The raw margin: the bias or base score plus every contribution, summed in order.
    pub margin: f64,
    /// The file's `margin_threshold`.
    pub margin_threshold: f64,
    /// `margin >= margin_threshold`.
    pub positive: bool,
    pub explanation: Explanation,
}

/// How the margin was reached. Summing it in its order gives the margin bit for bit: `bias` then
/// each `contributions[i]`, or `base_score` then each path's `value`.
#[derive(Clone, Debug, PartialEq)]
pub enum Explanation {
    /// `contributions[i]` is `weights[i] * x[i]`, rounded, exactly as it was added.
    Linear { bias: f64, contributions: Vec<f64> },
    /// One path per tree, in file order.
    Trees { base_score: f64, paths: Vec<TreePath> },
}

/// One tree's walk from its root to a leaf.
#[derive(Clone, Debug, PartialEq)]
pub struct TreePath {
    /// The splits taken, root first.
    pub steps: Vec<Step>,
    /// The leaf's index in the tree's `nodes`.
    pub leaf: u32,
    /// The leaf's value: what this tree added to the margin.
    pub value: f64,
}

/// One split on a path.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The split's index in the tree's `nodes`.
    pub node: u32,
    pub feature: u32,
    pub threshold: f64,
    /// The input's value for `feature` (NaN when missing).
    pub value: f64,
    /// Where the walk went: left when `value < threshold`, right when not, the split's `missing`
    /// side when `value` is NaN.
    pub went: Side,
}

/// Checks `bytes` as a model file and returns its id, without making a model. This is how a new
/// file's pin is recorded; to evaluate it, [`load`] it with that pin.
pub fn id_of(bytes: &[u8], limits: &Limits) -> Result<ModelId, LoadError> {
    let file = file::parse(bytes, limits)?;
    Ok(id::of_canonical(&id::canonical(&file)))
}

/// Parses and checks `bytes` against the format and `limits`, then checks that its id is `pin`.
/// The only way to make a [`Model`].
pub fn load(bytes: &[u8], pin: &ModelId, limits: &Limits) -> Result<Model, LoadError> {
    let file = file::parse(bytes, limits)?;
    let id = id::of_canonical(&id::canonical(&file));
    if &id != pin {
        return Err(LoadError::HashMismatch { expected: pin.to_string(), actual: id.to_string() });
    }
    Ok(Model { id, file })
}

/// Reads the file at `path`, at most one byte past `limits.max_bytes`, and [`load`]s it.
pub fn load_file(path: &Path, pin: &ModelId, limits: &Limits) -> Result<Model, LoadError> {
    let io = |e: std::io::Error| LoadError::Io(format!("{}: {e}", path.display()));
    let f = std::fs::File::open(path).map_err(io)?;
    let cap = u64::try_from(limits.max_bytes).unwrap_or(u64::MAX).saturating_add(1);
    let mut bytes = Vec::new();
    f.take(cap).read_to_end(&mut bytes).map_err(io)?;
    load(&bytes, pin, limits)
}

impl Model {
    /// The id the file was verified against.
    pub fn id(&self) -> &ModelId {
        &self.id
    }

    pub fn kind(&self) -> Kind {
        match self.file.model {
            Body::Linear(_) => Kind::Linear,
            Body::Trees(_) => Kind::Trees,
        }
    }

    /// How many values an input holds.
    pub fn features(&self) -> usize {
        usize::try_from(self.file.features).unwrap_or(usize::MAX)
    }

    /// The name of feature `i`, if the file names its features.
    pub fn feature_name(&self, i: usize) -> Option<&str> {
        self.file.feature_names.as_ref()?.get(i).map(String::as_str)
    }

    pub fn margin_threshold(&self) -> f64 {
        self.file.margin_threshold
    }

    /// The file's free-form notes (the training dataset's id, the recipe).
    pub fn meta(&self) -> &BTreeMap<String, String> {
        &self.file.meta
    }

    /// The canonical form the id is the hash of.
    pub fn canonical(&self) -> Vec<u8> {
        id::canonical(&self.file)
    }

    /// The raw margin for `x`, with no allocation. Bit for bit the margin [`Model::evaluate`]
    /// returns.
    pub fn margin(&self, x: &[f64]) -> Result<f64, EvalError> {
        self.check_input(x)?;
        let margin = match &self.file.model {
            Body::Linear(linear) => {
                let mut m = linear.bias;
                for (w, v) in linear.weights.iter().zip(x) {
                    let product = w * v;
                    m += product;
                }
                m
            }
            Body::Trees(trees) => {
                let mut m = trees.base_score;
                for (t, tree) in trees.trees.iter().enumerate() {
                    m += walk(t, &tree.nodes, x, |_| {})?.1;
                }
                m
            }
        };
        if margin.is_finite() { Ok(margin) } else { Err(EvalError::MarginNotFinite) }
    }

    /// The margin for `x`, the decision against the threshold, and the explanation.
    pub fn evaluate(&self, x: &[f64]) -> Result<Evaluation, EvalError> {
        self.check_input(x)?;
        let (margin, explanation) = match &self.file.model {
            Body::Linear(linear) => {
                let contributions: Vec<f64> = linear.weights.iter().zip(x).map(|(w, v)| w * v).collect();
                let mut m = linear.bias;
                for c in &contributions {
                    m += c;
                }
                (m, Explanation::Linear { bias: linear.bias, contributions })
            }
            Body::Trees(trees) => {
                let mut m = trees.base_score;
                let mut paths = Vec::with_capacity(trees.trees.len());
                for (t, tree) in trees.trees.iter().enumerate() {
                    let mut steps = Vec::new();
                    let (leaf, value) = walk(t, &tree.nodes, x, |s| steps.push(s))?;
                    m += value;
                    paths.push(TreePath { steps, leaf, value });
                }
                (m, Explanation::Trees { base_score: trees.base_score, paths })
            }
        };
        if !margin.is_finite() {
            return Err(EvalError::MarginNotFinite);
        }
        let margin_threshold = self.file.margin_threshold;
        Ok(Evaluation { margin, margin_threshold, positive: margin >= margin_threshold, explanation })
    }

    fn check_input(&self, x: &[f64]) -> Result<(), EvalError> {
        if x.len() != self.features() {
            return Err(EvalError::WrongLength { expected: self.features(), got: x.len() });
        }
        let linear = matches!(self.file.model, Body::Linear(_));
        for (feature, v) in x.iter().enumerate() {
            if v.is_infinite() {
                return Err(EvalError::Infinite { feature });
            }
            if linear && v.is_nan() {
                return Err(EvalError::Missing { feature });
            }
        }
        Ok(())
    }
}

/// Walks tree `t` from its root to a leaf, calling `step` for each split, and returns the leaf's
/// index and value. A loop, not recursion: the loader bounded the depth and made every child
/// come after its parent, so it ends within `nodes.len()` steps.
fn walk(t: usize, nodes: &[Node], x: &[f64], mut step: impl FnMut(Step)) -> Result<(u32, f64), EvalError> {
    let mut i: u32 = 0;
    for _ in 0..=nodes.len() {
        let at = usize::try_from(i).unwrap_or(usize::MAX);
        let corrupt = || EvalError::Corrupt { tree: t, node: at };
        match nodes.get(at).ok_or_else(corrupt)? {
            Node::Leaf(value) => return Ok((i, *value)),
            Node::Split(s) => {
                let feature = usize::try_from(s.feature).unwrap_or(usize::MAX);
                let value = *x.get(feature).ok_or_else(corrupt)?;
                let went = if value.is_nan() {
                    s.missing
                } else if value < s.threshold {
                    Side::Left
                } else {
                    Side::Right
                };
                step(Step { node: i, feature: s.feature, threshold: s.threshold, value, went });
                i = match went {
                    Side::Left => s.left,
                    Side::Right => s.right,
                };
            }
        }
    }
    Err(EvalError::Corrupt { tree: t, node: usize::try_from(i).unwrap_or(usize::MAX) })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn pinned(text: &str) -> Model {
        let id = id_of(text.as_bytes(), &Limits::default()).expect(text);
        load(text.as_bytes(), &id, &Limits::default()).expect(text)
    }

    fn linear(bias: &str, weights: &str, threshold: &str) -> Model {
        let n = weights.split(',').count();
        pinned(&format!(
            r#"{{"format":1,"features":{n},"margin_threshold":{threshold},"model":{{"linear":{{"bias":{bias},"weights":[{weights}]}}}}}}"#
        ))
    }

    /// Two trees over two features: the first splits on feature 0 at 0.5 (missing goes right),
    /// the second on feature 1 at -1 (missing goes left), then on feature 0 at 2.
    const TREES: &str = r#"{"format":1,"features":2,"feature_names":["a","b"],"margin_threshold":0.25,
        "model":{"trees":{"base_score":0.1,"trees":[
            {"nodes":[{"split":{"feature":0,"threshold":0.5,"left":1,"right":2,"missing":"right"}},{"leaf":0.2},{"leaf":-0.4}]},
            {"nodes":[{"split":{"feature":1,"threshold":-1.0,"left":1,"right":2,"missing":"left"}},{"leaf":0.3},
                {"split":{"feature":0,"threshold":2.0,"left":3,"right":4,"missing":"left"}},{"leaf":0.0},{"leaf":1.5}]}
        ]}}}"#;

    /// Contributions are added in feature order, after the bias. 0.1 + 0.2 + 0.3 is
    /// 0.6000000000000001 left to right and 0.6 in any order that adds 0.2 and 0.3 first, or the
    /// bias last.
    #[test]
    fn linear_sums_in_a_fixed_order() {
        let m = linear("0.1", "1.0,1.0", "0.0");
        let margin = m.margin(&[0.2, 0.3]).expect("margin");
        assert_eq!(margin.to_bits(), 0x3FE3_3333_3333_3334, "{margin}");
        assert_ne!(((0.2f64 + 0.3) + 0.1).to_bits(), margin.to_bits(), "the test must tell orders apart");
        assert_eq!(m.evaluate(&[0.2, 0.3]).expect("evaluate").margin.to_bits(), margin.to_bits());
    }

    /// The product is rounded before it is added. With w = x = 1 + 2^-30, w * x rounds to
    /// 1 + 2^-29 (it drops 2^-60), so adding a bias of -(1 + 2^-29) gives exactly 0; a fused
    /// multiply-add would keep the 2^-60.
    #[test]
    fn products_are_rounded_before_they_are_added() {
        let w = 1.0 + 2f64.powi(-30);
        let bias = -(1.0 + 2f64.powi(-29));
        let m = linear(&format!("{bias:?}"), &format!("{w:?}"), "0.0");
        assert_eq!(m.margin(&[w]).expect("margin").to_bits(), 0);
        assert_eq!(w.mul_add(w, bias).to_bits(), 2f64.powi(-60).to_bits(), "a fused multiply-add keeps it");
    }

    /// Leaves are added in tree order, after the base score.
    #[test]
    fn trees_sum_in_a_fixed_order() {
        let leaf = |v: &str| format!(r#"{{"nodes":[{{"leaf":{v}}}]}}"#);
        let m = pinned(&format!(
            r#"{{"format":1,"features":1,"margin_threshold":0.0,"model":{{"trees":{{"base_score":0.1,"trees":[{},{}]}}}}}}"#,
            leaf("0.2"),
            leaf("0.3")
        ));
        assert_eq!(m.margin(&[0.0]).expect("margin").to_bits(), 0x3FE3_3333_3333_3334);
    }

    #[test]
    fn trees_route_values_and_missing_values() {
        let m = pinned(TREES);
        // (x0, x1) -> leaves: tree 0 left (0.2) when x0 < 0.5; tree 1 left (0.3) when x1 < -1.
        let cases: [([f64; 2], f64); 6] = [
            ([0.0, -2.0], 0.1 + 0.2 + 0.3),
            ([0.5, -2.0], 0.1 + -0.4 + 0.3),
            ([0.0, -1.0], 0.1 + 0.2 + 0.0),
            ([3.0, 0.0], 0.1 + -0.4 + 1.5),
            ([f64::NAN, f64::NAN], 0.1 + -0.4 + 0.3),
            ([2.0, f64::NAN], 0.1 + -0.4 + 0.3),
        ];
        for (x, want) in cases {
            let got = m.margin(&x).expect("margin");
            assert_eq!(got.to_bits(), want.to_bits(), "{x:?}: {got} != {want}");
        }
    }

    #[test]
    fn tree_explanations_give_the_path() {
        let m = pinned(TREES);
        let e = m.evaluate(&[3.0, 0.0]).expect("evaluate");
        assert_eq!(e.margin, m.margin(&[3.0, 0.0]).expect("margin"));
        assert!(e.positive, "{} >= 0.25", e.margin);
        let Explanation::Trees { base_score, paths } = e.explanation else { panic!("trees") };
        assert_eq!(base_score, 0.1);
        assert_eq!(paths.len(), 2);
        let step = |node, feature, threshold, value, went| Step { node, feature, threshold, value, went };
        assert_eq!(paths[0], TreePath { steps: vec![step(0, 0, 0.5, 3.0, Side::Right)], leaf: 2, value: -0.4 });
        assert_eq!(
            paths[1],
            TreePath { steps: vec![step(0, 1, -1.0, 0.0, Side::Right), step(2, 0, 2.0, 3.0, Side::Right)], leaf: 4, value: 1.5 }
        );
        assert_eq!(m.feature_name(1), Some("b"));
        assert_eq!(m.feature_name(2), None);
        assert_eq!(m.kind(), Kind::Trees);
    }

    #[test]
    fn linear_explanations_give_each_contribution() {
        let m = linear("1.0", "2.0,-0.5,0.0", "1.5");
        let e = m.evaluate(&[1.0, 4.0, 9.0]).expect("evaluate");
        assert_eq!(e.explanation, Explanation::Linear { bias: 1.0, contributions: vec![2.0, -2.0, 0.0] });
        assert_eq!((e.margin, e.margin_threshold, e.positive), (1.0, 1.5, false));
        // The threshold is compared on the margin, inclusive.
        assert!(linear("0.0", "1.0", "1.5").evaluate(&[1.5]).expect("evaluate").positive);
        assert_eq!(m.kind(), Kind::Linear);
        assert_eq!(m.feature_name(0), None);
    }

    #[test]
    fn bad_inputs_are_errors() {
        let l = linear("0.0", "1.0,1.0", "0.0");
        assert_eq!(l.margin(&[1.0]), Err(EvalError::WrongLength { expected: 2, got: 1 }));
        assert_eq!(l.margin(&[1.0, f64::INFINITY]), Err(EvalError::Infinite { feature: 1 }));
        assert_eq!(l.margin(&[f64::NAN, 1.0]), Err(EvalError::Missing { feature: 0 }));
        assert_eq!(l.evaluate(&[f64::NAN, 1.0]), Err(EvalError::Missing { feature: 0 }));
        assert_eq!(l.margin(&[f64::MAX, f64::MAX]), Err(EvalError::MarginNotFinite));
        assert_eq!(l.evaluate(&[f64::MAX, f64::MAX]), Err(EvalError::MarginNotFinite));
        let t = pinned(TREES);
        assert_eq!(t.margin(&[f64::NEG_INFINITY, 0.0]), Err(EvalError::Infinite { feature: 0 }));
        assert_eq!(t.evaluate(&[0.0, 0.0, 0.0]), Err(EvalError::WrongLength { expected: 2, got: 3 }));
    }

    #[test]
    fn a_pin_is_required_and_must_match() {
        let bytes = TREES.as_bytes();
        let id = id_of(bytes, &Limits::default()).expect("id");
        let m = load(bytes, &id, &Limits::default()).expect("pinned");
        assert_eq!(m.id(), &id);
        // Another value is another id, and the pin refuses it.
        let changed = TREES.replace("1.5", "1.25");
        let err = load(changed.as_bytes(), &id, &Limits::default()).expect_err("changed");
        let actual = id_of(changed.as_bytes(), &Limits::default()).expect("id");
        assert_eq!(err, LoadError::HashMismatch { expected: id.to_string(), actual: actual.to_string() });
        // A pin of the right shape that matches nothing is refused too.
        let other = ModelId::parse(&format!("sha256:{}", "0".repeat(64))).expect("syntax");
        assert!(matches!(load(bytes, &other, &Limits::default()), Err(LoadError::HashMismatch { .. })));
    }

    /// Whitespace, key order and how a number is spelled don't change the id; the canonical form
    /// reads back to the same model and the same id.
    #[test]
    fn the_id_is_of_the_canonical_form() {
        let m = pinned(TREES);
        let reordered = r#"{ "model": {"trees": {"trees": [
              {"nodes": [{"split": {"missing": "right", "right": 2, "left": 1, "threshold": 5e-1, "feature": 0}}, {"leaf": 0.20}, {"leaf": -4e-1}]},
              {"nodes": [{"split": {"feature": 1, "threshold": -1, "left": 1, "right": 2, "missing": "left"}}, {"leaf": 0.3},
                {"split": {"feature": 0, "threshold": 2, "left": 3, "right": 4, "missing": "left"}}, {"leaf": 0}, {"leaf": 1.5}]}],
            "base_score": 0.1}},
            "margin_threshold": 0.25, "feature_names": ["a", "b"], "features": 2, "format": 1 }"#;
        let again = load(reordered.as_bytes(), m.id(), &Limits::default()).expect("same id");
        assert_eq!(again.canonical(), m.canonical());
        let canonical = m.canonical();
        assert_eq!(load(&canonical, m.id(), &Limits::default()).expect("canonical loads"), m);
        assert!(canonical.ends_with(b"}\n") && !canonical[..canonical.len() - 1].contains(&b'\n'));
        assert!(
            String::from_utf8_lossy(&canonical)
                .starts_with(r#"{"format":1,"features":2,"feature_names":["a","b"],"margin_threshold":2.5e-1,"model":"#)
        );
    }

    /// The canonical form and id of a small model are pinned, so a change to either is a visible
    /// format change.
    #[test]
    fn the_canonical_form_is_pinned() {
        let m = linear("0.5", "1.0,-2.0", "0.0");
        // printf 'tot-model-v1\n%s' "$canonical" | shasum -a 256
        assert_eq!(
            String::from_utf8_lossy(&m.canonical()),
            "{\"format\":1,\"features\":2,\"margin_threshold\":0e0,\"model\":{\"linear\":{\"bias\":5e-1,\"weights\":[1e0,-2e0]}}}\n"
        );
        assert_eq!(m.id().as_str(), "sha256:3353eaaa239e70753d3ae6eb52f81c7134d48dda85b4e3e92a8f9f7edd58e07c");
    }

    #[test]
    fn files_are_read_with_a_bound() {
        let dir = tot_testkit::Scratch::new("model-file");
        let path = dir.join("m.json");
        std::fs::write(&path, TREES).expect("write");
        let id = id_of(TREES.as_bytes(), &Limits::default()).expect("id");
        assert_eq!(load_file(&path, &id, &Limits::default()).map(|m| m.id().clone()), Ok(id.clone()));
        let small = Limits { max_bytes: 64, ..Limits::default() };
        assert_eq!(load_file(&path, &id, &small), Err(LoadError::TooLarge { what: "file", limit: 64 }));
        assert!(matches!(load_file(&dir.join("absent.json"), &id, &Limits::default()), Err(LoadError::Io(_))));
    }
}
