//! Candidate 1: an own evaluator in plain Rust. Reads `gen`'s JSON files (the trees in a subset
//! of XGBoost's JSON layout), flattens them, and scores with no allocation per decision.

#![expect(clippy::disallowed_methods, reason = "a benchmark: wall time is what it measures")]

use rt_common::{Args, BATCH, FEATURES, TestSet, measure};
use serde::Deserialize;
use std::time::Instant;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[derive(Deserialize)]
struct Linear {
    bias: f32,
    weights: Vec<f32>,
}

impl Linear {
    fn decide(&self, row: &[f32]) -> f32 {
        sigmoid(self.bias + row.iter().zip(&self.weights).map(|(v, w)| v * w).sum::<f32>())
    }
}

#[derive(Deserialize)]
struct Mlp {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: f32,
}

impl Mlp {
    fn decide(&self, row: &[f32]) -> f32 {
        let mut z = self.b2;
        for (j, (b, w2)) in self.b1.iter().zip(&self.w2).enumerate() {
            let w = &self.w1[j * FEATURES..(j + 1) * FEATURES];
            let h = b + row.iter().zip(w).map(|(v, w)| v * w).sum::<f32>();
            z += h.max(0.0) * w2;
        }
        sigmoid(z)
    }
}

// The XGBoost JSON subset gen writes.
#[derive(Deserialize)]
struct XgbFile {
    learner: Learner,
}
#[derive(Deserialize)]
struct Learner {
    learner_model_param: Param,
    gradient_booster: Booster,
}
#[derive(Deserialize)]
struct Param {
    base_score: String,
}
#[derive(Deserialize)]
struct Booster {
    model: BoosterModel,
}
#[derive(Deserialize)]
struct BoosterModel {
    trees: Vec<XgbTree>,
}
#[derive(Deserialize)]
struct XgbTree {
    left_children: Vec<i64>,
    right_children: Vec<i64>,
    split_indices: Vec<u32>,
    split_conditions: Vec<f32>,
}

/// All trees' nodes in one array. A split goes to `left` when `x[feature] < value`, else to
/// `right`. A leaf has `feature == LEAF` and its score in `value`.
#[derive(Clone, Copy)]
struct Node {
    feature: u32,
    value: f32,
    left: u32,
    right: u32,
}

const LEAF: u32 = u32::MAX;

struct Gbdt {
    base: f32,
    roots: Vec<u32>,
    nodes: Vec<Node>,
}

impl Gbdt {
    fn from_xgb(file: XgbFile) -> Self {
        let p: f32 = file.learner.learner_model_param.base_score.parse().expect("base_score");
        let base = (p / (1.0 - p)).ln();
        let mut nodes = Vec::new();
        let mut roots = Vec::new();
        for t in file.learner.gradient_booster.model.trees {
            let off = u32::try_from(nodes.len()).expect("node count");
            roots.push(off);
            let n = t.left_children.len();
            assert!(t.right_children.len() == n && t.split_indices.len() == n && t.split_conditions.len() == n);
            for i in 0..n {
                let child = |c: i64| {
                    let c = u32::try_from(c).expect("child id");
                    assert!((c as usize) < n, "child out of range");
                    off + c
                };
                nodes.push(if t.left_children[i] < 0 {
                    Node { feature: LEAF, value: t.split_conditions[i], left: 0, right: 0 }
                } else {
                    let feature = t.split_indices[i];
                    assert!((feature as usize) < FEATURES, "feature out of range");
                    Node { feature, value: t.split_conditions[i], left: child(t.left_children[i]), right: child(t.right_children[i]) }
                });
            }
        }
        Self { base, roots, nodes }
    }

    fn decide(&self, row: &[f32]) -> f32 {
        let mut margin = self.base;
        for &root in &self.roots {
            let mut n = self.nodes[root as usize];
            while n.feature != LEAF {
                let next = if row[n.feature as usize] < n.value { n.left } else { n.right };
                n = self.nodes[next as usize];
            }
            margin += n.value;
        }
        sigmoid(margin)
    }
}

fn read<T: for<'de> Deserialize<'de>>(args: &Args) -> T {
    let path = args.dir.join(format!("{}.json", args.model));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn bench(args: &Args, data: &TestSet, start: Instant, decide: impl Fn(&[f32]) -> f32) {
    let load = start.elapsed();
    let mut out = vec![0f32; BATCH];
    measure("own", &args.model, load, data, &mut |r| decide(r), &mut |rows| {
        for (o, r) in out.iter_mut().zip(rows.as_chunks::<FEATURES>().0) {
            *o = decide(r);
        }
        out.clone()
    });
}

fn main() {
    let args = Args::parse();
    let data = TestSet::load(&args.dir, &args.model);
    let t = Instant::now();
    match args.model.as_str() {
        "linear" => {
            let m: Linear = read(&args);
            assert_eq!(m.weights.len(), FEATURES);
            bench(&args, &data, t, |r| m.decide(r));
        }
        "gbdt" => {
            let m = Gbdt::from_xgb(read(&args));
            bench(&args, &data, t, |r| m.decide(r));
        }
        _ => {
            let m: Mlp = read(&args);
            assert_eq!(m.w1.len(), m.b1.len() * FEATURES);
            bench(&args, &data, t, |r| m.decide(r));
        }
    }
}
