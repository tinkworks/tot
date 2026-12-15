//! Trains the three toy models on the synthetic data and writes, into the directory given:
//! the test set, each model in the own evaluator's files (`*.json`; the trees in a subset of
//! XGBoost's JSON layout) and as ONNX (`*.onnx`), and `gen`'s own probabilities for the test set
//! (`ref-*.f32`), which every runtime is checked against.
//!
//! Training is deliberately simple (full-batch gradient descent, histogram trees, plain SGD): the
//! models only need to be realistic in size and shape, not good.

use prost::Message;
use rt_common::{FEATURES, Rng, TEST_ROWS, TRAIN_ROWS, dataset, sigmoid, write_f32s};
use serde_json::json;
use std::path::Path;
use tract_onnx::pb;

const TREES: usize = 100;
const DEPTH: usize = 4;
const BINS: usize = 32;
const HIDDEN: usize = 16;

fn main() {
    let dir = std::env::args().nth(1).expect("usage: rt-gen <out dir>");
    let dir = Path::new(&dir);
    std::fs::create_dir_all(dir).expect("create out dir");
    let (x, y) = dataset(TRAIN_ROWS, 1);
    let (tx, ty) = dataset(TEST_ROWS, 2);
    write_f32s(&dir.join("test-x.f32"), &tx);
    std::fs::write(dir.join("test-y.u8"), &ty).expect("write test-y.u8");

    let linear = Linear::train(&x, &y);
    linear.write(dir);
    reference(dir, "linear", &tx, &ty, |r| linear.predict(r));

    let gbdt = Gbdt::train(&x, &y);
    gbdt.write(dir);
    reference(dir, "gbdt", &tx, &ty, |r| gbdt.predict(r));

    let mlp = Mlp::train(&x, &y);
    mlp.write(dir);
    reference(dir, "mlp", &tx, &ty, |r| mlp.predict(r));
}

fn rows(x: &[f32]) -> impl Iterator<Item = &[f32]> {
    x.as_chunks::<FEATURES>().0.iter().map(|r| &r[..])
}

/// Writes gen's probabilities for the test set and prints the model's test accuracy.
fn reference(dir: &Path, name: &str, tx: &[f32], ty: &[u8], predict: impl Fn(&[f32]) -> f64) {
    let ps: Vec<f32> = rows(tx).map(|r| predict(r) as f32).collect();
    let correct = ps.iter().zip(ty).filter(|&(p, &y)| u8::from(*p >= 0.5) == y).count();
    println!("{name}: test accuracy {:.4}", correct as f64 / ty.len() as f64);
    write_f32s(&dir.join(format!("ref-{name}.f32")), &ps);
}

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&w| w as f32).collect()
}

/// Rounds to f32 and back, so the reference uses exactly the weights the files hold.
fn r(v: f64) -> f64 {
    f64::from(v as f32)
}

// ---------------------------------------------------------------------------------------------
// Logistic regression.

struct Linear {
    w: Vec<f64>,
    b: f64,
}

impl Linear {
    fn train(x: &[f32], y: &[u8]) -> Self {
        let (mut w, mut b) = (vec![0.0; FEATURES], 0.0);
        let n = y.len() as f64;
        for _ in 0..300 {
            let mut gw = vec![0.0; FEATURES];
            let mut gb = 0.0;
            for (row, &yi) in rows(x).zip(y) {
                let z = b + row.iter().zip(&w).map(|(&v, wi)| f64::from(v) * wi).sum::<f64>();
                let g = sigmoid(z) - f64::from(yi);
                gb += g;
                for (gwi, &v) in gw.iter_mut().zip(row) {
                    *gwi += g * f64::from(v);
                }
            }
            b -= 0.5 * gb / n;
            for (wi, gwi) in w.iter_mut().zip(&gw) {
                *wi -= 0.5 * gwi / n;
            }
        }
        Self { w: w.into_iter().map(r).collect(), b: r(b) }
    }

    fn predict(&self, row: &[f32]) -> f64 {
        sigmoid(self.b + row.iter().zip(&self.w).map(|(&v, w)| f64::from(v) * w).sum::<f64>())
    }

    fn write(&self, dir: &Path) {
        let model = json!({ "bias": self.b as f32, "weights": f32s(&self.w) });
        std::fs::write(dir.join("linear.json"), model.to_string()).expect("write linear.json");
        let nodes = vec![
            node("MatMul", &["X", "W"], &["t"], vec![]),
            node("Add", &["t", "B"], &["z"], vec![]),
            node("Sigmoid", &["z"], &["prob"], vec![]),
        ];
        let inits = vec![tensor("W", &[FEATURES, 1], f32s(&self.w)), tensor("B", &[1], vec![self.b as f32])];
        write_onnx(dir, "linear", nodes, inits, vec![output("prob", pb::tensor_proto::DataType::Float)]);
    }
}

// ---------------------------------------------------------------------------------------------
// Gradient-boosted trees: logistic loss, Newton leaves, histogram splits on quantile cuts.

enum Node {
    Leaf(f64),
    Split { feature: usize, threshold: f32, left: usize, right: usize },
}

struct Gbdt {
    /// The margin every tree adds to: logit of the training base rate.
    base: f64,
    trees: Vec<Vec<Node>>,
}

fn eval_tree(tree: &[Node], row: &[f32]) -> f64 {
    let mut i = 0;
    loop {
        match tree[i] {
            Node::Leaf(v) => return v,
            Node::Split { feature, threshold, left, right } => i = if row[feature] < threshold { left } else { right },
        }
    }
}

struct Grower<'a> {
    bins: &'a [u8],
    cuts: &'a [Vec<f32>],
    g: &'a [f64],
    h: &'a [f64],
    nodes: Vec<Node>,
}

impl Grower<'_> {
    const LAMBDA: f64 = 1.0;
    const RATE: f64 = 0.1;

    fn leaf(&mut self, idx: &[usize]) -> usize {
        let (g, h) = idx.iter().fold((0.0, 0.0), |(g, h), &i| (g + self.g[i], h + self.h[i]));
        self.nodes.push(Node::Leaf(r(-Self::RATE * g / (h + Self::LAMBDA))));
        self.nodes.len() - 1
    }

    fn grow(&mut self, idx: &[usize], depth: usize) -> usize {
        if depth == DEPTH || idx.len() < 20 {
            return self.leaf(idx);
        }
        let (gt, ht) = idx.iter().fold((0.0, 0.0), |(g, h), &i| (g + self.g[i], h + self.h[i]));
        let parent = gt * gt / (ht + Self::LAMBDA);
        let mut best = (1e-6, 0, 0);
        for f in 0..FEATURES {
            let mut hist = [(0.0, 0.0); BINS];
            for &i in idx {
                let b = &mut hist[self.bins[i * FEATURES + f] as usize];
                b.0 += self.g[i];
                b.1 += self.h[i];
            }
            let (mut gl, mut hl) = (0.0, 0.0);
            for (k, &(g, h)) in hist.iter().enumerate().take(self.cuts[f].len()) {
                gl += g;
                hl += h;
                let (gr, hr) = (gt - gl, ht - hl);
                let gain = gl * gl / (hl + Self::LAMBDA) + gr * gr / (hr + Self::LAMBDA) - parent;
                if gain > best.0 {
                    best = (gain, f, k);
                }
            }
        }
        if best.0 <= 1e-6 {
            return self.leaf(idx);
        }
        let (_, feature, k) = best;
        let (l, rt): (Vec<usize>, Vec<usize>) = idx.iter().partition(|&&i| self.bins[i * FEATURES + feature] as usize <= k);
        if l.is_empty() || rt.is_empty() {
            return self.leaf(idx);
        }
        let at = self.nodes.len();
        self.nodes.push(Node::Leaf(0.0));
        let left = self.grow(&l, depth + 1);
        let right = self.grow(&rt, depth + 1);
        self.nodes[at] = Node::Split { feature, threshold: self.cuts[feature][k], left, right };
        at
    }
}

impl Gbdt {
    fn train(x: &[f32], y: &[u8]) -> Self {
        let n = y.len();
        // Quantile cuts per feature; a value's bin is the number of cuts at or below it, so
        // `x < cuts[k]` exactly when its bin is at most k.
        let cuts: Vec<Vec<f32>> = (0..FEATURES)
            .map(|f| {
                let mut col: Vec<f32> = (0..n).map(|i| x[i * FEATURES + f]).collect();
                col.sort_by(f32::total_cmp);
                let mut c: Vec<f32> = (1..BINS).map(|k| col[k * n / BINS]).collect();
                c.dedup();
                c
            })
            .collect();
        let bins: Vec<u8> =
            (0..n * FEATURES).map(|j| u8::try_from(cuts[j % FEATURES].partition_point(|&c| c <= x[j])).expect("< 256 bins")).collect();
        let rate = y.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
        let base = r((rate / (1.0 - rate)).ln());
        let mut margin = vec![base; n];
        let mut trees = Vec::with_capacity(TREES);
        for _ in 0..TREES {
            let p: Vec<f64> = margin.iter().map(|&m| sigmoid(m)).collect();
            let g: Vec<f64> = p.iter().zip(y).map(|(p, &y)| p - f64::from(y)).collect();
            let h: Vec<f64> = p.iter().map(|p| (p * (1.0 - p)).max(1e-12)).collect();
            let mut grower = Grower { bins: &bins, cuts: &cuts, g: &g, h: &h, nodes: Vec::new() };
            let idx: Vec<usize> = (0..n).collect();
            grower.grow(&idx, 0);
            for (m, row) in margin.iter_mut().zip(rows(x)) {
                *m += eval_tree(&grower.nodes, row);
            }
            trees.push(grower.nodes);
        }
        Self { base, trees }
    }

    fn predict(&self, row: &[f32]) -> f64 {
        sigmoid(self.base + self.trees.iter().map(|t| eval_tree(t, row)).sum::<f64>())
    }

    fn write(&self, dir: &Path) {
        // A subset of XGBoost's JSON model layout: per tree, parallel arrays indexed by node id;
        // a leaf has left_children = -1 and its value in split_conditions; go left when x < split.
        let trees: Vec<_> = self
            .trees
            .iter()
            .map(|t| {
                let mut lc = Vec::new();
                let mut rc = Vec::new();
                let mut si = Vec::new();
                let mut sc = Vec::new();
                for n in t {
                    match *n {
                        Node::Leaf(v) => {
                            lc.push(-1);
                            rc.push(-1);
                            si.push(0);
                            sc.push(v as f32);
                        }
                        Node::Split { feature, threshold, left, right } => {
                            lc.push(i64::try_from(left).expect("node id"));
                            rc.push(i64::try_from(right).expect("node id"));
                            si.push(feature);
                            sc.push(threshold);
                        }
                    }
                }
                json!({ "left_children": lc, "right_children": rc, "split_indices": si, "split_conditions": sc })
            })
            .collect();
        let model = json!({ "learner": {
            "learner_model_param": { "base_score": format!("{:E}", sigmoid(self.base) as f32), "num_feature": FEATURES.to_string() },
            "objective": { "name": "binary:logistic" },
            "gradient_booster": { "name": "gbtree", "model": { "trees": trees } },
        }});
        std::fs::write(dir.join("gbdt.json"), model.to_string()).expect("write gbdt.json");

        // ONNX-ML TreeEnsembleClassifier (ai.onnx.ml opset 3; tract has no opset-5 TreeEnsemble).
        // The base margin is folded into tree 0's leaves, so no runtime's base_values rule matters.
        let mut a = TreeAttrs::default();
        for (t, tree) in self.trees.iter().enumerate() {
            for (id, n) in tree.iter().enumerate() {
                a.tree.push(t as i64);
                a.node.push(id as i64);
                match *n {
                    Node::Leaf(v) => {
                        a.feature.push(0);
                        a.value.push(0.0);
                        a.mode.push(b"LEAF".to_vec());
                        a.yes.push(0);
                        a.no.push(0);
                        a.c_tree.push(t as i64);
                        a.c_node.push(id as i64);
                        a.c_id.push(1);
                        a.c_weight.push(if t == 0 { (v + self.base) as f32 } else { v as f32 });
                    }
                    Node::Split { feature, threshold, left, right } => {
                        a.feature.push(feature as i64);
                        a.value.push(threshold);
                        a.mode.push(b"BRANCH_LT".to_vec());
                        a.yes.push(left as i64);
                        a.no.push(right as i64);
                    }
                }
            }
        }
        let attrs = vec![
            ints("nodes_treeids", a.tree),
            ints("nodes_nodeids", a.node),
            ints("nodes_featureids", a.feature),
            floats("nodes_values", a.value),
            strings("nodes_modes", a.mode),
            ints("nodes_truenodeids", a.yes),
            ints("nodes_falsenodeids", a.no),
            ints("class_treeids", a.c_tree),
            ints("class_nodeids", a.c_node),
            ints("class_ids", a.c_id),
            floats("class_weights", a.c_weight),
            ints("classlabels_int64s", vec![0, 1]),
            strings("post_transform", vec![b"LOGISTIC".to_vec()]),
        ];
        let mut n = node("TreeEnsembleClassifier", &["X"], &["label", "prob"], attrs);
        n.domain = "ai.onnx.ml".into();
        let outputs = vec![output("label", pb::tensor_proto::DataType::Int64), output("prob", pb::tensor_proto::DataType::Float)];
        write_onnx(dir, "gbdt", vec![n], vec![], outputs);
    }
}

#[derive(Default)]
struct TreeAttrs {
    tree: Vec<i64>,
    node: Vec<i64>,
    feature: Vec<i64>,
    value: Vec<f32>,
    mode: Vec<Vec<u8>>,
    yes: Vec<i64>,
    no: Vec<i64>,
    c_tree: Vec<i64>,
    c_node: Vec<i64>,
    c_id: Vec<i64>,
    c_weight: Vec<f32>,
}

// ---------------------------------------------------------------------------------------------
// A small MLP: 32 -> 16 ReLU -> 1 sigmoid.

struct Mlp {
    /// `HIDDEN` rows of `FEATURES` weights.
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: f64,
}

impl Mlp {
    fn hidden(&self, row: &[f32]) -> Vec<f64> {
        (0..HIDDEN)
            .map(|j| {
                let w = &self.w1[j * FEATURES..(j + 1) * FEATURES];
                (self.b1[j] + row.iter().zip(w).map(|(&v, w)| f64::from(v) * w).sum::<f64>()).max(0.0)
            })
            .collect()
    }

    fn predict(&self, row: &[f32]) -> f64 {
        let h = self.hidden(row);
        sigmoid(self.b2 + h.iter().zip(&self.w2).map(|(h, w)| h * w).sum::<f64>())
    }

    fn train(x: &[f32], y: &[u8]) -> Self {
        let mut rng = Rng::new(3);
        let scale = (2.0 / FEATURES as f64).sqrt();
        let mut m = Self {
            w1: (0..HIDDEN * FEATURES).map(|_| rng.normal() * scale).collect(),
            b1: vec![0.0; HIDDEN],
            w2: (0..HIDDEN).map(|_| rng.normal() * (2.0 / HIDDEN as f64).sqrt()).collect(),
            b2: 0.0,
        };
        let n = y.len();
        let lr = 0.05;
        for _ in 0..15 {
            for _ in 0..n {
                let k = (rng.next_u64() % n as u64) as usize;
                let row = &x[k * FEATURES..(k + 1) * FEATURES];
                let h = m.hidden(row);
                let g = m.predict(row) - f64::from(y[k]);
                for (j, &hj) in h.iter().enumerate() {
                    if hj > 0.0 {
                        let gh = g * m.w2[j];
                        m.b1[j] -= lr * gh;
                        for (w, &v) in m.w1[j * FEATURES..(j + 1) * FEATURES].iter_mut().zip(row) {
                            *w -= lr * gh * f64::from(v);
                        }
                    }
                    m.w2[j] -= lr * g * hj;
                }
                m.b2 -= lr * g;
            }
        }
        Self {
            w1: m.w1.into_iter().map(r).collect(),
            b1: m.b1.into_iter().map(r).collect(),
            w2: m.w2.into_iter().map(r).collect(),
            b2: r(m.b2),
        }
    }

    fn write(&self, dir: &Path) {
        let model = json!({ "w1": f32s(&self.w1), "b1": f32s(&self.b1), "w2": f32s(&self.w2), "b2": self.b2 as f32 });
        std::fs::write(dir.join("mlp.json"), model.to_string()).expect("write mlp.json");
        let nodes = vec![
            node("Gemm", &["X", "W1", "B1"], &["h"], vec![int("transB", 1)]),
            node("Relu", &["h"], &["a"], vec![]),
            node("Gemm", &["a", "W2", "B2"], &["z"], vec![int("transB", 1)]),
            node("Sigmoid", &["z"], &["prob"], vec![]),
        ];
        let inits = vec![
            tensor("W1", &[HIDDEN, FEATURES], f32s(&self.w1)),
            tensor("B1", &[HIDDEN], f32s(&self.b1)),
            tensor("W2", &[1, HIDDEN], f32s(&self.w2)),
            tensor("B2", &[1], vec![self.b2 as f32]),
        ];
        write_onnx(dir, "mlp", nodes, inits, vec![output("prob", pb::tensor_proto::DataType::Float)]);
    }
}

// ---------------------------------------------------------------------------------------------
// ONNX protobuf, built with tract's generated types.

fn node(op: &str, inputs: &[&str], outputs: &[&str], attribute: Vec<pb::AttributeProto>) -> pb::NodeProto {
    pb::NodeProto {
        op_type: op.into(),
        name: format!("{op}_{}", outputs[0]),
        input: inputs.iter().map(|s| (*s).to_owned()).collect(),
        output: outputs.iter().map(|s| (*s).to_owned()).collect(),
        attribute,
        ..Default::default()
    }
}

fn attr(name: &str, ty: pb::attribute_proto::AttributeType) -> pb::AttributeProto {
    pb::AttributeProto { name: name.into(), r#type: ty as i32, ..Default::default() }
}

fn int(name: &str, i: i64) -> pb::AttributeProto {
    pb::AttributeProto { i, ..attr(name, pb::attribute_proto::AttributeType::Int) }
}

fn ints(name: &str, ints: Vec<i64>) -> pb::AttributeProto {
    pb::AttributeProto { ints, ..attr(name, pb::attribute_proto::AttributeType::Ints) }
}

fn floats(name: &str, floats: Vec<f32>) -> pb::AttributeProto {
    pb::AttributeProto { floats, ..attr(name, pb::attribute_proto::AttributeType::Floats) }
}

fn strings(name: &str, strings: Vec<Vec<u8>>) -> pb::AttributeProto {
    if strings.len() == 1 && !name.starts_with("nodes_") {
        let s = strings.into_iter().next().unwrap_or_default();
        return pb::AttributeProto { s, ..attr(name, pb::attribute_proto::AttributeType::String) };
    }
    pb::AttributeProto { strings, ..attr(name, pb::attribute_proto::AttributeType::Strings) }
}

fn tensor(name: &str, dims: &[usize], data: Vec<f32>) -> pb::TensorProto {
    pb::TensorProto {
        name: name.into(),
        dims: dims.iter().map(|&d| d as i64).collect(),
        data_type: pb::tensor_proto::DataType::Float as i32,
        float_data: data,
        ..Default::default()
    }
}

fn value_info(name: &str, ty: pb::tensor_proto::DataType, shape: Option<pb::TensorShapeProto>) -> pb::ValueInfoProto {
    pb::ValueInfoProto {
        name: name.into(),
        r#type: Some(pb::TypeProto {
            value: Some(pb::type_proto::Value::TensorType(pb::type_proto::Tensor { elem_type: ty as i32, shape })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn output(name: &str, ty: pb::tensor_proto::DataType) -> pb::ValueInfoProto {
    value_info(name, ty, None)
}

fn write_onnx(dir: &Path, name: &str, node: Vec<pb::NodeProto>, initializer: Vec<pb::TensorProto>, output: Vec<pb::ValueInfoProto>) {
    use pb::tensor_shape_proto::{Dimension, dimension::Value};
    let shape = pb::TensorShapeProto {
        dim: vec![
            Dimension { value: Some(Value::DimParam("N".into())), ..Default::default() },
            Dimension { value: Some(Value::DimValue(FEATURES as i64)), ..Default::default() },
        ],
    };
    let graph = pb::GraphProto {
        name: name.into(),
        node,
        initializer,
        input: vec![value_info("X", pb::tensor_proto::DataType::Float, Some(shape))],
        output,
        ..Default::default()
    };
    let model = pb::ModelProto {
        ir_version: 8,
        producer_name: "tot-bench-gen".into(),
        opset_import: vec![
            pb::OperatorSetIdProto { domain: String::new(), version: 13 },
            pb::OperatorSetIdProto { domain: "ai.onnx.ml".into(), version: 3 },
        ],
        graph: Some(graph),
        ..Default::default()
    };
    std::fs::write(dir.join(format!("{name}.onnx")), model.encode_to_vec()).expect("write onnx");
}
