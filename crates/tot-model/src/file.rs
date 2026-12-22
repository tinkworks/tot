//! The model file: its JSON shape, the limits a loader enforces, and the rules a parsed file must
//! meet. docs/model-format.md is the specification; this module is its code.
//!
//! Everything here reads untrusted bytes, so it never panics and uses checked arithmetic.
#![deny(clippy::arithmetic_side_effects)]

use std::collections::{BTreeMap, HashSet};
use std::fmt;

use serde::Deserialize;
use serde::de::{Deserializer, MapAccess, Visitor};

use crate::error::LoadError;

/// The `format` version of a model with no `text` block. This code reads and writes it.
pub const FORMAT: u32 = 1;

/// The `format` version of a text model: version 1 plus the `text` block (docs/model-format.md).
/// This code reads and writes it too; a file with a `text` block must say 2, and one without must
/// say 1, so a model has one spelling and one id.
pub const TEXT_FORMAT: u32 = 2;

/// The smallest and largest inverse document frequency a `text` block may hold. sklearn's smoothed
/// IDF is between 1 and `1 + ln(n + 1)`, about 22 for a billion documents; the bounds keep every
/// TF-IDF value's square and the sum of the squares far from underflow and overflow.
pub const MIN_IDF: f64 = 1e-6;
pub const MAX_IDF: f64 = 1e6;

/// Bounds on what a loader accepts, so a hostile or corrupt file can't exhaust memory or time.
/// Every bound is checked before the model can be evaluated; evaluation then costs at most
/// `max_depth` steps a tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Largest file, in bytes. Parsing builds every list and map before the count limits are
    /// checked, so it can peak at about 12 times the file size in memory (a 32 MiB file of short
    /// feature names or `meta` keys peaked near 390 MB).
    pub max_bytes: usize,
    /// Most input features.
    pub max_features: u32,
    /// Most trees in an ensemble.
    pub max_trees: usize,
    /// Most nodes, summed over every tree of an ensemble.
    pub max_nodes: usize,
    /// Deepest leaf: the most splits on any path from a root.
    pub max_depth: u32,
    /// Most `meta` entries.
    pub max_meta: usize,
    /// Longest feature name, `meta` key or `meta` value, in bytes.
    pub max_string_bytes: usize,
    /// Most terms in a text model's vocabulary (its features, when it has a `text` block). An
    /// explanation holds one contribution per term, so this bounds a decision's memory too.
    pub max_vocabulary: u32,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_bytes: 32 << 20,
            max_features: 65_536,
            max_trees: 10_000,
            max_nodes: 1_000_000,
            max_depth: 64,
            max_meta: 64,
            max_string_bytes: 1024,
            max_vocabulary: 32_768,
        }
    }
}

/// A model file, as parsed. Field order is the canonical order (`id::canonical` writes it).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct File {
    pub(crate) format: u32,
    pub(crate) features: u32,
    pub(crate) input_precision: Precision,
    #[serde(default)]
    pub(crate) feature_names: Option<Vec<String>>,
    pub(crate) margin_threshold: f64,
    #[serde(default, deserialize_with = "unique_keys")]
    pub(crate) meta: BTreeMap<String, String>,
    /// A text model's inverse document frequencies, `format` 2 only.
    #[serde(default)]
    pub(crate) text: Option<Text>,
    pub(crate) model: Body,
}

/// The `text` block: one inverse document frequency per feature, the feature names being the
/// vocabulary (docs/model-format.md#text-models).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Text {
    pub(crate) idf: Vec<f64>,
}

/// How an input value is read before the model uses it: `f32` rounds it to the nearest `f32`
/// (`x as f32`, as `XGBoost` does), `f64` uses it as given. Arithmetic is `f64` either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    F32,
    F64,
}

impl Precision {
    /// `x` as the model reads it: rounded to the nearest `f32` and widened back, or unchanged. A
    /// value past the `f32` range rounds to an infinity; NaN stays NaN.
    #[inline]
    pub(crate) fn read(self, x: f64) -> f64 {
        match self {
            #[expect(clippy::cast_possible_truncation, reason = "rounding to f32 is what this precision means")]
            Precision::F32 => f64::from(x as f32),
            Precision::F64 => x,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Precision::F32 => "f32",
            Precision::F64 => "f64",
        }
    }
}

/// The model itself: one key, `linear` or `trees`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Body {
    Linear(Linear),
    Trees(Trees),
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Linear {
    pub(crate) bias: f64,
    pub(crate) weights: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Trees {
    pub(crate) base_score: f64,
    pub(crate) trees: Vec<Tree>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Tree {
    pub(crate) nodes: Vec<Node>,
}

/// One node: `{"split": {...}}` or `{"leaf": value}`.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Node {
    Split(Split),
    Leaf(f64),
}

/// Go to `left` when `x[feature] < threshold`, to `right` when not, and to the `missing` side
/// when `x[feature]` is NaN.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Split {
    pub(crate) feature: u32,
    pub(crate) threshold: f64,
    pub(crate) left: u32,
    pub(crate) right: u32,
    pub(crate) missing: Side,
}

/// Which child a split sends a value to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Left,
    Right,
}

/// Just the version, read before the rest so a newer file says so instead of failing on a field
/// this code does not know. Other fields are skipped unread.
#[derive(Deserialize)]
struct Version {
    format: Option<u64>,
}

/// Parses `bytes` as a model file and checks every rule of the format and every bound of
/// `limits`.
pub(crate) fn parse(bytes: &[u8], limits: &Limits) -> Result<File, LoadError> {
    if bytes.len() > limits.max_bytes {
        return Err(LoadError::TooLarge { what: "file", limit: as_u64(limits.max_bytes) });
    }
    let json = |e: serde_json::Error| LoadError::Json(e.to_string());
    let version: Version = serde_json::from_slice(bytes).map_err(json)?;
    match version.format {
        Some(f) if f == u64::from(FORMAT) || f == u64::from(TEXT_FORMAT) => {}
        Some(found) => return Err(LoadError::UnsupportedFormat { found }),
        None => return Err(LoadError::Json("missing field `format`".to_owned())),
    }
    let file: File = serde_json::from_slice(bytes).map_err(json)?;
    check(&file, limits)?;
    Ok(file)
}

fn as_u64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

fn invalid(at: impl Into<String>, reason: impl Into<String>) -> LoadError {
    LoadError::Invalid { at: at.into(), reason: reason.into() }
}

fn finite(at: impl FnOnce() -> String, v: f64) -> Result<(), LoadError> {
    if v.is_finite() { Ok(()) } else { Err(invalid(at(), "must be a finite number")) }
}

fn check(file: &File, limits: &Limits) -> Result<(), LoadError> {
    if file.features == 0 {
        return Err(invalid("features", "must be at least 1"));
    }
    if file.features > limits.max_features {
        return Err(LoadError::TooLarge { what: "feature count", limit: u64::from(limits.max_features) });
    }
    finite(|| "margin_threshold".to_owned(), file.margin_threshold)?;
    if let Some(names) = &file.feature_names {
        check_names(names, file.features, limits)?;
    }
    check_meta(&file.meta, limits)?;
    check_text(file, limits)?;
    match &file.model {
        Body::Linear(linear) => check_linear(linear, file.features),
        Body::Trees(trees) => check_trees(trees, file.features, file.input_precision, limits),
    }
}

fn check_string(at: impl FnOnce() -> String, s: &str, limits: &Limits) -> Result<(), LoadError> {
    if s.is_empty() {
        return Err(invalid(at(), "must not be empty"));
    }
    if s.len() > limits.max_string_bytes {
        return Err(LoadError::TooLarge { what: "string", limit: as_u64(limits.max_string_bytes) });
    }
    Ok(())
}

fn check_names(names: &[String], features: u32, limits: &Limits) -> Result<(), LoadError> {
    if u32::try_from(names.len()).ok() != Some(features) {
        return Err(invalid("feature_names", format!("has {} names for {features} features", names.len())));
    }
    let mut seen = HashSet::with_capacity(names.len());
    for (i, name) in names.iter().enumerate() {
        check_string(|| format!("feature_names[{i}]"), name, limits)?;
        if !seen.insert(name.as_str()) {
            return Err(invalid(format!("feature_names[{i}]"), format!("{name:?} appears twice")));
        }
    }
    Ok(())
}

fn check_meta(meta: &BTreeMap<String, String>, limits: &Limits) -> Result<(), LoadError> {
    if meta.len() > limits.max_meta {
        return Err(LoadError::TooLarge { what: "meta entry count", limit: as_u64(limits.max_meta) });
    }
    for (key, value) in meta {
        check_string(|| "meta".to_owned(), key, limits)?;
        if value.len() > limits.max_string_bytes {
            return Err(LoadError::TooLarge { what: "string", limit: as_u64(limits.max_string_bytes) });
        }
    }
    Ok(())
}

/// A `text` block exactly when `format` is 2, with a named vocabulary of at most
/// `max_vocabulary` terms and one IDF in `[MIN_IDF, MAX_IDF]` per term.
fn check_text(file: &File, limits: &Limits) -> Result<(), LoadError> {
    let Some(text) = &file.text else {
        if file.format == TEXT_FORMAT {
            return Err(invalid("text", "is required in format 2; a model without one is format 1"));
        }
        return Ok(());
    };
    if file.format != TEXT_FORMAT {
        return Err(invalid("text", "needs format 2"));
    }
    if file.features > limits.max_vocabulary {
        return Err(LoadError::TooLarge { what: "vocabulary", limit: u64::from(limits.max_vocabulary) });
    }
    if file.feature_names.is_none() {
        return Err(invalid("feature_names", "are required with a text block: they are its vocabulary"));
    }
    if u32::try_from(text.idf.len()).ok() != Some(file.features) {
        return Err(invalid("text.idf", format!("has {} values for {} features", text.idf.len(), file.features)));
    }
    for (i, idf) in text.idf.iter().enumerate() {
        if !(MIN_IDF..=MAX_IDF).contains(idf) {
            return Err(invalid(format!("text.idf[{i}]"), format!("must be from {MIN_IDF:e} to {MAX_IDF:e}")));
        }
    }
    Ok(())
}

fn check_linear(linear: &Linear, features: u32) -> Result<(), LoadError> {
    finite(|| "model.linear.bias".to_owned(), linear.bias)?;
    if u32::try_from(linear.weights.len()).ok() != Some(features) {
        return Err(invalid("model.linear.weights", format!("has {} weights for {features} features", linear.weights.len())));
    }
    for (i, w) in linear.weights.iter().enumerate() {
        finite(|| format!("model.linear.weights[{i}]"), *w)?;
    }
    Ok(())
}

fn check_trees(trees: &Trees, features: u32, precision: Precision, limits: &Limits) -> Result<(), LoadError> {
    finite(|| "model.trees.base_score".to_owned(), trees.base_score)?;
    if trees.trees.is_empty() {
        return Err(invalid("model.trees.trees", "must hold at least one tree"));
    }
    if trees.trees.len() > limits.max_trees {
        return Err(LoadError::TooLarge { what: "tree count", limit: as_u64(limits.max_trees) });
    }
    let mut nodes = 0usize;
    for (t, tree) in trees.trees.iter().enumerate() {
        nodes = nodes.saturating_add(tree.nodes.len());
        if nodes > limits.max_nodes {
            return Err(LoadError::TooLarge { what: "node count", limit: as_u64(limits.max_nodes) });
        }
        check_tree(t, &tree.nodes, features, precision, limits)?;
    }
    Ok(())
}

/// A tree is node 0 and the nodes it reaches. Every child comes after its parent and has exactly
/// one parent, so there is no cycle, no shared subtree and no unreachable node, and a walk from
/// the root ends at a leaf in at most `max_depth` steps. Under `f32` input precision every
/// threshold must be an `f32` value, so an exporter that widened them wrongly fails here.
fn check_tree(t: usize, nodes: &[Node], features: u32, precision: Precision, limits: &Limits) -> Result<(), LoadError> {
    let at = |i: usize| format!("model.trees.trees[{t}].nodes[{i}]");
    if nodes.is_empty() {
        return Err(invalid(format!("model.trees.trees[{t}].nodes"), "must hold at least one node"));
    }
    let mut has_parent = vec![false; nodes.len()];
    let mut depth = vec![0u32; nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        let split = match node {
            Node::Leaf(v) => {
                finite(|| at(i), *v)?;
                continue;
            }
            Node::Split(split) => split,
        };
        if split.feature >= features {
            return Err(invalid(at(i), format!("feature {} is out of range: the model has {features}", split.feature)));
        }
        finite(|| format!("{}.threshold", at(i)), split.threshold)?;
        if precision == Precision::F32 && Precision::F32.read(split.threshold).to_bits() != split.threshold.to_bits() {
            return Err(invalid(format!("{}.threshold", at(i)), "is not an f32 value, and input_precision is f32"));
        }
        let here = depth.get(i).copied().unwrap_or(0);
        let below = here.checked_add(1).filter(|d| *d <= limits.max_depth);
        let Some(below) = below else {
            return Err(LoadError::TooLarge { what: "tree depth", limit: u64::from(limits.max_depth) });
        };
        for child in [split.left, split.right] {
            let c = usize::try_from(child).unwrap_or(usize::MAX);
            if c <= i {
                return Err(invalid(at(i), format!("child {child} does not come after its parent: a cycle or a back edge")));
            }
            let Some(seen) = has_parent.get_mut(c) else {
                return Err(invalid(at(i), format!("child {child} is out of range: the tree has {} nodes", nodes.len())));
            };
            if *seen {
                return Err(invalid(at(c), "has two parents"));
            }
            *seen = true;
            if let Some(d) = depth.get_mut(c) {
                *d = below;
            }
        }
    }
    if let Some(orphan) = has_parent.iter().skip(1).position(|p| !p) {
        return Err(invalid(at(orphan.saturating_add(1)), "is not reachable from the root"));
    }
    Ok(())
}

/// A string map that refuses a key given twice, where serde's map would keep the last one: the
/// canonical form would then hide what the file said.
fn unique_keys<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<String, String>, D::Error> {
    struct Unique;
    impl<'de> Visitor<'de> for Unique {
        type Value = BTreeMap<String, String>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an object of strings")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut out = BTreeMap::new();
            while let Some((k, v)) = map.next_entry::<String, String>()? {
                if out.contains_key(&k) {
                    return Err(serde::de::Error::custom(format_args!("duplicate key {k:?}")));
                }
                out.insert(k, v);
            }
            Ok(out)
        }
    }
    d.deserialize_map(Unique)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINEAR: &str =
        r#"{"format":1,"features":2,"input_precision":"f64","margin_threshold":0.0,"model":{"linear":{"bias":0.5,"weights":[1.0,-2.0]}}}"#;

    fn trees(nodes: &str) -> String {
        format!(
            r#"{{"format":1,"features":2,"input_precision":"f64","margin_threshold":0.0,"model":{{"trees":{{"base_score":0.0,"trees":[{{"nodes":{nodes}}}]}}}}}}"#
        )
    }

    fn split(feature: u32, left: u32, right: u32) -> String {
        format!(r#"{{"split":{{"feature":{feature},"threshold":0.5,"left":{left},"right":{right},"missing":"left"}}}}"#)
    }

    fn err(text: &str) -> LoadError {
        parse(text.as_bytes(), &Limits::default()).expect_err(text)
    }

    fn invalid_reason(text: &str) -> String {
        match err(text) {
            LoadError::Invalid { at, reason } => format!("{at}: {reason}"),
            other => panic!("{text}: {other}"),
        }
    }

    #[test]
    fn a_small_linear_model_and_tree_parse() {
        parse(LINEAR.as_bytes(), &Limits::default()).expect("linear");
        let t = trees(&format!(r#"[{},{{"leaf":1.0}},{{"leaf":-1.0}}]"#, split(1, 1, 2)));
        parse(t.as_bytes(), &Limits::default()).expect("trees");
    }

    #[test]
    fn unknown_versions_are_refused_before_the_shape_is_read() {
        let v3 = r#"{"format":3,"something_new":true}"#;
        assert_eq!(err(v3), LoadError::UnsupportedFormat { found: 3 });
        // Format 2 is read: it is refused for its shape, not its version.
        assert!(matches!(err(r#"{"format":2,"something_new":true}"#), LoadError::Json(_)));
        assert_eq!(err(&LINEAR.replace("\"format\":1", "\"format\":0")), LoadError::UnsupportedFormat { found: 0 });
        assert!(matches!(err(r#"{"features":2}"#), LoadError::Json(_)));
        assert!(matches!(err(r#"{"format":-1}"#), LoadError::Json(_)));
    }

    #[test]
    fn unknown_and_duplicate_fields_are_refused() {
        assert!(matches!(err(&LINEAR.replace("\"bias\"", "\"extra\":1,\"bias\"")), LoadError::Json(_)));
        assert!(matches!(err(&LINEAR.replace("\"features\"", "\"extra\":1,\"features\"")), LoadError::Json(_)));
        assert!(matches!(err(&LINEAR.replace("\"bias\":0.5", "\"bias\":0.5,\"bias\":0.5")), LoadError::Json(_)));
        let dup = LINEAR.replace("\"model\"", r#""meta":{"a":"1","a":"2"},"model""#);
        assert!(err(&dup).to_string().contains("duplicate key"), "{}", err(&dup));
        assert!(matches!(err(&LINEAR.replace("\"linear\"", "\"logistic\"")), LoadError::Json(_)));
        assert!(matches!(err(&trees(r#"[{"leaf":1.0,"split":{}}]"#)), LoadError::Json(_)));
        let routed = trees(&format!(r#"[{},{{"leaf":1.0}},{{"leaf":-1.0}}]"#, split(1, 1, 2)));
        assert!(matches!(err(&routed.replace(r#""missing":"left""#, r#""missing":"up""#)), LoadError::Json(_)));
        assert!(matches!(err(&format!("{LINEAR} {{}}")), LoadError::Json(_)));
    }

    #[test]
    fn input_precision_is_required_and_spelled_f32_or_f64() {
        assert!(matches!(err(&LINEAR.replace(r#""input_precision":"f64","#, "")), LoadError::Json(_)));
        for bad in [r#""F32""#, r#""f16""#, "32", "null"] {
            assert!(matches!(err(&LINEAR.replace(r#""f64""#, bad)), LoadError::Json(_)), "{bad}");
        }
        let f32 = LINEAR.replace(r#""f64""#, r#""f32""#);
        assert_eq!(parse(f32.as_bytes(), &Limits::default()).map(|f| f.input_precision), Ok(Precision::F32));
    }

    /// Under `f32` input precision a threshold must be an `f32` value: 0.5 and 2^-149 are, 0.1 and
    /// 1e39 (past the `f32` range) are not. Under `f64` any finite threshold is accepted.
    #[test]
    fn f32_models_take_only_f32_thresholds() {
        let with = |precision: &str, threshold: &str| {
            trees(&format!(r#"[{},{{"leaf":1.0}},{{"leaf":-1.0}}]"#, split(1, 1, 2)))
                .replace(r#""f64""#, precision)
                .replace(r#""threshold":0.5"#, &format!(r#""threshold":{threshold}"#))
        };
        for ok in ["0.5", "-0.0", "1.401298464324817e-45", "3.4028234663852886e38"] {
            parse(with(r#""f32""#, ok).as_bytes(), &Limits::default()).expect(ok);
        }
        for bad in ["0.1", "1e39", "0.5000000000000001"] {
            let got = invalid_reason(&with(r#""f32""#, bad));
            assert!(got.starts_with("model.trees.trees[0].nodes[0].threshold: is not an f32 value"), "{bad}: {got}");
            parse(with(r#""f64""#, bad).as_bytes(), &Limits::default()).expect(bad);
        }
    }

    #[test]
    fn counts_must_agree() {
        assert!(invalid_reason(&LINEAR.replace("[1.0,-2.0]", "[1.0]")).contains("1 weights for 2 features"));
        assert!(invalid_reason(&LINEAR.replace("\"features\":2", "\"features\":0")).starts_with("features"));
        let names = LINEAR.replace("\"model\"", r#""feature_names":["a"],"model""#);
        assert!(invalid_reason(&names).contains("1 names for 2 features"));
        let twice = LINEAR.replace("\"model\"", r#""feature_names":["a","a"],"model""#);
        assert!(invalid_reason(&twice).contains("appears twice"));
        let empty = LINEAR.replace("\"model\"", r#""feature_names":["a",""],"model""#);
        assert!(invalid_reason(&empty).contains("must not be empty"));
    }

    #[test]
    fn non_finite_numbers_are_refused() {
        // JSON has no NaN or infinity; a number too large for f64 is refused by the parser.
        assert!(matches!(err(&LINEAR.replace("0.5", "NaN")), LoadError::Json(_)));
        assert!(matches!(err(&LINEAR.replace("0.5", "1e400")), LoadError::Json(_)));
        assert!(matches!(err(&LINEAR.replace("0.5", "Infinity")), LoadError::Json(_)));
    }

    #[test]
    fn feature_indexes_must_be_in_range() {
        let t = trees(&format!(r#"[{},{{"leaf":1.0}},{{"leaf":-1.0}}]"#, split(2, 1, 2)));
        assert!(invalid_reason(&t).contains("feature 2 is out of range"));
    }

    #[test]
    fn trees_must_be_trees() {
        let leaf = r#"{"leaf":0.0}"#;
        let cases = [
            (format!("[{},{leaf},{leaf}]", split(0, 0, 1)), "does not come after its parent"),
            (format!("[{},{},{leaf},{leaf}]", split(0, 1, 2), split(0, 3, 1)), "does not come after its parent"),
            (format!("[{},{leaf},{leaf}]", split(0, 1, 3)), "out of range"),
            (format!("[{},{leaf},{leaf}]", split(0, 1, 1)), "two parents"),
            (format!("[{},{},{leaf},{leaf}]", split(0, 1, 2), split(0, 2, 3)), "two parents"),
            (format!("[{},{leaf},{leaf},{leaf}]", split(0, 1, 2)), "not reachable"),
            (format!("[{leaf},{leaf}]"), "not reachable"),
            ("[]".to_owned(), "at least one node"),
        ];
        for (nodes, want) in cases {
            let got = invalid_reason(&trees(&nodes));
            assert!(got.contains(want), "{nodes}: {got}");
        }
        let none = trees("[]").replace(r#"[{"nodes":[]}]"#, "[]");
        assert!(invalid_reason(&none).contains("at least one tree"));
    }

    /// A chain of `depth` splits, each with a leaf on its right.
    fn chain(depth: u32) -> String {
        let mut nodes = Vec::new();
        for d in 0..depth {
            let i = d.saturating_mul(2);
            nodes.push(split(0, i.saturating_add(2), i.saturating_add(1)));
            nodes.push(r#"{"leaf":1.0}"#.to_owned());
        }
        nodes.push(r#"{"leaf":0.0}"#.to_owned());
        trees(&format!("[{}]", nodes.join(",")))
    }

    #[test]
    fn limits_hold() {
        let limits = Limits { max_depth: 3, ..Limits::default() };
        parse(chain(3).as_bytes(), &limits).expect("depth 3");
        assert_eq!(parse(chain(4).as_bytes(), &limits), Err(LoadError::TooLarge { what: "tree depth", limit: 3 }));

        let small = |l: Limits| parse(chain(3).as_bytes(), &l).expect_err("over a limit");
        assert!(matches!(small(Limits { max_nodes: 6, ..Limits::default() }), LoadError::TooLarge { what: "node count", .. }));
        assert!(matches!(small(Limits { max_features: 1, ..Limits::default() }), LoadError::TooLarge { what: "feature count", .. }));
        assert!(matches!(small(Limits { max_bytes: 10, ..Limits::default() }), LoadError::TooLarge { what: "file", .. }));
        let two = chain(1).replace(r#"[{"nodes""#, r#"[{"nodes":[{"leaf":1.0}]},{"nodes""#);
        assert!(matches!(
            parse(two.as_bytes(), &Limits { max_trees: 1, ..Limits::default() }),
            Err(LoadError::TooLarge { what: "tree count", .. })
        ));
        let meta = LINEAR.replace("\"model\"", r#""meta":{"a":"1","b":"2"},"model""#);
        parse(meta.as_bytes(), &Limits::default()).expect("meta");
        let limits = Limits { max_meta: 1, ..Limits::default() };
        assert!(matches!(parse(meta.as_bytes(), &limits), Err(LoadError::TooLarge { what: "meta entry count", .. })));
        let limits = Limits { max_string_bytes: 1, ..Limits::default() };
        let long = meta.replace("\"2\"", "\"22\"");
        assert!(matches!(parse(long.as_bytes(), &limits), Err(LoadError::TooLarge { what: "string", .. })));
    }

    /// The deepest tree the default limits allow: evaluation walks it in a loop, so the stack
    /// never grows with depth.
    #[test]
    fn the_deepest_default_tree_loads() {
        parse(chain(64).as_bytes(), &Limits::default()).expect("depth 64");
        assert!(parse(chain(65).as_bytes(), &Limits::default()).is_err());
    }
}
