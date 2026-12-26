//! The library API for calling a loaded string model from a host scanner (docs/classifier-api.md).
//!
//! The shape is the one agreed with erk's classifier seam (#27): a pure, synchronous, local
//! `classify(candidate, context) -> Decision`, with no async, no I/O and no network access at
//! call time. [`Classifier`] wraps a model that [`features::fits`] already checked reads tot's
//! string features, and [`Context`] is the bounded text around a candidate at an entropy hit.
//!
//! [`Decision::score`] is the calibrated probability `logistic(margin)` in `0.0..=1.0`,
//! [`Decision::confidence`] is `|2*score - 1|` (distance from the 0.5 boundary scaled to
//! `0.0..=1.0`), and [`Decision::explanation`] lists the model's bias and each named feature's
//! contribution, which sum to the raw margin. For a tree ensemble a feature's contribution is how
//! far the splits on it moved the margin: a node stands for the mean of its two children, a split
//! adds the node it went to less the node it left, and the bias is the base score and every root.
//! The caller owns the keep/suppress policy; tot never
//! makes that decision for it.

use std::path::Path;

use crate::features::{self, Context as FeatureContext, NAMES, StringModel, Unfit};
use crate::file::{Body, Node, Tree};
use crate::math::logistic;
use crate::{Explanation, Limits, LoadedModel, ModelId, load, load_file};

/// The default bound on context bytes kept on each side of a candidate: 256 bytes per side,
/// matching erk's `CONTEXT_BYTES` (the agreed 256 to 512 byte recommendation).
pub const CONTEXT_BYTES: usize = 256;

/// The text around a candidate a classifier may read: at most the caller's bound on each side,
/// plus whether anything on that side was left out. `kind` is the detector's static kind name
/// (for example `"high-entropy"`), never input bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context<'a> {
    /// Up to the context bound of bytes before the candidate, ending at its start.
    pub before: &'a [u8],
    /// Up to the context bound of bytes after the candidate, starting at its end.
    pub after: &'a [u8],
    /// The detector's static kind name, for example `"high-entropy"`.
    pub kind: &'static str,
    /// True when more bytes existed before the kept `before` slice.
    pub truncated_before: bool,
    /// True when more bytes existed after the kept `after` slice.
    pub truncated_after: bool,
}

impl<'a> Context<'a> {
    /// Builds the context around `range` in `input`, keeping at most `max_each` bytes on each
    /// side and setting the truncation flags when bytes were omitted. `range` is clamped to
    /// `input`; a reversed or out-of-range range never panics. The slices borrow `input`.
    #[must_use]
    pub fn around(input: &'a [u8], range: std::ops::Range<usize>, kind: &'static str, max_each: usize) -> Self {
        let start = range.start.min(input.len());
        let end = range.end.min(input.len()).max(start);
        let before_start = start.saturating_sub(max_each);
        let before = input.get(before_start..start).unwrap_or_default();
        let after_end = end.saturating_add(max_each).min(input.len());
        let after = input.get(end..after_end).unwrap_or_default();
        Self { before, after, kind, truncated_before: before_start > 0, truncated_after: after_end < input.len() }
    }

    /// The feature context this detector context implies: the last line of `before` is the
    /// value's line prefix, `before` and `after` joined are the surrounding text, and the name
    /// and path are empty. `kind` and the truncation flags describe the detector's slice; they
    /// are not features themselves.
    fn feature_context<'b>(&'b self, joined: &'b [u8]) -> FeatureContext<'b> {
        let line_start = self.before.iter().rposition(|b| matches!(b, b'\n' | b'\r')).map_or(0, |at| at.saturating_add(1));
        let prefix = self.before.get(line_start..).unwrap_or_default();
        FeatureContext::new().prefix(prefix).surrounding(joined)
    }
}

/// One static feature name and its finite contribution to the raw margin. The names are
/// compile-time strings (`features::NAMES`, plus `"bias"`), never candidate or context bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeatureContribution {
    /// A static feature name; never input bytes.
    pub feature: &'static str,
    /// The feature's contribution to the raw margin: weight times value in a linear model, and in
    /// a tree ensemble the sum of the steps its splits took ([the module](self)).
    pub contribution: f64,
}

/// What the classifier thinks of one candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    /// Calibrated probability that the candidate is a positive (a secret), `0.0..=1.0`.
    pub score: f64,
    /// Confidence in `score`, `0.0..=1.0`: `|2 * score - 1|`, 0 at the 0.5 boundary and 1 at
    /// either extreme. It is a distance, not a separately calibrated probability.
    pub confidence: f64,
    /// The bias and each named feature's contribution to the raw margin, in feature order.
    /// They sum to the model's raw margin, to rounding; they never contain candidate or context bytes.
    pub explanation: Vec<FeatureContribution>,
}

/// A classifier failure. Every variant is static or holds only a static reason tag, so an error
/// can never contain candidate or context bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ClassifyError {
    /// The model file was refused, or does not read tot's string features (`fits` failed).
    #[error("classifier model is not available or does not read tot's string features")]
    ModelUnavailable,
    /// The model failed to score. `reason` is a static tag, never input bytes.
    #[error("classifier failed: {reason}")]
    Failed {
        /// A static, non-secret reason tag.
        reason: &'static str,
    },
}

/// A loaded, pinned string model that a host scanner can call with one candidate at a time.
///
/// Construction loads and checks the model once; [`Classifier::classify`] is pure, synchronous,
/// deterministic for the same candidate and context, and does no I/O. It is safe to share
/// behind `&` (and is `Send + Sync` because its model is).
#[derive(Clone, Debug, PartialEq)]
pub struct Classifier {
    model: StringModel,
    /// What each node of each tree stands for ([`means`]); empty for a linear model.
    means: Vec<Vec<f64>>,
    id: String,
    version: String,
}

/// What each node of a tree stands for in an explanation: a leaf its value, a split the mean of its
/// two children. The loader made every child come after its parent, so one pass from the end does it.
fn means(tree: &Tree) -> Vec<f64> {
    let mut means = vec![0.0; tree.nodes.len()];
    for (i, node) in tree.nodes.iter().enumerate().rev() {
        let of = |child: u32| at(&means, child);
        let mean = match node {
            Node::Leaf(value) => *value,
            // Halved first: the sum of two large leaves could overflow.
            Node::Split(s) => of(s.left) / 2.0 + of(s.right) / 2.0,
        };
        if let Some(m) = means.get_mut(i) {
            *m = mean;
        }
    }
    means
}

/// The value at `i`, or 0 if there is none, which the loader rules out.
fn at(values: &[f64], i: u32) -> f64 {
    usize::try_from(i).ok().and_then(|i| values.get(i)).copied().unwrap_or_default()
}

impl Classifier {
    /// Loads `bytes` against `pin` and checks it reads tot's string features.
    pub fn load(bytes: &[u8], pin: &ModelId, limits: &Limits) -> Result<Self, ClassifyError> {
        let loaded = load(bytes, pin, limits).map_err(|_| ClassifyError::ModelUnavailable)?;
        Self::from_model(loaded)
    }

    /// Reads `path` and loads it against `pin`, as [`Classifier::load`] does.
    pub fn load_file(path: &Path, pin: &ModelId, limits: &Limits) -> Result<Self, ClassifyError> {
        let loaded = load_file(path, pin, limits).map_err(|_| ClassifyError::ModelUnavailable)?;
        Self::from_model(loaded)
    }

    /// Wraps an already loaded model. Refuses a model that does not read tot's string features.
    pub fn from_model(model: LoadedModel) -> Result<Self, ClassifyError> {
        let means = match model.body() {
            Body::Linear(_) => Vec::new(),
            Body::Trees(trees) => trees.trees.iter().map(means).collect(),
        };
        let id = model.id().as_str().to_owned();
        let meta = model.meta();
        let version = meta.get("model_version").or_else(|| meta.get(features::META_KEY)).cloned().unwrap_or_default();
        let model = features::fits(model).map_err(|_: Unfit| ClassifyError::ModelUnavailable)?;
        Ok(Self { model, means, id, version })
    }

    /// The model's stable, non-secret identifier: its `sha256:...` id.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.id
    }

    /// The model's version string: `meta.model_version` when the file names one, otherwise the tag
    /// of the string features it reads (`tot-string-features-v4`). Stable and non-secret.
    #[must_use]
    pub fn model_version(&self) -> &str {
        &self.version
    }

    /// Classifies `candidate` with its bounded surrounding `context`.
    ///
    /// Pure, synchronous and deterministic for the same bytes: no async, no I/O, no network.
    /// Never panics on any candidate or context bytes (the model's extractor is total and caps
    /// every field). The `before`/`after` slices are mapped to tot's feature context (last line
    /// of `before` as the prefix, `before` and `after` joined as the surrounding text), so the
    /// features are exactly those `features::extract` computes.
    pub fn classify(&self, candidate: &[u8], context: &Context<'_>) -> Result<Decision, ClassifyError> {
        let mut joined = Vec::with_capacity(context.before.len().saturating_add(context.after.len()).saturating_add(1));
        joined.extend_from_slice(context.before);
        if !context.before.is_empty() && !context.after.is_empty() {
            joined.push(b'\n');
        }
        joined.extend_from_slice(context.after);
        let feature_context = context.feature_context(&joined);
        let features = features::extract(candidate, &feature_context);
        let decision = self.model.evaluate(&features).map_err(|_| ClassifyError::Failed { reason: "model evaluation failed" })?;
        let margin = decision.margin();
        let score = logistic(margin);
        let confidence = (2.0_f64.mul_add(score, -1.0)).abs().clamp(0.0, 1.0);
        let mut explanation = Vec::with_capacity(NAMES.len().saturating_add(1));
        match decision.explanation() {
            Explanation::Linear { bias, contributions } => {
                explanation.push(FeatureContribution { feature: "bias", contribution: *bias });
                for (i, contribution) in contributions.iter().enumerate() {
                    if let Some(name) = NAMES.get(i) {
                        explanation.push(FeatureContribution { feature: name, contribution: *contribution });
                    }
                }
            }
            Explanation::Trees { base_score, paths } => {
                let mut bias = *base_score;
                let mut terms = [0.0; NAMES.len()];
                for (path, means) in paths.iter().zip(&self.means) {
                    let mut here = at(means, 0);
                    bias += here;
                    let nodes = path.steps.iter().map(|s| s.node).skip(1).chain([path.leaf]);
                    for (step, node) in path.steps.iter().zip(nodes) {
                        let next = at(means, node);
                        if let Some(term) = usize::try_from(step.feature).ok().and_then(|f| terms.get_mut(f)) {
                            *term += next - here;
                        }
                        here = next;
                    }
                }
                explanation.push(FeatureContribution { feature: "bias", contribution: bias });
                let read = NAMES.iter().zip(terms).take(self.model.model().features());
                explanation.extend(read.map(|(feature, contribution)| FeatureContribution { feature, contribution }));
            }
        }
        if !explanation.iter().all(|term| term.contribution.is_finite()) {
            return Err(ClassifyError::Failed { reason: "a contribution is not finite" });
        }
        Ok(Decision { score, confidence, explanation })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id_of;

    fn model_json(weapon_feature: &str, extra_weights: &[(&str, f64)]) -> String {
        let mut weights = vec![0.0; NAMES.len()];
        weights[features::index(weapon_feature).expect("feature name")] = 2.0;
        for (name, value) in extra_weights {
            weights[features::index(name).expect("feature name")] = *value;
        }
        let names: Vec<&str> = NAMES.to_vec();
        serde_json::json!({
            "format": 1,
            "features": NAMES.len(),
            "input_precision": "f64",
            "feature_names": names,
            "margin_threshold": 0.0,
            "meta": {"features": features::TAG},
            "model": {"linear": {"bias": -1.0, "weights": weights}}
        })
        .to_string()
    }

    fn classifier(json: &str) -> Classifier {
        let id = id_of(json.as_bytes(), &Limits::default()).expect("id");
        Classifier::load(json.as_bytes(), &id, &Limits::default()).expect("classifier")
    }

    #[test]
    fn context_around_keeps_bounded_sides_and_reports_truncation() {
        let input: Vec<u8> = (0..=255u8).collect();
        let context = Context::around(&input, 100..110, "high-entropy", 8);
        assert_eq!(context.before, &input[92..100]);
        assert_eq!(context.after, &input[110..118]);
        assert!(context.truncated_before && context.truncated_after);
        assert_eq!(context.kind, "high-entropy");
        let context = Context::around(&input, 10..20, "high-entropy", 0);
        assert!(context.before.is_empty() && context.after.is_empty());
        for (start, end) in [(200usize, 100usize), (300, 400), (10, 300)] {
            let context = Context::around(&input, start..end, "high-entropy", 4);
            assert!(context.before.len() <= 4 && context.after.len() <= 4);
        }
    }

    #[test]
    fn a_secret_gets_an_explained_decision_whose_terms_sum_to_the_margin() {
        let c = classifier(&model_json("provider_prefix", &[("prefix_secret_word", 1.0)]));
        let candidate = b"AKIAexample00";
        let input = b"api_key = \"AKIAexample00\"";
        let range = 11..11 + candidate.len();
        let context = Context::around(input, range, "high-entropy", CONTEXT_BYTES);
        let decision = c.classify(candidate, &context).expect("decision");
        assert!(decision.score > 0.5 && decision.score < 1.0, "{}", decision.score);
        assert!((0.0..=1.0).contains(&decision.confidence));
        assert!(decision.explanation.iter().all(|c| c.contribution.is_finite()));
        let sum: f64 = decision.explanation.iter().map(|c| c.contribution).sum();
        let margin = crate::math::ln(decision.score / (1.0 - decision.score));
        assert!((sum - margin).abs() < 1e-9, "explanation sums to the raw margin: {sum} vs {margin}");
        let prefix = decision.explanation.iter().find(|c| c.feature == "provider_prefix").expect("provider contribution");
        assert!(prefix.contribution > 0.0);
        let again = c.classify(candidate, &context).expect("decision");
        assert_eq!(decision, again);
        assert_eq!(c.model_version(), features::TAG);
    }

    #[test]
    fn a_context_prefix_feeds_the_prefix_features() {
        let c = classifier(&model_json("prefix_secret_word", &[]));
        let input = b"password = \"hunter2\"";
        let candidate = b"hunter2";
        let start = 12;
        let context = Context::around(input, start..start + candidate.len(), "high-entropy", CONTEXT_BYTES);
        let decision = c.classify(candidate, &context).expect("decision");
        let contribution = decision.explanation.iter().find(|c| c.feature == "prefix_secret_word").expect("prefix feature");
        assert!(contribution.contribution > 0.0);
        assert!(decision.score > 0.5);
    }

    /// Trees that split on `provider_prefix`, then on `prefix_quote` where there is a prefix, with the
    /// leaves `[no prefix, no quote, quote]`.
    fn trees_json(trees: &[[f64; 3]]) -> String {
        let split = |name: &str, left: u32, right: u32| {
            let feature = features::index(name).expect("feature name");
            serde_json::json!({"split": {"feature": feature, "threshold": 0.5, "left": left, "right": right, "missing": "left"}})
        };
        let tree = |[a, b, c]: &[f64; 3]| serde_json::json!({"nodes": [split("provider_prefix", 1, 2), {"leaf": a}, split("prefix_quote", 3, 4), {"leaf": b}, {"leaf": c}]});
        let trees: Vec<_> = trees.iter().map(tree).collect();
        serde_json::json!({
            "format": 1, "features": NAMES.len(), "input_precision": "f64", "feature_names": NAMES.to_vec(), "margin_threshold": 0.0,
            "meta": {"features": features::TAG},
            "model": {"trees": {"base_score": 0.25, "trees": trees}}
        })
        .to_string()
    }

    const PREFIXED: &[u8] = b"AKIAexample00";

    fn prefixed_in_quotes() -> Context<'static> {
        Context::around(b"api_key = \"AKIAexample00\"", 11..24, "high-entropy", CONTEXT_BYTES)
    }

    #[test]
    fn a_tree_models_terms_are_the_steps_its_splits_took() {
        let model = classifier(&trees_json(&[[-2.0, 1.0, 3.0], [1.0, 0.0, 0.0]]));
        let decision = model.classify(PREFIXED, &prefixed_in_quotes()).expect("decision");
        let term = |name: &str| decision.explanation.iter().find(|c| c.feature == name).expect("term").contribution;
        // The first tree: 0 at the root (the mean of -2 and 2), 2 with a prefix, 3 at the leaf. The
        // second: 0.5 at the root, 0 with a prefix, 0 at the leaf.
        assert_eq!([term("bias"), term("provider_prefix"), term("prefix_quote")], [0.75, 1.5, 1.0]);
        assert_eq!(decision.explanation.len(), NAMES.len() + 1);
        assert_eq!(decision.explanation.iter().filter(|c| c.contribution != 0.0).count(), 3);
        assert_eq!(decision.score.to_bits(), logistic(3.25).to_bits());
    }

    /// Every leaf and the margin are finite, but not the sum of the steps on one feature.
    #[test]
    fn a_term_that_is_not_finite_is_an_error() {
        let max = f64::MAX;
        let model = classifier(&trees_json(&[[-max, max, max], [max, -max, -max], [-max, max, max], [max, -max, -max]]));
        assert!(model.classify(PREFIXED, &prefixed_in_quotes()).is_ok(), "the steps cancel");
        let model = classifier(&trees_json(&[[-max, max, max], [-max, 0.0, 0.0]]));
        let got = model.classify(PREFIXED, &prefixed_in_quotes());
        assert_eq!(got, Err(ClassifyError::Failed { reason: "a contribution is not finite" }));
    }

    #[test]
    fn a_bad_model_is_refused_with_a_static_error() {
        let bad = r#"{"format":1,"features":1,"input_precision":"f64","margin_threshold":0,"model":{"linear":{"bias":0,"weights":[0]}}}"#;
        let id = id_of(bad.as_bytes(), &Limits::default()).expect("id");
        assert_eq!(Classifier::load(bad.as_bytes(), &id, &Limits::default()), Err(ClassifyError::ModelUnavailable));
    }
}
