//! Why a model file was refused, and why an input could not be evaluated.

use crate::file::{FORMAT, TEXT_FORMAT};
use crate::model::Kind;

/// Why a model file was refused. Loading returns one of these for any input; it never panics.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LoadError {
    /// The file, or a count in it, is over its [`Limits`](crate::Limits) bound.
    #[error("model {what} is over the limit of {limit}")]
    TooLarge { what: &'static str, limit: u64 },
    /// The file could not be read.
    #[error("model file: {0}")]
    Io(String),
    /// Not JSON, or not JSON of the model's shape: a missing, unknown or duplicate field, a wrong
    /// type, a number out of range, trailing data.
    #[error("model JSON: {0}")]
    Json(String),
    /// The `format` field names a version this code does not read.
    #[error("model format {found} is not supported (this reads {FORMAT} and {TEXT_FORMAT})")]
    UnsupportedFormat { found: u64 },
    /// Valid JSON of the right shape that breaks a rule of the format. `at` says where, as a path
    /// (`model.trees.trees[3].nodes[5]`).
    #[error("model {at}: {reason}")]
    Invalid { at: String, reason: String },
    /// The file's id is `actual`, not the pinned `expected`.
    #[error("model id is {actual}, but {expected} is pinned")]
    HashMismatch { expected: String, actual: String },
    /// A pin that is not `sha256:` and 64 lowercase hex digits.
    #[error("model id {0:?} is not `sha256:` and 64 lowercase hex digits")]
    BadId(String),
}

/// A model is of another kind than the caller allows
/// ([`LoadedModel::require_kind`](crate::LoadedModel::require_kind)).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("the model is of kind {found}, and {}", only(allowed))]
pub struct OtherKind {
    pub found: Kind,
    pub allowed: Vec<Kind>,
}

fn only(allowed: &[Kind]) -> String {
    if allowed.is_empty() {
        return "no kind is allowed".to_owned();
    }
    let names: Vec<String> = allowed.iter().map(Kind::to_string).collect();
    format!("only {} is allowed", names.join(" or "))
}

/// Why an input could not be decided: the error type of [`Model`](crate::Model). Evaluation
/// returns one of these for any input; it never panics.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum EvalError {
    /// The input does not have one value per feature.
    #[error("input has {got} features, the model takes {expected}")]
    WrongLength { expected: usize, got: usize },
    /// A feature is `+inf` or `-inf`, or, under `input_precision` `"f32"`, finite but too large
    /// to be an `f32` (it rounds to an infinity). Features are finite, or NaN for a missing value.
    #[error("feature {feature} is infinite")]
    Infinite { feature: usize },
    /// A feature is NaN (missing), and the model is linear: only trees route missing values.
    #[error("feature {feature} is missing (NaN), and a linear model has no rule for a missing value")]
    Missing { feature: usize },
    /// The sum overflowed to an infinity (or a term given to [`Decision::new`] was not finite).
    ///
    /// [`Decision::new`]: crate::Decision::new
    #[error("the margin is not finite")]
    MarginNotFinite,
    /// [`Decision::new`] was given an explanation with no terms: no contributions, or no paths.
    /// Never returned for a loaded model, which has at least one feature and one tree.
    ///
    /// [`Decision::new`]: crate::Decision::new
    #[error("the explanation has no terms")]
    EmptyExplanation,
    /// [`Decision::new`] was given a threshold that is not finite. Never returned for a loaded
    /// model, whose loader refuses one.
    ///
    /// [`Decision::new`]: crate::Decision::new
    #[error("the margin threshold is not finite")]
    ThresholdNotFinite,
    /// A record does not fit the schema of the [`RecordModel`](crate::record::RecordModel) that was
    /// asked to decide it.
    #[error("the record's field `{field}` {reason}")]
    InvalidRecord { field: String, reason: String },
    /// Record features extracted under one schema, given to a model of another.
    #[error("the features were extracted under the record schema {got}, the model reads {expected}")]
    OtherSchema { expected: String, got: String },
    /// A node index the loader should have refused. Never returned for a loaded model; it stands
    /// where an index would otherwise panic.
    #[error("tree {tree} reaches node {node}, which does not exist")]
    Corrupt { tree: usize, node: usize },
    /// A text given to a [`TextModel`](crate::text::TextModel) is not UTF-8 in the part that is
    /// read: it cannot be normalized, so it is not scored.
    #[error("the text is not UTF-8 (the first bad byte is at {valid_up_to})")]
    NotUtf8 { valid_up_to: usize },
    /// A text has no term of the model's vocabulary: its vector would be all zeros and the score
    /// the bias alone, which says nothing about the text.
    #[error("the text has no term of the model's vocabulary")]
    NoKnownTerms,
}
