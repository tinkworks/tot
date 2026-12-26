//! tot's model format and its evaluator (docs/model-format.md, decision 0001).
//!
//! A model file is canonical JSON holding a linear model (weights and a bias) or a tree ensemble
//! (splits, leaves and a base score), the precision its inputs are read at (`f32` or `f64`), and a
//! decision threshold on the raw margin. Its id is the
//! SHA-256 of its canonical form ([`id_of`]), and the only way to get a [`LoadedModel`] is to [`load`]
//! a file against a recorded id, so holding one proves the file was checked and pinned.
//!
//! The loader never panics, bounds everything it reads ([`Limits`]), and refuses an unknown
//! version, an unknown field, an out-of-range feature, a tree that is not a tree, and any number
//! that is not finite. The evaluator returns the raw margin and its explanation, adding in one
//! fixed order with no fused multiply-add, so the same input gives the same bits everywhere.
//!
//! Every model, a loaded file or a typed wrapper around one, implements [`Model`]: features in, a
//! [`Decision`] out. A decision is made only from its [`Explanation`], whose sum is its margin
//! (docs/explanations.md).
//!
//! [`classify`] is the library seam host scanners call: a loaded [`classify::Classifier`] scores
//! one candidate with bounded [`classify::Context`] and returns a [`classify::Decision`] with
//! its explanation (docs/classifier-api.md).
//!
//! [`metrics`] scores a model on labeled rows: precision, recall, F1, ROC and PR curves, calibration
//! and cost, per slice (docs/evals.md), with probabilities from [`math`]'s own `exp`.
//!
//! [`features`] turns a candidate string and its context into a fixed, named, versioned feature
//! vector for the secret classifier (docs/features.md), with entropies from [`math`]'s own `ln`.
//!
//! [`record`] turns a record (named, typed fields under a versioned schema: numbers, booleans,
//! categories, path sets) into a model's numbers, and refuses a model trained on another schema or
//! version, naming the field that changed (docs/features.md#records).
//!
//! [`text`] turns free text into a TF-IDF vector over words and character n-grams, with the
//! vocabulary and IDF weights read from the model file (docs/features.md#text).
//!
//! [`policy`] says how closely to check an input: from the sender's trust level and a cost budget, which
//! checks run and why, never fewer for less trust and never skipping a required one (docs/policy.md).
//!
//! [`DecisionRecord`] keeps one decision for a person to read and appeal (docs/decision-log.md):
//! the input's id, the model and its version, the features, the score, the threshold and the
//! drivers — never the input's content.

pub mod classify;
mod decision;
mod decision_log;
mod error;
pub mod features;
mod file;
mod id;
pub mod math;
pub mod metrics;
mod model;
pub mod policy;
pub mod record;
pub mod text;

pub use decision::{DEFAULT_DRIVERS, Decision, Driver, ExplainConfig, Explanation, Model, Step, TreePath};
pub use decision_log::{DecisionRecord, NamedValue, RECORD_VERSION, RecordDriver, RecordError};
pub use error::{EvalError, LoadError, OtherKind};
pub use file::{FORMAT, Limits, MAX_IDF, MIN_IDF, Precision, Side, TEXT_FORMAT};
pub use id::{DOMAIN, ID_PREFIX, ModelId};
pub use model::{Kind, LoadedModel, id_of, load, load_file};

#[cfg(test)]
mod bit_exact;
#[cfg(test)]
mod exported;
#[cfg(test)]
mod golden;
#[cfg(test)]
mod props;
#[cfg(test)]
mod toy;
