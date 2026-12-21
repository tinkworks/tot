//! Record features: a [`Record`] under a [`Schema`] (`tot_core::record`) as a model's numbers,
//! named and versioned, the same at training and at run time (docs/features.md#records).
//!
//! Each field gives one or more features, in schema order:
//!
//! - a number: its value, under the field's name;
//! - a boolean: 1 or 0;
//! - a category, ordinal: the value's position in the vocabulary, from 0;
//! - a category, one-hot: one feature per value, `<field>=<value>`, 1 for the record's value and 0
//!   for the others;
//! - a path set: one feature per prefix, `<field>:<prefix>`, 1 if a path of the set starts with
//!   the prefix and 0 if none does.
//!
//! A missing field reads as its schema default when it has one, and as NaN (every feature of it)
//! when not: a tree sends NaN down the split's `missing` side, and [`fits`] refuses a linear model
//! for a schema with a field that has no default.
//!
//! A model trained on a schema records [`Schema::tag`] under [`META_KEY`] and the field digests
//! ([`Schema::field_digests`], comma-separated) under [`FIELDS_META_KEY`] in its `meta`
//! ([`meta`]), and the [`feature_names`] in order. [`fits`] checks all three and names the first
//! field that was added, removed, changed or moved.

use std::collections::BTreeMap;

pub use tot_core::record::{Encoding, Field, Kind, Number, Record, RecordError, Schema, Type, Value};

use crate::decision::{Decision, Model};
use crate::error::EvalError;
use crate::model::{self, LoadedModel};

/// The `meta` key that names a model's feature set: the same key as the string features', so a
/// string model never fits a schema and a record model never fits the string features.
pub use crate::features::META_KEY;

/// The `meta` key under which a record model lists its schema's field digests, comma-separated.
pub const FIELDS_META_KEY: &str = "record_fields";

/// The feature names of `schema`, in order (module docs).
#[must_use]
pub fn feature_names(schema: &Schema) -> Vec<String> {
    let mut out = Vec::new();
    for f in schema.fields() {
        match f.kind() {
            Kind::Number | Kind::Bool | Kind::Category { encoding: Encoding::Ordinal, .. } => out.push(f.name().to_owned()),
            Kind::Category { values, encoding: Encoding::OneHot } => out.extend(values.iter().map(|v| format!("{}={v}", f.name()))),
            Kind::Paths { prefixes, .. } => out.extend(prefixes.iter().map(|p| format!("{}:{p}", f.name()))),
        }
    }
    out
}

/// The `meta` entries a model trained on `schema` carries: [`META_KEY`] and [`FIELDS_META_KEY`].
#[must_use]
pub fn meta(schema: &Schema) -> BTreeMap<String, String> {
    BTreeMap::from([(META_KEY.to_owned(), schema.tag()), (FIELDS_META_KEY.to_owned(), schema.field_digests().join(","))])
}

/// A record's features: one `f64` per [`feature_names`] entry, NaN for a missing value with no
/// default. Only [`extract`] makes one, and it remembers the schema it was made under.
#[derive(Clone, Debug, PartialEq)]
pub struct Features {
    schema: String,
    values: Vec<f64>,
}

impl Features {
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The id of the schema the features were extracted under ([`Schema::id`]).
    #[must_use]
    pub fn schema_id(&self) -> &str {
        &self.schema
    }
}

fn flag(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

/// The value of `field` as numbers, appended to `out`: `None` (missing, no default) is NaN for
/// each feature of the field.
fn encode(field: &Field, value: Option<&Value>, out: &mut Vec<f64>) {
    match (field.kind(), value) {
        (Kind::Number, Some(Value::Number(n))) => out.push(n.get()),
        (Kind::Bool, Some(Value::Bool(b))) => out.push(flag(*b)),
        (Kind::Category { values, encoding }, Some(Value::Category(c))) => {
            let at = values.iter().position(|v| v == c);
            match encoding {
                // At most `MAX_VOCABULARY` values: the position is exact as an f64.
                #[expect(clippy::cast_precision_loss, reason = "a position below 256")]
                Encoding::Ordinal => out.push(at.map_or(f64::NAN, |i| i as f64)),
                Encoding::OneHot => out.extend((0..values.len()).map(|i| flag(Some(i) == at))),
            }
        }
        (Kind::Paths { prefixes, .. }, Some(Value::Paths(paths))) => {
            out.extend(prefixes.iter().map(|p| flag(paths.iter().any(|x| x.starts_with(p.as_str())))));
        }
        // Missing, or (never, after `Schema::check`) a value of another type: NaN.
        (kind, _) => {
            let n = match kind {
                Kind::Number | Kind::Bool | Kind::Category { encoding: Encoding::Ordinal, .. } => 1,
                Kind::Category { values, encoding: Encoding::OneHot } => values.len(),
                Kind::Paths { prefixes, .. } => prefixes.len(),
            };
            out.extend(std::iter::repeat_n(f64::NAN, n));
        }
    }
}

/// The features of `record` under `schema`, after checking that the record fits it
/// ([`Schema::check`]).
pub fn extract(schema: &Schema, record: &Record) -> Result<Features, RecordError> {
    schema.check(record)?;
    let mut values = Vec::new();
    for f in schema.fields() {
        encode(f, record.get(f.name()).or(f.default()), &mut values);
    }
    Ok(Features { schema: schema.id().to_owned(), values })
}

/// How a field differs between the schema a model was trained on and the one it is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    /// The given schema has it, the model's doesn't.
    Added,
    /// The model's schema has it, the given one doesn't.
    Removed,
    /// Both have it, written differently: type, vocabulary or its order, prefixes, max, default.
    Changed,
    /// Both have it, at another position.
    Moved,
}

impl std::fmt::Display for Change {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Change::Added => "added",
            Change::Removed => "removed",
            Change::Changed => "changed",
            Change::Moved => "moved",
        })
    }
}

/// Why a model does not read a schema's records ([`fits`]).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Unfit {
    /// The model's `meta` names no record schema under [`META_KEY`] (a string model, say), or has no
    /// [`FIELDS_META_KEY`].
    #[error("the model's meta names the feature set {got:?}, not a record schema; it reads no records")]
    NotRecord { got: Option<String> },
    /// The model's [`FIELDS_META_KEY`] or feature names can't be read as a schema's.
    #[error("the model's record meta is malformed: {0}")]
    Meta(String),
    /// A field was added, removed, changed or moved between the two schemas.
    #[error("field `{field}` was {change}: the model was trained on {model}, the records are {schema}")]
    Field { field: String, change: Change, model: String, schema: String },
    /// The fields are the same, the schema's name or version is not.
    #[error("the model was trained on {model}, the records are {schema}")]
    Version { model: String, schema: String },
    /// A feature of the model has another name than the schema gives it.
    #[error("feature {index} of the model is {got:?}, not {expected:?}")]
    Name { index: usize, expected: String, got: Option<String> },
    /// The model is linear and the field has no default: a linear model has no rule for a missing
    /// value.
    #[error("field `{field}` has no default, and a linear model has no rule for a missing value")]
    NoDefault { field: String },
}

/// The field a feature name belongs to: the name up to its first `=` or `:`.
fn field_of(feature: &str) -> &str {
    feature.split(['=', ':']).next().unwrap_or(feature)
}

/// Checks that `model` was trained on `schema` and wraps it with it. Refuses, naming the first field
/// that differs, a model trained on another schema or another version of it (module docs).
pub fn fits(model: LoadedModel, schema: &Schema) -> Result<RecordModel, Unfit> {
    let tag = model.meta().get(META_KEY);
    let model_tag = match tag {
        Some(t) if t.starts_with(tot_core::record::TAG_PREFIX) => t.clone(),
        _ => return Err(Unfit::NotRecord { got: tag.cloned() }),
    };
    let Some(digests) = model.meta().get(FIELDS_META_KEY) else {
        return Err(Unfit::NotRecord { got: tag.cloned() });
    };
    let digests: Vec<&str> = digests.split(',').collect();
    // The model's fields, in order, from its feature names: one run of names per field.
    let mut names: Vec<&str> = Vec::new();
    for i in 0..model.features() {
        let Some(n) = model.feature_name(i) else {
            return Err(Unfit::Meta("the model has no feature names".to_owned()));
        };
        let f = field_of(n);
        if names.last() != Some(&f) {
            names.push(f);
        }
    }
    if names.len() != digests.len() {
        return Err(Unfit::Meta(format!("{} fields in the feature names, {} digests under {FIELDS_META_KEY}", names.len(), digests.len())));
    }
    let theirs: Vec<(&str, &str)> = names.into_iter().zip(digests).collect();
    let differs =
        |field: &str, change: Change| Unfit::Field { field: field.to_owned(), change, model: model_tag.clone(), schema: schema.tag() };
    for (f, d) in schema.fields().iter().zip(schema.field_digests()) {
        match theirs.iter().find(|(n, _)| *n == f.name()) {
            None => return Err(differs(f.name(), Change::Added)),
            Some((_, md)) if md != d => return Err(differs(f.name(), Change::Changed)),
            Some(_) => {}
        }
    }
    if let Some((n, _)) = theirs.iter().find(|(n, _)| schema.field(n).is_none()) {
        return Err(differs(n, Change::Removed));
    }
    if let Some((f, _)) = schema.fields().iter().zip(&theirs).find(|(f, (n, _))| f.name() != *n) {
        return Err(differs(f.name(), Change::Moved));
    }
    if model_tag != schema.tag() {
        return Err(Unfit::Version { model: model_tag, schema: schema.tag() });
    }
    let expected = feature_names(schema);
    for (index, e) in expected.iter().enumerate() {
        let got = model.feature_name(index);
        if got != Some(e.as_str()) {
            return Err(Unfit::Name { index, expected: e.clone(), got: got.map(str::to_owned) });
        }
    }
    if model.features() != expected.len() {
        return Err(Unfit::Meta(format!("the model takes {} features, the schema gives {}", model.features(), expected.len())));
    }
    if model.kind() == model::Kind::Linear
        && let Some(f) = schema.fields().iter().find(|f| f.default().is_none())
    {
        return Err(Unfit::NoDefault { field: f.name().to_owned() });
    }
    Ok(RecordModel { model, schema: schema.clone() })
}

/// A model that reads one schema's records: [`fits`] made it, and it scores only [`Features`]
/// extracted under that schema.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordModel {
    model: LoadedModel,
    schema: Schema,
}

impl RecordModel {
    /// The model inside.
    pub fn model(&self) -> &LoadedModel {
        &self.model
    }

    /// The schema it reads.
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// The model inside, unwrapped.
    pub fn into_model(self) -> LoadedModel {
        self.model
    }

    fn same_schema(&self, x: &Features) -> Result<(), EvalError> {
        if x.schema == self.schema.id() {
            Ok(())
        } else {
            Err(EvalError::OtherSchema { expected: self.schema.id().to_owned(), got: x.schema.clone() })
        }
    }

    /// The raw margin for `x` ([`LoadedModel::margin`]).
    pub fn margin(&self, x: &Features) -> Result<f64, EvalError> {
        self.same_schema(x)?;
        self.model.margin(x.values())
    }

    /// The decision for `x`, with its explanation ([`LoadedModel::evaluate`]).
    pub fn evaluate(&self, x: &Features) -> Result<Decision, EvalError> {
        self.same_schema(x)?;
        self.model.evaluate(x.values())
    }
}

/// A record model takes a record and extracts the features itself.
impl Model for RecordModel {
    type Input = Record;

    fn decide(&self, input: &Record) -> Result<Decision, EvalError> {
        let x = extract(&self.schema, input).map_err(|e| EvalError::InvalidRecord { field: e.field, reason: e.reason })?;
        self.evaluate(&x)
    }
}

#[cfg(test)]
mod tests;
