//! Records: named, typed values under a versioned schema, for models that read structured inputs
//! (counts, durations, rates, flags, categories, sets of paths) instead of a string.
//!
//! A [`Schema`] has a name, a version and a list of [`Field`]s, each a number, a boolean, a
//! category with a fixed vocabulary (one-hot or ordinal) or a capped set of paths matched against
//! fixed prefixes. A [`Record`] maps field names to [`Value`]s; a field it leaves out is missing.
//! [`Schema::check`] says whether a record fits a schema, naming the field that doesn't. A dataset
//! carries its schema in the manifest and one record per example (docs/datasets.md#records);
//! `tot_model::record` turns a record into the model's numbers (docs/features.md#records).
//!
//! Everything read from a file is bounded and parsed without panicking; the parser is fuzzed
//! (`fuzz/fuzz_targets/record_parse.rs`).
#![deny(clippy::arithmetic_side_effects)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use ring::digest;
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Domain tag hashed before a schema's canonical form, for [`Schema::id`].
pub const SCHEMA_DOMAIN: &str = "tot-record-schema-v1";
/// Prefix of the tag a model trained on a schema records ([`Schema::tag`]).
pub const TAG_PREFIX: &str = "tot-record:";
/// Most fields in a schema.
pub const MAX_FIELDS: usize = 64;
/// Longest schema or field name, in bytes.
pub const MAX_NAME: usize = 64;
/// Most values of a category, or prefixes of a path set.
pub const MAX_VOCABULARY: usize = 256;
/// Longest category value or prefix, in bytes.
pub const MAX_WORD: usize = 256;
/// The largest `max` a path set may declare.
pub const MAX_ITEMS: u32 = 4096;
/// Longest path in a path set, in bytes.
pub const MAX_PATH: usize = 4096;
/// Hex digits of a field's digest ([`Schema::field_digests`]).
pub const DIGEST_HEX: usize = 12;

/// What a field holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Type {
    /// A finite number: a count, a duration, a rate.
    Number,
    /// `true` or `false`.
    Bool,
    /// One of a fixed list of strings.
    Category,
    /// A set of paths, read as which of a fixed list of prefixes they fall under.
    Paths,
}

/// How a category becomes numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Encoding {
    /// One feature per value: 1 for the record's value, 0 for the others.
    OneHot,
    /// One feature: the value's position in the list, from 0. For values with an order.
    Ordinal,
}

/// A finite `f64`, with `-0` read as `0` so that equal numbers have one canonical form.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Number(f64);

/// A `Number` is never NaN, so equality is reflexive.
impl Eq for Number {}

impl Number {
    /// `v` as a number, or `None` for NaN and the infinities.
    #[must_use]
    pub fn new(v: f64) -> Option<Number> {
        // `-0.0 == 0.0`, so this maps both zeros to `+0`.
        v.is_finite().then_some(Number(if v == 0.0 { 0.0 } else { v }))
    }

    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

/// A field's value in a record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Number(Number),
    Bool(bool),
    Category(String),
    /// Sorted and without duplicates, whatever order it was given in: a set.
    Paths(Vec<String>),
}

impl Value {
    /// A number value, or `None` for NaN and the infinities.
    #[must_use]
    pub fn number(v: f64) -> Option<Value> {
        Number::new(v).map(Value::Number)
    }

    /// A path set: sorted, duplicates dropped.
    #[must_use]
    pub fn paths<I: IntoIterator<Item = S>, S: Into<String>>(paths: I) -> Value {
        let set: BTreeSet<String> = paths.into_iter().map(Into::into).collect();
        Value::Paths(set.into_iter().collect())
    }

    fn type_name(&self) -> &'static str {
        match self {
            Value::Number(_) => "a number",
            Value::Bool(_) => "a boolean",
            Value::Category(_) => "a string",
            Value::Paths(_) => "a list of paths",
        }
    }
}

impl Serialize for Value {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            Value::Number(n) => s.serialize_f64(n.0),
            Value::Bool(b) => s.serialize_bool(*b),
            Value::Category(c) => s.serialize_str(c),
            Value::Paths(p) => p.serialize(s),
        }
    }
}

struct ValueVisitor;

impl<'de> Visitor<'de> for ValueVisitor {
    type Value = Value;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a number, a boolean, a string or a list of strings")
    }

    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Value, E> {
        Ok(Value::Bool(v))
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        Value::number(v).ok_or_else(|| E::custom("a number must be finite"))
    }

    #[expect(clippy::cast_precision_loss, reason = "a record's numbers are f64; a larger integer is rounded to the nearest one")]
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Value, E> {
        self.visit_f64(v as f64)
    }

    #[expect(clippy::cast_precision_loss, reason = "a record's numbers are f64; a larger integer is rounded to the nearest one")]
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Value, E> {
        self.visit_f64(v as f64)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Value, E> {
        Ok(Value::Category(v.to_owned()))
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut set = BTreeSet::new();
        while let Some(p) = seq.next_element::<String>()? {
            // Bounded by the line limit of whoever reads the JSON; checked against `max` later.
            set.insert(p);
        }
        Ok(Value::Paths(set.into_iter().collect()))
    }
}

impl<'de> Deserialize<'de> for Value {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Value, D::Error> {
        d.deserialize_any(ValueVisitor)
    }
}

/// Field names and their values. A field that is not here is missing. In JSON, an object whose
/// keys are field names; `null` is read as missing, a key given twice is refused. Written with
/// its keys sorted and missing fields left out.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct Record {
    values: BTreeMap<String, Value>,
}

impl Record {
    #[must_use]
    pub fn new() -> Record {
        Record::default()
    }

    /// Sets `field` to `value`, replacing what it had.
    #[must_use]
    pub fn with(mut self, field: impl Into<String>, value: Value) -> Record {
        self.values.insert(field.into(), value);
        self
    }

    /// Sets `field` to `value`, replacing what it had.
    pub fn insert(&mut self, field: impl Into<String>, value: Value) {
        self.values.insert(field.into(), value);
    }

    #[must_use]
    pub fn get(&self, field: &str) -> Option<&Value> {
        self.values.get(field)
    }

    /// The fields that are present, by name.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.values.iter().map(|(k, v)| (k.as_str(), v))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

struct RecordVisitor;

impl<'de> Visitor<'de> for RecordVisitor {
    type Value = Record;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an object of field values")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Record, A::Error> {
        let mut seen = BTreeSet::new();
        let mut values = BTreeMap::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(de::Error::custom(format!("field `{key}` is given twice")));
            }
            if let Some(v) = map.next_value::<Option<Value>>()? {
                values.insert(key, v);
            }
        }
        Ok(Record { values })
    }
}

impl<'de> Deserialize<'de> for Record {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Record, D::Error> {
        d.deserialize_map(RecordVisitor)
    }
}

/// What kind of field, with what its type needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Number,
    Bool,
    Category {
        /// The vocabulary, in order (the order is the ordinal encoding).
        values: Vec<String>,
        encoding: Encoding,
    },
    Paths {
        /// The prefixes a path is matched against, in order: one feature each.
        prefixes: Vec<String>,
        /// The most paths a value may hold.
        max: u32,
    },
}

/// One field of a schema.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Field {
    name: String,
    kind: Kind,
    default: Option<Value>,
}

impl Field {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn kind(&self) -> &Kind {
        &self.kind
    }

    #[must_use]
    pub fn ty(&self) -> Type {
        match self.kind {
            Kind::Number => Type::Number,
            Kind::Bool => Type::Bool,
            Kind::Category { .. } => Type::Category,
            Kind::Paths { .. } => Type::Paths,
        }
    }

    /// The value a missing one stands for, if the schema gives one. A linear model needs one on
    /// every field; a tree routes a missing value down its `missing` branch.
    #[must_use]
    pub fn default(&self) -> Option<&Value> {
        self.default.as_ref()
    }

    /// Whether `v` is a value of this field; the reason if not.
    pub fn check(&self, v: &Value) -> Result<(), String> {
        match (&self.kind, v) {
            (Kind::Number, Value::Number(_)) | (Kind::Bool, Value::Bool(_)) => Ok(()),
            (Kind::Category { values, .. }, Value::Category(c)) => {
                if values.iter().any(|x| x == c) {
                    Ok(())
                } else {
                    Err(format!("{c:?} is not one of its values ({})", values.join(", ")))
                }
            }
            (Kind::Paths { max, .. }, Value::Paths(p)) => {
                if u32::try_from(p.len()).map_or(true, |n| n > *max) {
                    return Err(format!("has {} paths, more than its max of {max}", p.len()));
                }
                if let Some(bad) = p.iter().find(|x| x.is_empty() || x.len() > MAX_PATH) {
                    return Err(format!("a path is empty or longer than {MAX_PATH} bytes ({} bytes)", bad.len()));
                }
                Ok(())
            }
            (_, v) => Err(format!("is {}, not {}", v.type_name(), expected_name(self.ty()))),
        }
    }

    fn spec(&self) -> FieldSpec {
        let (values, encoding, prefixes, max) = match &self.kind {
            Kind::Number | Kind::Bool => (None, None, None, None),
            Kind::Category { values, encoding } => (Some(values.clone()), Some(*encoding), None, None),
            Kind::Paths { prefixes, max } => (None, None, Some(prefixes.clone()), Some(*max)),
        };
        FieldSpec { name: self.name.clone(), ty: self.ty(), values, encoding, prefixes, max, default: self.default.clone() }
    }
}

fn expected_name(t: Type) -> &'static str {
    match t {
        Type::Number => "a number",
        Type::Bool => "a boolean",
        Type::Category => "one of its values (a string)",
        Type::Paths => "a list of paths",
    }
}

/// A field as written: `{"name": …, "type": …}` and what its type needs. Field order is the
/// canonical order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FieldSpec {
    name: String,
    #[serde(rename = "type")]
    ty: Type,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    values: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    encoding: Option<Encoding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefixes: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default: Option<Value>,
}

/// A schema as written. Field order is the canonical order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SchemaSpec {
    name: String,
    version: u32,
    fields: Vec<FieldSpec>,
}

/// A versioned list of named, typed fields. Only [`Schema::parse`] and deserializing make one, and
/// both check it, so a value is a valid schema.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "SchemaSpec", into = "SchemaSpec")]
pub struct Schema {
    name: String,
    version: u32,
    fields: Vec<Field>,
    id: String,
    digests: Vec<String>,
}

/// Why a schema was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaError(pub String);

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "record schema: {}", self.0)
    }
}

impl std::error::Error for SchemaError {}

/// Why a record does not fit a schema: the field, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordError {
    pub field: String,
    pub reason: String,
}

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "field `{}` {}", self.field, self.reason)
    }
}

impl std::error::Error for RecordError {}

/// A schema or field name: `[a-z][a-z0-9_]*`, at most [`MAX_NAME`] bytes. It can't hold `=`, `:`
/// or `/`, which feature names and tags use as separators.
fn is_name(s: &str) -> bool {
    let mut b = s.bytes();
    s.len() <= MAX_NAME
        && b.next().is_some_and(|c| c.is_ascii_lowercase())
        && b.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
}

/// A list of words (category values or prefixes): 1 to [`MAX_VOCABULARY`], each non-empty, at
/// most [`MAX_WORD`] bytes and without control characters, none twice.
fn check_words(field: &str, what: &str, words: &[String]) -> Result<(), SchemaError> {
    let bad = |why: String| Err(SchemaError(format!("field `{field}`: {what} {why}")));
    if words.is_empty() || words.len() > MAX_VOCABULARY {
        return bad(format!("must hold 1 to {MAX_VOCABULARY} entries, not {}", words.len()));
    }
    let mut seen = BTreeSet::new();
    for w in words {
        if w.is_empty() || w.len() > MAX_WORD || w.chars().any(char::is_control) {
            return bad(format!("{w:?} must be 1 to {MAX_WORD} bytes without control characters"));
        }
        if !seen.insert(w.as_str()) {
            return bad(format!("has {w:?} twice"));
        }
    }
    Ok(())
}

fn field_from(spec: FieldSpec) -> Result<Field, SchemaError> {
    let name = spec.name;
    if !is_name(&name) {
        return Err(SchemaError(format!("field name {name:?} must be [a-z][a-z0-9_]* and at most {MAX_NAME} bytes")));
    }
    let extra = |what: &str| Err(SchemaError(format!("field `{name}`: a {:?} field takes no `{what}`", spec.ty)));
    let need = |what: &str| SchemaError(format!("field `{name}`: a {:?} field needs `{what}`", spec.ty));
    let kind = match spec.ty {
        Type::Number | Type::Bool => {
            for (what, given) in [
                ("values", spec.values.is_some()),
                ("encoding", spec.encoding.is_some()),
                ("prefixes", spec.prefixes.is_some()),
                ("max", spec.max.is_some()),
            ] {
                if given {
                    return extra(what);
                }
            }
            if spec.ty == Type::Number { Kind::Number } else { Kind::Bool }
        }
        Type::Category => {
            if spec.prefixes.is_some() {
                return extra("prefixes");
            }
            if spec.max.is_some() {
                return extra("max");
            }
            let values = spec.values.ok_or_else(|| need("values"))?;
            check_words(&name, "values", &values)?;
            Kind::Category { values, encoding: spec.encoding.ok_or_else(|| need("encoding"))? }
        }
        Type::Paths => {
            if spec.values.is_some() {
                return extra("values");
            }
            if spec.encoding.is_some() {
                return extra("encoding");
            }
            let prefixes = spec.prefixes.ok_or_else(|| need("prefixes"))?;
            check_words(&name, "prefixes", &prefixes)?;
            let max = spec.max.ok_or_else(|| need("max"))?;
            if max == 0 || max > MAX_ITEMS {
                return Err(SchemaError(format!("field `{name}`: max must be 1 to {MAX_ITEMS}, not {max}")));
            }
            Kind::Paths { prefixes, max }
        }
    };
    let field = Field { name, kind, default: None };
    if let Some(d) = &spec.default {
        field.check(d).map_err(|why| SchemaError(format!("field `{}`: its default {why}", field.name)))?;
    }
    Ok(Field { default: spec.default, ..field })
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len().saturating_mul(2));
    for b in bytes {
        s.push(char::from_digit(u32::from(b >> 4), 16).unwrap_or('0'));
        s.push(char::from_digit(u32::from(b & 15), 16).unwrap_or('0'));
    }
    s
}

fn compact<T: Serialize>(v: &T) -> Vec<u8> {
    // Strings, numbers, booleans and lists of them: serializing can't fail.
    serde_json::to_vec(v).unwrap_or_default()
}

impl TryFrom<SchemaSpec> for Schema {
    type Error = SchemaError;

    fn try_from(spec: SchemaSpec) -> Result<Schema, SchemaError> {
        if !is_name(&spec.name) {
            return Err(SchemaError(format!("name {:?} must be [a-z][a-z0-9_]* and at most {MAX_NAME} bytes", spec.name)));
        }
        if spec.version == 0 {
            return Err(SchemaError("version starts at 1".to_owned()));
        }
        if spec.fields.is_empty() || spec.fields.len() > MAX_FIELDS {
            return Err(SchemaError(format!("must have 1 to {MAX_FIELDS} fields, not {}", spec.fields.len())));
        }
        let mut seen = BTreeSet::new();
        let mut fields = Vec::with_capacity(spec.fields.len());
        for f in spec.fields {
            let field = field_from(f)?;
            if !seen.insert(field.name.clone()) {
                return Err(SchemaError(format!("field `{}` is given twice", field.name)));
            }
            fields.push(field);
        }
        let mut schema = Schema { name: spec.name, version: spec.version, fields, id: String::new(), digests: Vec::new() };
        schema.digests = schema
            .fields
            .iter()
            .map(|f| {
                let d = digest::digest(&digest::SHA256, &compact(&f.spec()));
                hex(d.as_ref().get(..DIGEST_HEX / 2).unwrap_or_default())
            })
            .collect();
        let mut ctx = digest::Context::new(&digest::SHA256);
        ctx.update(SCHEMA_DOMAIN.as_bytes());
        ctx.update(b"\n");
        ctx.update(&schema.canonical());
        schema.id = format!("sha256:{}", hex(ctx.finish().as_ref()));
        Ok(schema)
    }
}

impl From<Schema> for SchemaSpec {
    fn from(s: Schema) -> SchemaSpec {
        SchemaSpec { fields: s.fields.iter().map(Field::spec).collect(), name: s.name, version: s.version }
    }
}

impl Schema {
    /// Parses and checks a schema written as JSON.
    pub fn parse(text: &str) -> Result<Schema, SchemaError> {
        serde_json::from_str(text).map_err(|e| SchemaError(e.to_string()))
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    #[must_use]
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    #[must_use]
    pub fn field(&self, name: &str) -> Option<&Field> {
        self.fields.iter().find(|f| f.name == name)
    }

    /// What a model trained on this schema records under `features` in its `meta`:
    /// `tot-record:<name>/v<version>`.
    #[must_use]
    pub fn tag(&self) -> String {
        format!("{TAG_PREFIX}{}/v{}", self.name, self.version)
    }

    /// `sha256:` and the hex SHA-256 of [`SCHEMA_DOMAIN`], `\n` and the [`canonical`](Self::canonical) form.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// One digest per field, in order: the first [`DIGEST_HEX`] hex digits of the SHA-256 of the
    /// field's canonical JSON. Equal digests mean the field is written the same: name, type,
    /// vocabulary or prefixes and their order, max, default.
    #[must_use]
    pub fn field_digests(&self) -> &[String] {
        &self.digests
    }

    /// One line of compact JSON: `name`, `version`, `fields` (each `name`, `type`, then `values`,
    /// `encoding`, `prefixes`, `max`, `default` where given), no trailing newline.
    #[must_use]
    pub fn canonical(&self) -> Vec<u8> {
        compact(&SchemaSpec::from(self.clone()))
    }

    /// Whether `record` fits: every field it has is one of the schema's, with a value of the
    /// field's type (a category's value in its vocabulary, a path set within its max). A field it
    /// leaves out is missing, which is allowed.
    pub fn check(&self, record: &Record) -> Result<(), RecordError> {
        for (name, value) in record.iter() {
            let Some(field) = self.field(name) else {
                return Err(RecordError { field: name.to_owned(), reason: format!("is not a field of {}", self.tag()) });
            };
            field.check(value).map_err(|reason| RecordError { field: name.to_owned(), reason })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod props;

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) const SCHEMA: &str = r#"{"name":"flaky","version":1,"fields":[
        {"name":"reruns","type":"number","default":0},
        {"name":"rerun_passed","type":"bool"},
        {"name":"os","type":"category","values":["linux","macos","windows"],"encoding":"one_hot"},
        {"name":"size","type":"category","values":["s","m","l"],"encoding":"ordinal","default":"s"},
        {"name":"changed","type":"paths","prefixes":["crates/","docs/"],"max":4}
    ]}"#;

    fn schema() -> Schema {
        Schema::parse(SCHEMA).expect("schema parses")
    }

    #[test]
    fn a_schema_parses_and_writes_back_canonically() {
        let s = schema();
        assert_eq!(s.tag(), "tot-record:flaky/v1");
        assert_eq!(s.fields().len(), 5);
        assert_eq!(s.field_digests().len(), 5);
        assert!(s.field_digests().iter().all(|d| d.len() == DIGEST_HEX));
        let canon = String::from_utf8(s.canonical()).expect("utf8");
        assert!(canon.starts_with(r#"{"name":"flaky","version":1,"fields":[{"name":"reruns","type":"number","default":0.0}"#), "{canon}");
        assert_eq!(Schema::parse(&canon).expect("canonical parses"), s);
        assert_eq!(serde_json::to_string(&s).expect("serializes").as_bytes(), s.canonical());
    }

    /// The schema id is part of a dataset's identity: pin it so the canonical form can't change
    /// unnoticed.
    #[test]
    fn the_schema_id_is_pinned() {
        assert_eq!(schema().id(), "sha256:e06bfe44997af693af88c4e8cae2d11f1c9cf87c4d9e74bc11510fb82fce4776");
    }

    #[test]
    fn a_field_digest_changes_with_the_field_alone() {
        let a = schema();
        let b = Schema::parse(&SCHEMA.replace(r#""max":4"#, r#""max":5"#)).expect("b");
        assert_eq!(a.field_digests()[..4], b.field_digests()[..4]);
        assert_ne!(a.field_digests()[4], b.field_digests()[4]);
        let reordered = Schema::parse(&SCHEMA.replace(r#"["s","m","l"]"#, r#"["m","s","l"]"#)).expect("reordered");
        assert_ne!(a.field_digests()[3], reordered.field_digests()[3], "an ordinal's order is its meaning");
        let v2 = Schema::parse(&SCHEMA.replace(r#""version":1"#, r#""version":2"#)).expect("v2");
        assert_eq!(a.field_digests(), v2.field_digests());
        assert_ne!(a.id(), v2.id());
    }

    #[test]
    fn bad_schemas_are_refused_with_a_reason() {
        let cases: &[(&str, &str, &str)] = &[
            (r#""name":"flaky""#, r#""name":"Flaky""#, "name"),
            (r#""version":1"#, r#""version":0"#, "version"),
            (r#""name":"reruns""#, r#""name":"rerun_passed""#, "twice"),
            (r#""name":"reruns""#, r#""name":"re=runs""#, "field name"),
            (r#""type":"number","default":0"#, r#""type":"number","default":true"#, "default"),
            (r#""encoding":"one_hot""#, r#""encoding":"hot""#, "variant"),
            (r#","encoding":"one_hot""#, "", "needs `encoding`"),
            (r#""values":["linux","macos","windows"]"#, r#""values":["linux","linux"]"#, "twice"),
            (r#""values":["linux","macos","windows"]"#, r#""values":[]"#, "1 to"),
            (r#""default":"s""#, r#""default":"xl""#, "default"),
            (r#""max":4"#, r#""max":0"#, "max"),
            (r#""max":4"#, r#""max":4,"values":["a"]"#, "takes no"),
            (r#""type":"bool""#, r#""type":"bool","max":3"#, "takes no"),
            (r#""prefixes":["crates/","docs/"]"#, r#""prefixes":[""]"#, "prefixes"),
            (r#""prefixes":["crates/","docs/"]"#, r#""prefixes":["a\nb"]"#, "control"),
            (r#""version":1"#, r#""version":1,"extra":1"#, "unknown field"),
        ];
        for (from, to, needle) in cases {
            let text = SCHEMA.replace(from, to);
            assert_ne!(text, SCHEMA, "{from}");
            let err = Schema::parse(&text).expect_err(to);
            assert!(err.0.contains(needle), "{to}: {err}");
        }
        assert!(Schema::parse(r#"{"name":"x","version":1,"fields":[]}"#).is_err());
    }

    #[test]
    fn records_are_checked_field_by_field() {
        let s = schema();
        let ok = Record::new()
            .with("reruns", Value::number(2.0).expect("finite"))
            .with("os", Value::Category("linux".to_owned()))
            .with("changed", Value::paths(["docs/a.md", "crates/x/src/lib.rs"]));
        assert_eq!(s.check(&ok), Ok(()));
        assert_eq!(s.check(&Record::new()), Ok(()), "every field may be missing");
        let cases = [
            (Record::new().with("nope", Value::Bool(true)), "nope", "not a field"),
            (Record::new().with("reruns", Value::Bool(true)), "reruns", "not a number"),
            (Record::new().with("os", Value::Category("beos".to_owned())), "os", "not one of"),
            (Record::new().with("changed", Value::paths(["a", "b", "c", "d", "e"])), "changed", "max of 4"),
            (Record::new().with("changed", Value::paths([""])), "changed", "empty"),
        ];
        for (r, field, needle) in cases {
            let e = s.check(&r).expect_err(field);
            assert_eq!(e.field, field);
            assert!(e.to_string().contains(needle), "{e}");
        }
    }

    #[test]
    fn records_read_from_json_normalize_and_refuse_duplicates() {
        let r: Record =
            serde_json::from_str(r#"{"size":"m","reruns":-0.0,"os":null,"changed":["docs/","crates/","docs/"]}"#).expect("parses");
        assert_eq!(serde_json::to_string(&r).expect("writes"), r#"{"changed":["crates/","docs/"],"reruns":0.0,"size":"m"}"#);
        assert!(serde_json::from_str::<Record>(r#"{"size":"m","size":"l"}"#).is_err_and(|e| e.to_string().contains("twice")));
        assert!(serde_json::from_str::<Record>(r#"{"size":{}}"#).is_err());
        assert!(serde_json::from_str::<Record>(r#"{"reruns":1e999}"#).is_err());
        assert!(serde_json::from_str::<Record>(r#"{"changed":[1]}"#).is_err());
        assert!(serde_json::from_str::<Record>("[]").is_err());
    }

    #[test]
    fn numbers_are_finite_and_have_one_zero() {
        assert_eq!(Number::new(f64::NAN), None);
        assert_eq!(Number::new(f64::INFINITY), None);
        assert_eq!(Number::new(-0.0).map(|n| n.get().to_bits()), Some(0.0f64.to_bits()));
        assert_eq!(Number::new(1.5).map(Number::get), Some(1.5));
    }
}
