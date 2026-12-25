//! Record models and datasets under a schema built from the input: a manifest with that schema
//! parses, records built for it load through `verify` and give one value per feature name, and
//! `record::fits` accepts a model exactly when the model names the schema's features, carries its
//! tag and field digests and, if linear, no field lacks a default. The model is trained on the same
//! schema, on an edit of it, or has a name or digest replaced by input text.
#![no_main]

use std::collections::{BTreeMap, BTreeSet};

use libfuzzer_sys::fuzz_target;
use serde_json::{Map, Value, json};
use tot_core::dataset::{Limits as DatasetLimits, Manifest, verify, version_id};
use tot_core::record::{MAX_FIELDS, MAX_ITEMS, MAX_VOCABULARY, MAX_WORD, Schema};
use tot_model::record::{FIELDS_META_KEY, META_KEY, RecordModel, Unfit, extract, feature_names, fits, meta};
use tot_model::{EvalError, Limits, LoadedModel, Model as _, id_of, load};

const NO_ID: &str = "sha256:0000000000000000000000000000000000000000000000000000000000000000";

/// The input as a stream of choices; zeros once it runs out, so every input builds something.
struct Input<'a>(&'a [u8]);

impl Input<'_> {
    fn byte(&mut self) -> usize {
        let Some((first, rest)) = self.0.split_first() else { return 0 };
        self.0 = rest;
        usize::from(*first)
    }

    fn below(&mut self, n: usize) -> usize {
        self.byte() % n
    }

    /// Up to 255 bytes of the input as text, cut to `max` bytes.
    fn text(&mut self, max: usize) -> String {
        let n = self.byte().min(self.0.len());
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        let mut s = String::from_utf8_lossy(head).into_owned();
        s.truncate(s.floor_char_boundary(max));
        s
    }

    fn number(&mut self) -> f64 {
        let v = f64::from_le_bytes(std::array::from_fn(|_| self.byte() as u8));
        if v.is_finite() { v } else { 0.0 }
    }

    /// A vocabulary the schema rules allow: 1 to 256 distinct words without control characters.
    fn words(&mut self) -> Vec<String> {
        let count = 1 + self.below(MAX_VOCABULARY);
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for i in 0..count {
            let mut w = self.text(MAX_WORD);
            w.retain(|c| !c.is_control());
            let mut k = 0;
            while w.is_empty() || seen.contains(&w) {
                w = format!("v{i}_{k}");
                k += 1;
            }
            seen.insert(w.clone());
            out.push(w);
        }
        out
    }

    /// A value `field` (as written in the schema) allows.
    fn value(&mut self, field: &Value) -> Value {
        match field["type"].as_str().expect("a type") {
            "number" => json!(self.number()),
            "bool" => json!(self.below(2) == 1),
            "category" => {
                let values = field["values"].as_array().expect("values");
                values[self.below(values.len())].clone()
            }
            _ => {
                let max = usize::try_from(field["max"].as_u64().expect("max")).expect("small");
                let prefixes = field["prefixes"].as_array().expect("prefixes");
                let paths = (0..self.below(8).min(max)).map(|_| {
                    // Under a prefix or not; never empty.
                    let under = if self.below(2) == 1 { prefixes[self.below(prefixes.len())].as_str().expect("text") } else { "/" };
                    format!("{under}{}", self.text(64))
                });
                Value::Array(paths.map(Value::from).collect())
            }
        }
    }

    fn field(&mut self, name: String) -> Value {
        let mut f = match self.below(5) {
            0 => json!({"name": name, "type": "number"}),
            1 => json!({"name": name, "type": "bool"}),
            2 => json!({"name": name, "type": "category", "values": self.words(), "encoding": "one_hot"}),
            3 => json!({"name": name, "type": "category", "values": self.words(), "encoding": "ordinal"}),
            _ => json!({"name": name, "type": "paths", "prefixes": self.words(), "max": 1 + self.byte() * 16 % MAX_ITEMS as usize}),
        };
        if self.below(4) != 0 {
            f["default"] = self.value(&f);
        }
        f
    }

    fn schema(&mut self) -> Value {
        let count = 1 + self.below(MAX_FIELDS);
        let fields: Vec<Value> = (0..count).map(|i| self.field(format!("f{i}"))).collect();
        json!({"name": "fuzz", "version": 1 + self.byte(), "fields": fields})
    }

    /// `schema` with at most one edit; it stays a valid schema.
    fn edited(&mut self, schema: &Value) -> Value {
        let mut s = schema.clone();
        let edit = self.below(8);
        let bump = 1 + s["version"].as_u64().expect("version");
        let fields = s["fields"].as_array_mut().expect("fields");
        let (i, j) = (self.below(fields.len()), self.below(fields.len()));
        match edit {
            1 => fields.swap(i, j),
            2 if fields.len() > 1 => drop(fields.remove(i)),
            3 if fields.len() < MAX_FIELDS => fields.insert(i, self.field("added".to_owned())),
            4 => fields[i] = self.field(format!("f{i}")),
            5 => fields[i]["name"] = json!("renamed"),
            6 => s["version"] = json!(bump),
            7 => s["name"] = json!("other"),
            _ => {}
        }
        s
    }
}

fn manifest(schema: &Value, count: usize, id: &str) -> String {
    json!({
        "format": 1, "name": "fuzz", "version": "1", "description": "", "labels": ["flake", "real"],
        "provenance": {"source": "fuzz", "synthetic": true, "license": "CC0-1.0", "labeled_by": "fuzz", "created": "2026-12-25"},
        "schema": schema,
        "examples": {"file": "examples.jsonl", "count": count, "id": id},
    })
    .to_string()
}

fn parse(schema: &Value) -> Schema {
    Schema::parse(&schema.to_string()).expect("a schema built by the rules parses")
}

/// A model over `names`: linear with every weight 1, or one tree that splits on the feature `split`.
fn model(names: &[String], meta: &BTreeMap<String, String>, linear: bool, split: usize) -> Option<LoadedModel> {
    let body = if linear {
        json!({"linear": {"bias": 0.0, "weights": vec![1.0; names.len()]}})
    } else {
        json!({"trees": {"base_score": 0.0, "trees": [{"nodes": [
            {"split": {"feature": split, "threshold": 0.5, "left": 1, "right": 2, "missing": "right"}},
            {"leaf": -1.0},
            {"leaf": 1.0},
        ]}]}})
    };
    let text = json!({
        "format": 1, "features": names.len(), "input_precision": "f64", "feature_names": names,
        "margin_threshold": 0.0, "meta": meta, "model": body,
    })
    .to_string();
    let id = id_of(text.as_bytes(), &Limits::default()).ok()?;
    Some(load(text.as_bytes(), &id, &Limits::default()).expect("the pin id_of returned loads"))
}

/// The refusal names a field of one of the two sides, and shows without panicking.
fn check_refusal(e: &Unfit, names: &[String], schema: &Schema) {
    assert!(!e.to_string().is_empty());
    if let Unfit::Field { field, .. } | Unfit::NoDefault { field } = e {
        let in_model = names.iter().any(|n| n.split(['=', ':']).next() == Some(field.as_str()));
        assert!(in_model || schema.field(field).is_some(), "{field:?} is a field of neither side");
    }
}

fuzz_target!(|input: &[u8]| {
    let mut input = Input(input);
    let written = input.schema();
    let schema = parse(&written);
    let names = feature_names(&schema);

    // The model: of the schema or an edit of it, then maybe one name or meta value replaced.
    let trained_on = parse(&input.edited(&written));
    let mut model_names = feature_names(&trained_on);
    let mut model_meta = meta(&trained_on);
    let tampered = input.below(5);
    match tampered {
        1 => {
            let i = input.below(model_names.len());
            model_names[i] = input.text(MAX_WORD);
        }
        2 => drop(model_meta.insert(FIELDS_META_KEY.to_owned(), input.text(MAX_WORD))),
        3 => drop(model_meta.insert(META_KEY.to_owned(), input.text(MAX_WORD))),
        _ => {}
    }
    let linear = input.below(2) == 1;
    let split = input.below(model_names.len());
    let fitted: Option<RecordModel> = match model(&model_names, &model_meta, linear, split) {
        // The loader refuses an empty name or one given twice.
        None => {
            assert_eq!(tampered, 1, "a model of a schema loads");
            None
        }
        Some(m) => {
            let has_defaults = schema.fields().iter().all(|f| f.default().is_some());
            let should = model_names == names && model_meta == meta(&schema) && (!linear || has_defaults);
            match fits(m, &schema) {
                Ok(m) => {
                    assert!(should, "a model of other features fits");
                    Some(m)
                }
                Err(e) => {
                    assert!(!should, "a model of the schema is refused: {e}");
                    check_refusal(&e, &model_names, &schema);
                    None
                }
            }
        }
    };

    // Records of the schema, read the way a dataset is: through its manifest.
    let mut lines = String::new();
    let count = input.below(4);
    for i in 0..count {
        let mut record = Map::new();
        for f in written["fields"].as_array().expect("fields") {
            if input.below(4) != 0 {
                record.insert(f["name"].as_str().expect("a name").to_owned(), input.value(f));
            }
        }
        lines.push_str(&json!({"id": format!("r{i}"), "record": record, "label": "real"}).to_string());
        lines.push('\n');
    }
    let limits = DatasetLimits::default();
    let unpinned = Manifest::parse(&manifest(&written, count, NO_ID), &limits).expect("a manifest with the schema parses");
    assert_eq!(unpinned.schema.as_ref(), Some(&schema));
    let examples = tot_core::dataset::parse_examples_with(lines.as_bytes(), &unpinned.labels, Some(&schema), &limits)
        .expect("records built for the schema fit it");
    let id = version_id(&unpinned, &examples);
    let dataset = verify(&manifest(&written, count, &id), lines.as_bytes(), Some(&id), &limits).expect("verifies under its id");
    for ex in dataset.examples() {
        let record = ex.record.as_ref().expect("a record dataset's examples have records");
        let x = extract(&schema, record).expect("a loaded record fits its schema");
        assert_eq!(x.values().len(), names.len());
        assert!(x.values().iter().all(|v| v.is_finite() || v.is_nan()));
        let Some(m) = &fitted else { continue };
        match (m.margin(&x), m.decide(record)) {
            (Ok(margin), Ok(d)) => assert!(margin.is_finite() && margin.to_bits() == d.margin().to_bits()),
            // Weights of 1 over numbers near `f64::MAX`.
            (Err(EvalError::MarginNotFinite), Err(EvalError::MarginNotFinite)) if linear => {}
            (margin, decision) => panic!("{margin:?} and {decision:?}"),
        }
    }
});
