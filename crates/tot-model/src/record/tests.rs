//! Unit tests: features worked out by hand, missing values, and every way `fits` refuses.

use tear_pbt::prelude::*;
use tear_pbt::property;

use super::*;
use crate::{Limits, id_of, load};

const V1: &str = r#"{"name":"flaky","version":1,"fields":[
    {"name":"reruns","type":"number","default":0},
    {"name":"rerun_passed","type":"bool"},
    {"name":"os","type":"category","values":["linux","macos","windows"],"encoding":"one_hot"},
    {"name":"size","type":"category","values":["s","m","l"],"encoding":"ordinal","default":"s"},
    {"name":"changed","type":"paths","prefixes":["crates/","docs/"],"max":4}
]}"#;

fn v1() -> Schema {
    Schema::parse(V1).expect("v1")
}

fn edited(from: &str, to: &str) -> Schema {
    let text = V1.replace(from, to);
    assert_ne!(text, V1, "{from}");
    Schema::parse(&text).expect("edited schema")
}

/// A one-tree model over `names` with `meta`: it splits on feature `split` at 0.5, missing right.
fn trees(names: &[String], meta: &BTreeMap<String, String>, split: usize) -> LoadedModel {
    let body = format!(
        r#"{{"trees":{{"base_score":0.0,"trees":[{{"nodes":[{{"split":{{"feature":{split},"threshold":0.5,"left":1,"right":2,"missing":"right"}}}},{{"leaf":-1.0}},{{"leaf":1.0}}]}}]}}}}"#
    );
    file(names, meta, &body)
}

fn linear(names: &[String], meta: &BTreeMap<String, String>) -> LoadedModel {
    let weights = vec!["1.0"; names.len()].join(",");
    file(names, meta, &format!(r#"{{"linear":{{"bias":0.0,"weights":[{weights}]}}}}"#))
}

fn file(names: &[String], meta: &BTreeMap<String, String>, body: &str) -> LoadedModel {
    let json = format!(
        r#"{{"format":1,"features":{},"input_precision":"f64","feature_names":{},"margin_threshold":0.0,"meta":{},"model":{body}}}"#,
        names.len(),
        serde_json::to_string(names).expect("names"),
        serde_json::to_string(meta).expect("meta"),
    );
    let id = id_of(json.as_bytes(), &Limits::default()).expect("model checks");
    load(json.as_bytes(), &id, &Limits::default()).expect("model loads")
}

fn trained_on(schema: &Schema) -> LoadedModel {
    trees(&feature_names(schema), &meta(schema), 0)
}

fn num(v: f64) -> Value {
    Value::number(v).expect("finite")
}

fn bits(x: &Features) -> Vec<u64> {
    x.values().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn feature_names_follow_the_schema() {
    assert_eq!(
        feature_names(&v1()),
        ["reruns", "rerun_passed", "os=linux", "os=macos", "os=windows", "size", "changed:crates/", "changed:docs/"]
    );
    let m = meta(&v1());
    assert_eq!(m.get(META_KEY).map(String::as_str), Some("tot-record:flaky/v1"));
    assert_eq!(m.get(FIELDS_META_KEY).map(|d| d.split(',').count()), Some(5));
}

#[test]
fn a_full_record_reads_as_worked_out_by_hand() {
    let r = Record::new()
        .with("reruns", num(3.0))
        .with("rerun_passed", Value::Bool(true))
        .with("os", Value::Category("macos".to_owned()))
        .with("size", Value::Category("l".to_owned()))
        .with("changed", Value::paths(["crates/a/src/lib.rs", "crates/b/x.rs"]));
    let x = extract(&v1(), &r).expect("fits");
    assert_eq!(x.values(), [3.0, 1.0, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0]);
    assert_eq!(x.schema_id(), v1().id());
}

/// A missing field reads as its default, or as NaN in every feature of it.
#[test]
fn missing_values_read_as_the_default_or_nan() {
    let x = extract(&v1(), &Record::new()).expect("fits");
    let nan = f64::NAN.to_bits();
    let zero = 0f64.to_bits();
    assert_eq!(bits(&x), [zero, nan, nan, nan, nan, zero, nan, nan]);
    // A path set given empty is not missing: no path falls under a prefix.
    let empty = extract(&v1(), &Record::new().with("changed", Value::paths(Vec::<String>::new()))).expect("fits");
    assert_eq!(empty.values()[6..], [0.0, 0.0]);
}

#[test]
fn a_tree_sends_a_missing_value_down_its_missing_side() {
    let schema = v1();
    // Split on `rerun_passed`, which has no default: missing goes right (leaf 1).
    let m = fits(trees(&feature_names(&schema), &meta(&schema), 1), &schema).expect("fits");
    let missing = m.decide(&Record::new()).expect("decides");
    assert_eq!(missing.margin(), 1.0);
    let passed = m.decide(&Record::new().with("rerun_passed", Value::Bool(false))).expect("decides");
    assert_eq!(passed.margin(), -1.0);
}

#[test]
fn a_model_trained_on_the_schema_fits_it() {
    let m = fits(trained_on(&v1()), &v1()).expect("fits");
    assert_eq!(m.schema(), &v1());
    assert_eq!(m.model().features(), 8);
}

/// The issue's case: a model trained on v1 is refused for v2 records, naming the field.
#[test]
fn a_model_of_another_version_is_refused_naming_the_field() {
    let model = trained_on(&v1());
    let cases: &[(&str, &str, &str, Change)] = &[
        (r#""values":["linux","macos","windows"]"#, r#""values":["linux","macos","windows","freebsd"]"#, "os", Change::Changed),
        (r#""values":["s","m","l"]"#, r#""values":["s","l","m"]"#, "size", Change::Changed),
        (r#""max":4"#, r#""max":8"#, "changed", Change::Changed),
        (r#""default":0}"#, r#""default":1}"#, "reruns", Change::Changed),
        (r#"{"name":"rerun_passed","type":"bool"},"#, "", "rerun_passed", Change::Removed),
        (r#""name":"rerun_passed","type":"bool""#, r#""name":"rerun_passed","type":"number""#, "rerun_passed", Change::Changed),
    ];
    for (from, to, field, change) in cases {
        // The edit, released as v2.
        let schema = Schema::parse(&V1.replace(from, to).replace(r#""version":1"#, r#""version":2"#)).expect("v2");
        let err = fits(model.clone(), &schema).expect_err(to);
        assert_eq!(
            err,
            Unfit::Field {
                field: (*field).to_owned(),
                change: *change,
                model: "tot-record:flaky/v1".to_owned(),
                schema: "tot-record:flaky/v2".to_owned()
            }
        );
        let shown = err.to_string();
        assert!(shown.contains(&format!("field `{field}` was {change}")) && shown.contains("tot-record:flaky/v2"), "{shown}");
    }
    // A field added at the end of v2.
    let added = Schema::parse(
        &V1.replace(r#""version":1"#, r#""version":2"#).replace(r#""max":4}"#, r#""max":4},{"name":"flake_rate","type":"number"}"#),
    )
    .expect("added");
    assert!(matches!(fits(model.clone(), &added), Err(Unfit::Field { ref field, change: Change::Added, .. }) if field == "flake_rate"));
    // Two fields swapped.
    let swapped = Schema::parse(&V1.replace(r#"{"name":"reruns","type":"number","default":0},"#, "").replace(
        r#"{"name":"rerun_passed","type":"bool"},"#,
        r#"{"name":"rerun_passed","type":"bool"},{"name":"reruns","type":"number","default":0},"#,
    ))
    .expect("swapped");
    assert!(matches!(fits(model.clone(), &swapped), Err(Unfit::Field { ref field, change: Change::Moved, .. }) if field == "rerun_passed"));
    // Same fields, another version: refused, no field to name.
    let bumped = edited(r#""version":1"#, r#""version":2"#);
    assert_eq!(
        fits(model.clone(), &bumped),
        Err(Unfit::Version { model: "tot-record:flaky/v1".to_owned(), schema: "tot-record:flaky/v2".to_owned() })
    );
    let renamed = edited(r#""name":"flaky""#, r#""name":"flaky_or_real""#);
    assert!(matches!(fits(model, &renamed), Err(Unfit::Version { .. })));
}

#[test]
fn a_model_without_record_meta_is_refused() {
    let schema = v1();
    let names = feature_names(&schema);
    let string = BTreeMap::from([(META_KEY.to_owned(), crate::features::TAG.to_owned())]);
    assert!(matches!(fits(trees(&names, &string, 0), &schema), Err(Unfit::NotRecord { got: Some(_) })));
    assert!(matches!(fits(trees(&names, &BTreeMap::new(), 0), &schema), Err(Unfit::NotRecord { got: None })));
    let mut no_digests = meta(&schema);
    no_digests.remove(FIELDS_META_KEY);
    assert!(matches!(fits(trees(&names, &no_digests, 0), &schema), Err(Unfit::NotRecord { .. })));
    let mut short = meta(&schema);
    short.insert(FIELDS_META_KEY.to_owned(), "abc".to_owned());
    assert!(matches!(fits(trees(&names, &short, 0), &schema), Err(Unfit::Meta(_))));
    // The right fields and digests, one feature name wrong inside a field.
    let mut wrong = names.clone();
    wrong[3] = "os=beos".to_owned();
    assert!(matches!(fits(trees(&wrong, &meta(&schema), 0), &schema), Err(Unfit::Name { index: 3, .. })));
}

#[test]
fn a_linear_model_needs_a_default_on_every_field() {
    let schema = v1();
    let err = fits(linear(&feature_names(&schema), &meta(&schema)), &schema).expect_err("rerun_passed has no default");
    assert_eq!(err, Unfit::NoDefault { field: "rerun_passed".to_owned() });
    let all = Schema::parse(
        r#"{"name":"lin","version":1,"fields":[{"name":"a","type":"number","default":0},{"name":"b","type":"bool","default":false}]}"#,
    )
    .expect("all defaults");
    let m = fits(linear(&feature_names(&all), &meta(&all)), &all).expect("fits");
    assert_eq!(m.decide(&Record::new().with("a", num(2.5))).expect("decides").margin(), 2.5);
}

#[test]
fn a_record_or_features_of_another_schema_are_refused() {
    let m = fits(trained_on(&v1()), &v1()).expect("fits");
    let err = m.decide(&Record::new().with("os", Value::Category("beos".to_owned()))).expect_err("not in the vocabulary");
    assert!(matches!(err, EvalError::InvalidRecord { ref field, .. } if field == "os"), "{err}");
    let other = edited(r#""max":4"#, r#""max":5"#);
    let x = extract(&other, &Record::new()).expect("fits the other schema");
    assert!(matches!(m.evaluate(&x), Err(EvalError::OtherSchema { .. })));
    assert!(matches!(m.margin(&x), Err(EvalError::OtherSchema { .. })));
}

/// Any record that fits gives one value per feature, each finite or NaN, NaN only where the field
/// is missing and has no default, and the same bits twice.
#[test]
fn extracted_features_are_one_per_name_and_deterministic() {
    let schema = v1();
    let width = feature_names(&schema).len();
    let input = gens::tuple((gens::u64_range(0..=63), gens::i64_range(-1_000_000..=1_000_000), gens::u64_range(0..=u64::MAX)));
    property(input, |cx, (mask, n, pick): (u64, i64, u64)| {
        let mut r = Record::new();
        let p = usize::try_from(pick % 3).unwrap_or(0);
        #[expect(clippy::cast_precision_loss, reason = "a test value")]
        let n = n as f64 / 8.0;
        let parts: [(&str, Value); 5] = [
            ("reruns", num(n)),
            ("rerun_passed", Value::Bool(pick % 2 == 0)),
            ("os", Value::Category(["linux", "macos", "windows"][p].to_owned())),
            ("size", Value::Category(["s", "m", "l"][p].to_owned())),
            ("changed", Value::paths(["crates/x", "docs/y", "src/z"].into_iter().take(p))),
        ];
        for (i, (name, v)) in parts.into_iter().enumerate() {
            if mask & (1 << i) != 0 {
                r.insert(name, v);
            }
        }
        let x = extract(&schema, &r).expect("fits");
        prop_assert_eq!(x.values().len(), width);
        prop_assert_eq!(bits(&x), bits(&extract(&schema, &r).expect("fits")));
        let names = feature_names(&schema);
        for (name, v) in names.iter().zip(x.values()) {
            let field = schema.field(name.split(['=', ':']).next().unwrap_or(name)).expect("field");
            let missing = r.get(field.name()).is_none() && field.default().is_none();
            prop_assert_eq!(v.is_nan(), missing, "{name}");
        }
        cx.collect(if r.is_empty() { "empty" } else { "some" });
    })
    .check();
}
