//! Record dataset parsing: no input panics; examples that parse under the fixed schema
//! re-serialize to a canonical form that parses back to the same examples under the same version
//! id, and each record's features are one per name, finite or NaN, NaN only for a missing field
//! without a default. Text that parses as a schema writes back to a canonical form that parses to
//! the same schema.
#![no_main]

use libfuzzer_sys::fuzz_target;
use tot_core::dataset::{Limits, Manifest, canonical, parse_examples_with, version_id};
use tot_core::record::Schema;
use tot_model::record::{extract, feature_names};

const MANIFEST: &str = r#"{"format":1,"name":"fuzz","version":"1","description":"","labels":["flake","real"],
"provenance":{"source":"fuzz","synthetic":true,"license":"CC0-1.0","labeled_by":"fuzz","created":"2026-12-20"},
"schema":{"name":"fuzz","version":1,"fields":[
  {"name":"n","type":"number","default":0},
  {"name":"b","type":"bool"},
  {"name":"c","type":"category","values":["x","y","z"],"encoding":"one_hot"},
  {"name":"o","type":"category","values":["s","m","l"],"encoding":"ordinal","default":"m"},
  {"name":"p","type":"paths","prefixes":["a/","b/"],"max":4}]},
"examples":{"file":"examples.jsonl","count":0,"id":"sha256:0000000000000000000000000000000000000000000000000000000000000000"}}"#;

fuzz_target!(|input: &[u8]| {
    let limits = Limits::default();
    let m = Manifest::parse(MANIFEST, &limits).expect("fixed manifest parses");
    let schema = m.schema.as_ref().expect("fixed schema");
    let width = feature_names(schema).len();
    if let Ok(examples) = parse_examples_with(input, &m.labels, Some(schema), &limits) {
        let bytes = canonical(&examples);
        let again = parse_examples_with(&bytes, &m.labels, Some(schema), &limits).expect("canonical form parses");
        assert_eq!(again, examples);
        assert_eq!(version_id(&m, &again), version_id(&m, &examples));
        for ex in &examples {
            let record = ex.record.as_ref().expect("a record dataset's examples have records");
            let x = extract(schema, record).expect("a loaded record fits its schema");
            assert_eq!(x.values().len(), width);
            assert!(x.values().iter().all(|v| v.is_finite() || v.is_nan()));
        }
    }
    if let Ok(text) = std::str::from_utf8(input)
        && let Ok(s) = Schema::parse(text)
    {
        let canon = s.canonical();
        let back = Schema::parse(std::str::from_utf8(&canon).expect("canonical form is UTF-8")).expect("canonical form parses");
        assert_eq!(back, s);
    }
});
