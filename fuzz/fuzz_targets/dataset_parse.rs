//! Dataset parsing: no input panics, and examples that parse re-serialize to a canonical form
//! that parses back to the same examples under the same version id.
#![no_main]

use libfuzzer_sys::fuzz_target;
use tot_core::dataset::{Limits, Manifest, canonical, parse_examples, version_id};

const MANIFEST: &str = r#"{"format":1,"name":"fuzz","version":"1","description":"","labels":["ham","spam"],
"provenance":{"source":"fuzz","synthetic":true,"license":"CC0-1.0","labeled_by":"fuzz","created":"2026-12-15"},
"examples":{"file":"examples.jsonl","count":0,"id":"sha256:0000000000000000000000000000000000000000000000000000000000000000"}}"#;

fuzz_target!(|input: &[u8]| {
    let limits = Limits::default();
    let m = Manifest::parse(MANIFEST, &limits).expect("fixed manifest parses");
    let labels = ["spam".to_owned(), "ham".to_owned()];
    if let Ok(examples) = parse_examples(input, &labels, &limits) {
        let bytes = canonical(&examples);
        let again = parse_examples(&bytes, &labels, &limits).expect("canonical form parses");
        assert_eq!(again, examples);
        assert_eq!(version_id(&m, &again), version_id(&m, &examples));
    }
    if let Ok(text) = std::str::from_utf8(input) {
        let _ = Manifest::parse(text, &limits);
    }
});
