//! Dataset parsing: no input panics, and examples that parse re-serialize to a canonical form
//! that parses back to the same examples under the same version id.
#![no_main]

use libfuzzer_sys::fuzz_target;
use tot_core::dataset::{Limits, Manifest, canonical, parse_examples, version_id};

fuzz_target!(|input: &[u8]| {
    let limits = Limits::default();
    let labels = ["spam".to_owned(), "ham".to_owned()];
    if let Ok(examples) = parse_examples(input, &labels, &limits) {
        let bytes = canonical(&examples);
        let again = parse_examples(&bytes, &labels, &limits).expect("canonical form parses");
        assert_eq!(again, examples);
        assert_eq!(version_id(&again), version_id(&examples));
    }
    if let Ok(text) = std::str::from_utf8(input) {
        let _ = Manifest::parse(text, &limits);
    }
});
