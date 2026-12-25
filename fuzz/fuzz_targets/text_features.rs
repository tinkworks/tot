//! Text features, in every version: no input panics; a text is read or refused as not UTF-8, never anything else;
//! every term the tokenizer makes is one `text::fits` accepts in a vocabulary; and a model over the
//! text's own terms scores it with a vector that is finite, non-negative, of norm 1, the same bits
//! twice.
#![no_main]

use libfuzzer_sys::fuzz_target;
use tot_model::text::{MAX_TEXT, Version, fits, terms_of};
use tot_model::{EvalError, Limits, Model as _, id_of, load};

/// The most terms of the input that go into the model's vocabulary.
const VOCABULARY: usize = 64;

/// `s` as a JSON string.
fn json(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if u32::from(c) < 0x20 => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fuzz_target!(|input: &[u8]| {
    for version in Version::ALL {
        check(*version, input);
    }
});

fn check(version: Version, input: &[u8]) {
    let tag = version.tag();
    let found = match terms_of(version, input) {
        Ok(t) => t,
        Err(EvalError::NotUtf8 { .. }) => {
            assert!(input.len() > MAX_TEXT || std::str::from_utf8(input).is_err(), "refused UTF-8");
            return;
        }
        Err(e) => panic!("unexpected {e}"),
    };
    assert_eq!(found.truncated(), input.len() > MAX_TEXT);
    let names: Vec<&String> = found.counts().keys().take(VOCABULARY).collect();
    if names.is_empty() {
        return;
    }
    let list = |v: &str| vec![v; names.len()].join(",");
    let text = format!(
        r#"{{"format":2,"features":{},"input_precision":"f64","feature_names":[{}],"margin_threshold":0.0,"meta":{{"features":"{tag}"}},"text":{{"idf":[{}]}},"model":{{"linear":{{"bias":0.0,"weights":[{}]}}}}}}"#,
        names.len(),
        names.iter().map(|n| json(n)).collect::<Vec<_>>().join(","),
        list("1.5"),
        list("0.25"),
    );
    let id = id_of(text.as_bytes(), &Limits::default()).expect("a model of the text's terms loads");
    let model = fits(load(text.as_bytes(), &id, &Limits::default()).expect("pinned")).expect("every term fits");
    let x = model.extract(input).expect("read once, read again");
    assert!(x.matched() > 0);
    let mut squares = 0.0;
    for v in x.values() {
        assert!(v.is_finite() && *v >= 0.0 && *v <= 1.0, "{v}");
        squares += v * v;
    }
    assert!((squares - 1.0f64).abs() < 1e-12, "{squares}");
    let again = model.extract(input).expect("utf-8");
    assert!(x.values().iter().zip(again.values()).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(model.decide(input).is_ok_and(|d| d.margin().is_finite()));
}
