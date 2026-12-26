//! A text model's vectors and margins, bit for bit, on every platform: each fixed text below is
//! extracted with the toy model `TOY` and every nonzero value and the margin compared by its bits
//! with `tests/golden/text-bits.txt`, whose SHA-256 is pinned, so an edited expectation fails here
//! instead of passing quietly. The test's path holds `bit_exact`, so CI's `bit-exact` job
//! (`cargo test -p tot-model bit_exact`) runs it on x86 and ARM Linux, `i686.yml` on 32-bit x86 and
//! `hosts.yml` on macOS arm64.
//!
//! The texts are made up. They reach repeated terms (`1 + ln tf` with `tf` from 1 to 5), IDFs and
//! weights that are not short binary fractions, a URL with a host, a code fence, non-ASCII words
//! and n-grams, removed and space-like code points, and a text cut at the cap.
//!
//! To change the features or the model on purpose: print the new file with
//! `cargo test -p tot-model print_text_bits -- --ignored --nocapture`, replace
//! `tests/golden/text-bits.txt` with the lines between the markers, and update `TEXT_BITS_SHA256`.

use ring::digest;

use super::tests::model;
use super::{MAX_TEXT, Normalized, TextModel, Version};
use crate::Model as _;

const TEXT_BITS: &str = include_str!("../../tests/golden/text-bits.txt");
/// The SHA-256 of `tests/golden/text-bits.txt`.
const TEXT_BITS_SHA256: &str = "b026b0334f458df24400c73a2374dfd3e27e626392093993f07c1834bf15e957";

/// The toy vocabulary, its IDFs and its weights: trained on nothing.
const TOY: &[(&str, f64, f64)] = &[
    ("c: fr", 1.1, 0.3),
    ("c:café", 2.3, -0.7),
    ("c:ee m", 1.7, 0.11),
    ("c:fre", 1.29, 0.45),
    ("c:ney", 1.41, 0.2),
    ("h:example.com", 3.08, 1.3),
    ("m:code_fence", 1.92, -0.9),
    ("m:url", 1.51, 0.6),
    ("w:café", 2.61, -0.35),
    ("w:click", 1.85, 0.8),
    ("w:free", 1.22, 0.55),
    ("w:here", 1.0, 0.05),
    ("w:let", 2.1, -1.1),
    ("w:money", 1.34, 0.65),
];

fn toy() -> TextModel {
    let names: Vec<&str> = TOY.iter().map(|t| t.0).collect();
    let idf: Vec<f64> = TOY.iter().map(|t| t.1).collect();
    let weights: Vec<f64> = TOY.iter().map(|t| t.2).collect();
    model(&names, &idf, &weights)
}

/// Each case's name and text, in one fixed order.
fn cases() -> Vec<(&'static str, Vec<u8>)> {
    let mut long = "free money ".repeat(MAX_TEXT / 11 + 1);
    long.push_str("café");
    vec![
        ("one_word", b"free".to_vec()),
        ("repeats", b"Free free FREE free free money money click".to_vec()),
        ("url", b"Click here: https://www.example.com/win?x=1 for FREE money".to_vec()),
        ("fence", b"Here:\n```\nlet x = 1;\n```\nfree".to_vec()),
        ("non_ascii", "Café café\u{a0}free\u{200b} money \u{3000}café".as_bytes().to_vec()),
        ("cut_at_cap", long.into_bytes()),
    ]
}

/// `<case> <term> <16 hex digits>` for each nonzero value, then `<case> margin <16 hex digits>`.
fn computed() -> String {
    let m = toy();
    let mut out = String::new();
    for (case, text) in cases() {
        let x = m.extract(&text).expect("utf-8");
        for (i, v) in x.values().iter().enumerate() {
            if *v != 0.0 {
                let name = m.model().feature_name(i).expect("named");
                out.push_str(&format!("{case} {name:?} {:016x}\n", v.to_bits()));
            }
        }
        let d = m.decide(&text).expect("decides");
        out.push_str(&format!("{case} margin {:016x}\n", d.margin.to_bits()));
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn the_expected_text_bits_are_the_pinned_file() {
    assert_eq!(
        hex(digest::digest(&digest::SHA256, TEXT_BITS.as_bytes()).as_ref()),
        TEXT_BITS_SHA256,
        "tests/golden/text-bits.txt changed: if on purpose, update TEXT_BITS_SHA256 (see the module doc)"
    );
}

#[test]
fn every_text_value_and_margin_gives_the_same_bits_on_every_platform() {
    let got = computed();
    let mut want = TEXT_BITS.lines();
    for g in got.lines() {
        let w = want.next();
        assert_eq!(w, Some(g), "expected {w:?}, computed {g}");
    }
    assert_eq!(want.next(), None, "the file has more lines than the cases give");
}

/// What version 2 makes of each code point on its own, hashed: any change of its Unicode tables, or of
/// the order of its steps, is a new [`TAG_V2`](super::TAG_V2).
#[test]
fn version_2_gives_every_code_point_the_same_normalization() {
    let mut all = digest::Context::new(&digest::SHA256);
    for c in '\0'..=char::MAX {
        let mut bytes = [0; 4];
        let n = Normalized::of(Version::V2, c.encode_utf8(&mut bytes));
        all.update(n.chars.as_bytes());
        all.update(b"\n");
    }
    assert_eq!(
        hex(all.finish().as_ref()),
        "0159f88d6f6eef9d31732ba15a257b4c178c9858976cbe7500aa34f3e0929a2c",
        "version 2's normalization changed: it needs a new tag"
    );
}

/// The cases keep reaching what they exist for.
#[test]
fn the_cases_reach_what_they_pin() {
    let m = toy();
    let value = |case: &str, term: &str| {
        let (_, text) = cases().into_iter().find(|c| c.0 == case).expect("case");
        let i = TOY.iter().position(|t| t.0 == term).expect("term");
        m.extract(&text).expect("utf-8").values()[i]
    };
    assert!(value("url", "h:example.com") > 0.0 && value("url", "m:url") > 0.0);
    assert!(value("fence", "m:code_fence") > 0.0 && value("fence", "w:let") > 0.0);
    assert!(value("non_ascii", "w:café") > 0.0 && value("non_ascii", "c:café") > 0.0);
    assert!(value("non_ascii", "w:free") > 0.0, "the zero-width space is removed");
    assert!(value("repeats", "w:free") > value("repeats", "w:money"));
    let (_, long) = cases().pop().expect("cut");
    assert!(m.extract(&long).expect("utf-8").truncated());
    assert_eq!(value("cut_at_cap", "w:café"), 0.0, "the tail past the cap is not read");
}

#[test]
#[ignore = "prints text-bits.txt for a deliberate change; see the module doc"]
fn print_text_bits() {
    println!("-----8<-----\n{}-----8<-----", computed());
}
