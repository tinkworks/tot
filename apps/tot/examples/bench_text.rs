//! Benchmarks a text model on a 2 KiB body: warm latency of one decision (normalization, terms,
//! TF-IDF vector over the vocabulary, linear model and its explanation), for `docs/benchmarks.md`.
//!
//! ```bash
//! cargo build --release --locked -p tot --example bench_text
//! target/release/examples/bench_text            # vocabulary of 20,000 terms
//! target/release/examples/bench_text 32768      # the loader's largest
//! target/release/examples/bench_text 20000 tot-text-features-v2+unicode-16.0   # another version
//! ```
//!
//! No model is trained or shipped: the texts are made up from a fixed word list with a fixed
//! seed, the vocabulary is the most common terms over them, the IDFs are sklearn's smoothed ones
//! and the weights a fixed pattern. Latency depends on the body's length and the vocabulary's
//! size, not on what the weights are.

#![expect(clippy::disallowed_methods, reason = "a benchmark: wall time is what it measures")]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "a benchmark: bounded counts and nanos fit the target types"
)]

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use tot_model::text::{TAG, TextModel, Version, fits, terms_of};
use tot_model::{Limits, Model as _, id_of, load};

const WORDS: &[&str] = &[
    "the", "a", "build", "fails", "when", "I", "run", "tests", "on", "my", "laptop", "please", "help", "error", "crate", "version",
    "update", "FREE", "money", "click", "here", "win", "offer", "today", "only", "café", "naïve", "über", "release", "notes", "patch",
    "thanks", "panic", "line", "file", "expected", "found", "cargo", "linux", "macOS", "works", "fine", "after", "before", "bump",
];

/// A made-up body of at least `len` bytes, cut at a word: prose, a URL, a code block.
fn body(seed: &mut u64, len: usize) -> String {
    let mut out = String::new();
    while out.len() < len {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        let r = (*seed >> 33) as usize;
        match r % 41 {
            0 => out.push_str("see https://www.example.com/issues/1?x=2 "),
            1 => out.push_str("\n```rust\nlet x = 1;\n```\n"),
            2 => out.push_str(".\n\n"),
            _ => {
                out.push_str(WORDS[r % WORDS.len()]);
                out.push(' ');
            }
        }
    }
    out
}

fn model(vocabulary: usize, version: Version) -> anyhow::Result<TextModel> {
    let mut seed = 7_u64;
    let docs: Vec<String> = (0..400).map(|_| body(&mut seed, 2048)).collect();
    let mut df: BTreeMap<String, u32> = BTreeMap::new();
    for d in &docs {
        for t in terms_of(version, d.as_bytes())?.counts().keys() {
            *df.entry(t.clone()).or_default() += 1;
        }
    }
    let mut by_df: Vec<(String, u32)> = df.into_iter().collect();
    by_df.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    // Pad with terms no text has, so the vocabulary has the size asked for.
    let mut vocab: Vec<(String, u32)> = by_df.into_iter().take(vocabulary).collect();
    for i in vocab.len()..vocabulary {
        vocab.push((format!("w:pad{i}"), 1));
    }
    let n = docs.len() as f64;
    let names: Vec<String> = vocab.iter().map(|(t, _)| serde_json::to_string(t)).collect::<Result<_, _>>()?;
    let idf: Vec<String> = vocab.iter().map(|(_, d)| format!("{:?}", ((1.0 + n) / (1.0 + f64::from(*d))).ln() + 1.0)).collect();
    let weights: Vec<String> = (0..vocabulary).map(|i| format!("{:?}", ((i % 13) as f64 - 6.0) / 10.0)).collect();
    let text = format!(
        r#"{{"format":2,"features":{vocabulary},"input_precision":"f64","feature_names":[{}],"margin_threshold":0.0,"meta":{{"features":"{}"}},"text":{{"idf":[{}]}},"model":{{"linear":{{"bias":0.0,"weights":[{}]}}}}}}"#,
        names.join(","),
        version.tag(),
        idf.join(","),
        weights.join(",")
    );
    let pin = id_of(text.as_bytes(), &Limits::default())?;
    Ok(fits(load(text.as_bytes(), &pin, &Limits::default())?)?)
}

fn main() -> anyhow::Result<()> {
    let vocabulary: usize = std::env::args().nth(1).map_or(Ok(20_000), |a| a.parse())?;
    let tag = std::env::args().nth(2).unwrap_or_else(|| TAG.to_owned());
    let version = Version::from_tag(&tag).with_context(|| format!("{tag:?} is not a version of the text features"))?;
    let m = model(vocabulary, version)?;
    let mut seed = 99_u64;
    let bodies: Vec<Vec<u8>> = (0..64)
        .map(|_| {
            let mut b = body(&mut seed, 2048).into_bytes();
            b.truncate(2048);
            while std::str::from_utf8(&b).is_err() {
                b.pop();
            }
            b
        })
        .collect();
    let warm = Instant::now();
    let mut i = 0_usize;
    while warm.elapsed() < Duration::from_millis(300) {
        black_box(m.decide(black_box(&bodies[i % bodies.len()]))?);
        i += 1;
    }
    let timed = 5_000;
    let mut ns = Vec::with_capacity(timed);
    for i in 0..timed {
        let t = Instant::now();
        black_box(m.decide(black_box(&bodies[i % bodies.len()]))?);
        ns.push(t.elapsed().as_nanos() as u64);
    }
    ns.sort_unstable();
    let pct = |q: f64| ns[((ns.len() as f64 * q) as usize).min(ns.len() - 1)];
    let mean_len = bodies.iter().map(Vec::len).sum::<usize>() / bodies.len();
    let matched = bodies.iter().map(|b| m.extract(b).map(|x| x.matched())).sum::<Result<usize, _>>()? / bodies.len();
    println!(
        "{{\"features\":\"{tag}\",\"vocabulary\":{vocabulary},\"body_bytes\":{mean_len},\"matched_terms\":{matched},\"p50_ns\":{},\"p99_ns\":{},\"timed\":{timed}}}",
        pct(0.50),
        pct(0.99)
    );
    Ok(())
}
