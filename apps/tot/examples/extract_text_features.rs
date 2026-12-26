//! Prints what a text-model trainer reads for every example of a dataset, one JSON object per line,
//! from the same `tot_model::text` code that scores a text at run time (docs/features.md#text):
//!
//! ```bash
//! # 1. Every term of every text and its count: the trainer picks a vocabulary and computes IDFs.
//! #    Add a tag (`tot-text-features-v2+unicode-16.0`) for the terms of another version than 1.
//! cargo run -q -p tot --example extract_text_features -- terms <dataset> [<tag>] > terms.jsonl
//! # 2. With that vocabulary and IDFs in a model file (format 2, any weights): each text's TF-IDF
//! #    vector, which the trainer fits the weights on.
//! cargo run -q -p tot --example extract_text_features -- vectors <model.json> <dataset> > vectors.jsonl
//! ```
//!
//! A text that is not UTF-8 stops the run, naming the example: the model refuses it, so it cannot
//! be trained on. A vector with `matched` 0 is printed with no values; the model refuses to score
//! such a text, so a trainer drops it.

use std::path::PathBuf;

use anyhow::Context as _;
use tot_core::dataset::{Dataset, Limits, load};
use tot_model::text::{TAG, Version, fits, terms_of};
use tot_model::{Limits as ModelLimits, id_of, load as load_model};

fn dataset(dir: Option<&String>) -> anyhow::Result<Dataset> {
    let dir = dir.context("usage: extract_text_features terms <dataset> [<tag>] | vectors <model.json> <dataset>")?;
    Ok(load(&PathBuf::from(dir), None, &Limits::default())?)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("terms") => {
            let ds = dataset(args.get(1))?;
            let tag = args.get(2).map_or(TAG, String::as_str);
            let version = Version::from_tag(tag).with_context(|| format!("{tag:?} is not a version of the text features"))?;
            for ex in ds.examples() {
                let t =
                    terms_of(version, ex.input.as_deref().unwrap_or_default().as_bytes()).with_context(|| format!("example {}", ex.id))?;
                let row = serde_json::json!({
                    "id": ex.id, "label": ex.label, "dataset": ds.id(), "feature_tag": tag,
                    "truncated": t.truncated(), "terms": t.counts(),
                });
                println!("{}", serde_json::to_string(&row)?);
            }
        }
        Some("vectors") => {
            let path = args.get(1).context("usage: extract_text_features vectors <model.json> <dataset>")?;
            let bytes = std::fs::read(path).with_context(|| format!("reading {path}"))?;
            let pin = id_of(&bytes, &ModelLimits::default()).with_context(|| format!("model {path}"))?;
            let model = fits(load_model(&bytes, &pin, &ModelLimits::default())?).with_context(|| format!("model {path}"))?;
            let ds = dataset(args.get(2))?;
            for ex in ds.examples() {
                let x = model.extract(ex.input.as_deref().unwrap_or_default().as_bytes()).with_context(|| format!("example {}", ex.id))?;
                let values: Vec<(usize, f64)> = x.values().iter().copied().enumerate().filter(|(_, v)| *v != 0.0).collect();
                let row = serde_json::json!({
                    "id": ex.id, "label": ex.label, "dataset": ds.id(), "feature_tag": model.version().tag(),
                    "truncated": x.truncated(), "matched": x.matched(), "values": values,
                });
                println!("{}", serde_json::to_string(&row)?);
            }
        }
        _ => anyhow::bail!("usage: extract_text_features terms <dataset> [<tag>] | vectors <model.json> <dataset>"),
    }
    Ok(())
}
