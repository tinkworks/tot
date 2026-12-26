//! Prints the string-feature vector of every example in a dataset, one JSON object per line:
//!
//! ```bash
//! cargo run -q -p tot --example extract_features -- datasets/secret-vs-not > features.jsonl
//! ```
//!
//! The offline training recipe (`docs/recipes/secret.md`) reads this file, so training sees exactly
//! the features `tot eval` computes with the same `features::extract`, `Context` keys and order.
//!
//! `--allow-real` also reads a dataset marked `synthetic: false`, as `tot eval --allow-real` does:
//! only from outside every git work tree and jj workspace (`tot_core::dataset::load_real`,
//! docs/datasets.md). A row holds the example's id, label and `meta.source`, the dataset id and the
//! feature values, never its `input` or context.
//!
//! `--features TAG` gives the features of an older version that a model may still read, such as
//! `tot-string-features-v2`.
//!
//! ```bash
//! cargo run -q -p tot --example extract_features -- --allow-real <dir outside the repository> > <file outside it>
//! ```

use std::path::PathBuf;

use anyhow::bail;
use tot_core::dataset::{Limits, load, load_real};
use tot_model::features::{Context, TAG, extract, names_of};

fn context(meta: &std::collections::BTreeMap<String, String>) -> Context<'_> {
    let get = |key: &str| meta.get(key).map_or(&[][..], |v| v.as_bytes());
    Context::new().name(get("name")).prefix(get("prefix")).path(get("path")).surrounding(get("surrounding"))
}

fn main() -> anyhow::Result<()> {
    let mut allow_real = false;
    let mut dirs = Vec::new();
    let mut tag = TAG.to_owned();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--allow-real" => allow_real = true,
            "--features" => tag = args.next().unwrap_or_default(),
            flag if flag.starts_with("--") => {
                bail!("unknown flag {flag}; usage: extract_features [--allow-real] [--features TAG] [DATASET]")
            }
            _ => dirs.push(arg),
        }
    }
    if dirs.len() > 1 {
        bail!("one dataset at a time; usage: extract_features [--allow-real] [--features TAG] [DATASET]");
    }
    let Some(names) = names_of(&tag) else {
        bail!("no version of the string features is called {tag:?}; usage: extract_features [--allow-real] [--features TAG] [DATASET]")
    };
    let dir = PathBuf::from(dirs.pop().unwrap_or_else(|| "datasets/secret-vs-not".to_owned()));
    let ds = if allow_real { load_real(&dir, None, &Limits::default())? } else { load(&dir, None, &Limits::default())? };
    for ex in ds.examples() {
        let features = extract(ex.input.as_deref().unwrap_or_default().as_bytes(), &context(&ex.meta));
        let named: Vec<serde_json::Value> =
            features.iter().take(names.len()).map(|(name, value)| serde_json::json!({"name": name, "value": value})).collect();
        let row = serde_json::json!({
            "id": ex.id,
            "label": ex.label,
            "source": ex.meta.get("source"),
            "dataset": ds.id(),
            "feature_tag": tag,
            "features": named,
        });
        println!("{}", serde_json::to_string(&row)?);
    }
    Ok(())
}
