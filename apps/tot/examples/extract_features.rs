//! Prints the string-feature vector of every example in a dataset, one JSON object per line:
//!
//! ```bash
//! cargo run -q -p tot --example extract_features -- datasets/secret-vs-not > features.jsonl
//! ```
//!
//! The offline training recipe (`docs/recipes/secret.md`) reads this file, so training sees exactly
//! the features `tot eval` computes with the same `features::extract`, `Context` keys and order.

use std::path::PathBuf;

use tot_core::dataset::{Limits, load};
use tot_model::features::{Context, extract};

fn context(meta: &std::collections::BTreeMap<String, String>) -> Context<'_> {
    let get = |key: &str| meta.get(key).map_or(&[][..], |v| v.as_bytes());
    Context::new().name(get("name")).prefix(get("prefix")).path(get("path")).surrounding(get("surrounding"))
}

fn main() -> anyhow::Result<()> {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "datasets/secret-vs-not".to_owned());
    let ds = load(&PathBuf::from(&dir), None, &Limits::default())?;
    for ex in ds.examples() {
        let features = extract(ex.input.as_deref().unwrap_or_default().as_bytes(), &context(&ex.meta));
        let named: Vec<serde_json::Value> =
            features.iter().map(|(name, value)| serde_json::json!({"name": name, "value": value})).collect();
        let row = serde_json::json!({
            "id": ex.id,
            "label": ex.label,
            "source": ex.meta.get("source"),
            "dataset": ds.id(),
            "feature_tag": tot_model::features::TAG,
            "features": named,
        });
        println!("{}", serde_json::to_string(&row)?);
    }
    Ok(())
}
