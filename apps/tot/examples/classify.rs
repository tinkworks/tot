//! Classifies one candidate through the library API host scanners use (docs/classifier-api.md).
//!
//! ```bash
//! cargo run -q -p tot --example classify -- models/secret.json
//! ```

use tot_model::Limits;
use tot_model::classify::{CONTEXT_BYTES, Classifier, Context};

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "models/secret.json".to_owned());
    let bytes = std::fs::read(&path)?;
    let limits = Limits::default();
    let pin = tot_model::id_of(&bytes, &limits)?;
    let classifier = Classifier::load(&bytes, &pin, &limits)?;

    let input = b"api_key = \"AKIAexample00\"";
    let candidate = b"AKIAexample00";
    let start = 11;
    let context = Context::around(input, start..start + candidate.len(), "high-entropy", CONTEXT_BYTES);
    let decision = classifier.classify(candidate, &context)?;

    println!("model:      {} ({})", classifier.model_id(), classifier.model_version());
    println!("score:      {:.6}", decision.score);
    println!("confidence: {:.6}", decision.confidence);
    for term in &decision.explanation {
        if term.contribution != 0.0 {
            println!("  {}: {:+.6}", term.feature, term.contribution);
        }
    }
    Ok(())
}
