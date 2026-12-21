//! Benchmarks a shipped string model on a dataset: warm per-decision latency and throughput, or
//! `--cold` for model load and one decision (for process cold start, measured by the driver).
//!
//! ```bash
//! cargo build --release --locked -p tot --example bench_secret
//! target/release/examples/bench_secret models/secret.json datasets/secret-vs-not
//! target/release/examples/bench_secret models/secret.json --cold
//! ```
//!
//! The reported per-decision path is `StringModel::decide` on a prepared `Candidate` (feature
//! extraction plus the linear model decision); `bench/secret/run.py` drives rounds, peak RSS and
//! cold-start wall time for `docs/benchmarks.md`.

#![expect(clippy::disallowed_methods, reason = "a benchmark: wall time is what it measures")]
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a benchmark timing: bounded counts and nanos fit the target types"
)]

use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Context as _;
use tot_core::dataset::{Limits, load as load_dataset};
use tot_model::classify::{Classifier, Context as ClassifyContext};
use tot_model::features::{self, Candidate, Context, StringModel};
use tot_model::{Limits as ModelLimits, Model as _, id_of, load as load_model};

fn context(meta: &BTreeMap<String, String>) -> Context<'_> {
    let get = |key: &str| meta.get(key).map_or(&[][..], |v| v.as_bytes());
    Context::new().name(get("name")).prefix(get("prefix")).path(get("path")).surrounding(get("surrounding"))
}

fn load_string_model(path: &Path) -> anyhow::Result<StringModel> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let limits = ModelLimits::default();
    let id = id_of(&bytes, &limits).with_context(|| format!("model {}", path.display()))?;
    let loaded = load_model(&bytes, &id, &limits).with_context(|| format!("model {}", path.display()))?;
    features::fits(loaded).with_context(|| format!("model {} does not read the string features", path.display()))
}

fn bench_classify(model_path: &str, dataset_path: &str, start: Instant) -> anyhow::Result<()> {
    let bytes = std::fs::read(Path::new(model_path)).with_context(|| format!("reading {model_path}"))?;
    let limits = ModelLimits::default();
    let pin = id_of(&bytes, &limits).with_context(|| format!("model {model_path}"))?;
    let classifier = Classifier::load(&bytes, &pin, &limits).with_context(|| format!("model {model_path}"))?;
    let ds = load_dataset(Path::new(dataset_path), None, &Limits::default()).with_context(|| format!("dataset {dataset_path}"))?;
    let cases: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = ds
        .examples()
        .iter()
        .map(|ex| {
            let before = ex.meta.get("prefix").map_or_else(Vec::new, |v| v.as_bytes().to_vec());
            let after = ex.meta.get("surrounding").map_or_else(Vec::new, |v| v.as_bytes().to_vec());
            (ex.input.as_deref().unwrap_or_default().as_bytes().to_vec(), before, after)
        })
        .collect();
    anyhow::ensure!(!cases.is_empty(), "dataset has no examples");
    let load_us = start.elapsed().as_micros();
    let classify_one = |i: usize| -> anyhow::Result<()> {
        let (candidate, before, after) = &cases[i % cases.len()];
        let ctx = ClassifyContext { before, after, kind: "high-entropy", truncated_before: false, truncated_after: false };
        black_box(classifier.classify(black_box(candidate), black_box(&ctx))?);
        Ok(())
    };
    let warm = Instant::now();
    let mut i = 0_usize;
    while warm.elapsed() < Duration::from_millis(300) || i < cases.len() {
        classify_one(i)?;
        i = i.saturating_add(1);
    }
    let rate = i as f64 / warm.elapsed().as_secs_f64();
    let timed = ((rate * 2.0) as usize).clamp(5_000, 200_000);
    let mut ns = Vec::with_capacity(timed);
    for i in 0..timed {
        let t = Instant::now();
        classify_one(i)?;
        ns.push(t.elapsed().as_nanos() as u64);
    }
    ns.sort_unstable();
    let pct = |q: f64| ns[((ns.len() as f64 * q) as usize).min(ns.len().saturating_sub(1))];
    let t = Instant::now();
    for i in 0..timed {
        classify_one(i)?;
    }
    let per_sec = timed as f64 / t.elapsed().as_secs_f64();
    println!(
        "{{\"mode\":\"classify\",\"load_us\":{load_us},\"p50_ns\":{},\"p99_ns\":{},\"per_sec\":{per_sec:.0},\"timed\":{timed},\"examples\":{}}}",
        pct(0.50),
        pct(0.99),
        cases.len()
    );
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model_path = args.first().map_or("models/secret.json", String::as_str);
    let cold = args.iter().any(|a| a == "--cold");
    let classify_mode = args.iter().any(|a| a == "--classify");
    let start = Instant::now();
    if classify_mode {
        let dataset_path = args.get(1).map_or("datasets/secret-vs-not", String::as_str);
        return bench_classify(model_path, dataset_path, start);
    }
    let model = load_string_model(Path::new(model_path))?;
    if cold {
        let candidate = Candidate::new(b"ZZZZ-example-key", &Context::new().name(b"api_key"));
        let t = Instant::now();
        let decision = model.decide(black_box(&candidate))?;
        let decide_ns = t.elapsed().as_nanos() as u64;
        println!(
            "{{\"mode\":\"cold\",\"load_us\":{},\"decide_ns\":{decide_ns},\"positive\":{},\"margin\":{:.17e}}}",
            start.elapsed().as_micros(),
            decision.positive(),
            decision.margin()
        );
        return Ok(());
    }
    let dataset_path = args.get(1).map_or("datasets/secret-vs-not", String::as_str);
    let ds = load_dataset(Path::new(dataset_path), None, &Limits::default()).with_context(|| format!("dataset {dataset_path}"))?;
    let candidates: Vec<Candidate> =
        ds.examples().iter().map(|ex| Candidate::new(ex.input.as_deref().unwrap_or_default().as_bytes(), &context(&ex.meta))).collect();
    anyhow::ensure!(!candidates.is_empty(), "dataset has no examples");
    let load_us = start.elapsed().as_micros();

    let warm = Instant::now();
    let mut i = 0_usize;
    while warm.elapsed() < Duration::from_millis(300) || i < candidates.len() {
        black_box(model.decide(black_box(&candidates[i % candidates.len()]))?);
        i = i.saturating_add(1);
    }
    let rate = i as f64 / warm.elapsed().as_secs_f64();
    let timed = ((rate * 2.0) as usize).clamp(5_000, 200_000);

    let mut ns = Vec::with_capacity(timed);
    for i in 0..timed {
        let candidate = &candidates[i % candidates.len()];
        let t = Instant::now();
        black_box(model.decide(black_box(candidate))?);
        ns.push(t.elapsed().as_nanos() as u64);
    }
    ns.sort_unstable();
    let pct = |q: f64| ns[((ns.len() as f64 * q) as usize).min(ns.len().saturating_sub(1))];
    let t = Instant::now();
    for i in 0..timed {
        black_box(model.decide(black_box(&candidates[i % candidates.len()]))?);
    }
    let per_sec = timed as f64 / t.elapsed().as_secs_f64();
    println!(
        "{{\"mode\":\"warm\",\"load_us\":{load_us},\"p50_ns\":{},\"p99_ns\":{},\"per_sec\":{per_sec:.0},\"timed\":{timed},\"examples\":{}}}",
        pct(0.50),
        pct(0.99),
        candidates.len()
    );
    Ok(())
}
