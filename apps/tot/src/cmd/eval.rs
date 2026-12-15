//! `tot eval`: score every example of a dataset with a string model and report the metrics
//! (docs/evals.md).
//!
//! Each example's `input` is the candidate value; the reserved `meta` keys `name`, `prefix`,
//! `path` and `surrounding` are its context (docs/datasets.md), a missing key an empty one. The
//! model must read tot's string features (`tot_model::features::fits`); the report is
//! `tot_model::metrics`, deterministic to the bit.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use tot_core::dataset;
use tot_model::Model as _;
use tot_model::features::{self, Candidate, Context, StringModel};
use tot_model::metrics::{self, Config, Costs, Report, Row};

/// The `meta` keys read as the candidate's context, in `Context` field order.
pub(crate) const CONTEXT_KEYS: &[&str] = &["name", "prefix", "path", "surrounding"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum Format {
    /// The metrics for a reader, without the curve points.
    Text,
    /// The versioned report, curve points included.
    Json,
}

#[derive(clap::Args)]
pub(crate) struct Args {
    /// The model file (tot's model format); it must read tot's string features.
    model: PathBuf,
    /// The dataset: its directory, or the `manifest.json` in it.
    dataset: PathBuf,
    /// The label that counts as positive; every other label is negative.
    #[arg(long)]
    positive: String,
    /// The decision threshold on the margin scale [default: the model's `margin_threshold`].
    #[arg(long, allow_hyphen_values = true)]
    threshold: Option<f64>,
    /// What one false positive costs (with `--fn-cost`, in any one unit).
    #[arg(long, requires = "fn_cost")]
    fp_cost: Option<f64>,
    /// What one false negative costs (with `--fp-cost`, in the same unit).
    #[arg(long, requires = "fp_cost")]
    fn_cost: Option<f64>,
    /// Also report per value of this `meta` column (repeatable; context keys work too).
    #[arg(long = "slice", value_name = "COLUMN")]
    slices: Vec<String>,
    /// Output format.
    #[arg(long, value_enum, default_value = "text")]
    format: Format,
    /// Write the report here instead of to stdout.
    #[arg(long)]
    out: Option<PathBuf>,
}

pub(crate) fn run(a: Args) -> anyhow::Result<()> {
    let model = load_model(&a.model)?;
    let ds = load_dataset(&a.dataset)?;
    let threshold = a.threshold.unwrap_or_else(|| model.model().margin_threshold());
    let mut config = Config::new(model.model().id().as_str(), ds.id(), a.positive, threshold).with_slices(a.slices);
    if let (Some(fp), Some(fn_)) = (a.fp_cost, a.fn_cost) {
        config = config.with_costs(Costs::new(fp, fn_));
    }
    let report = evaluate(&model, &ds, &config)?;
    let body = match a.format {
        Format::Text => report.to_text(),
        Format::Json => report.to_json(),
    };
    match a.out {
        Some(path) => {
            super::write_atomic(&path, body.as_bytes()).with_context(|| format!("writing {}", path.display()))?;
            println!("wrote {}", path.display());
        }
        None => print!("{body}"),
    }
    Ok(())
}

/// Reads `path` (at most one byte past the format's size limit), pins it to its own id and checks
/// that it reads tot's string features.
fn load_model(path: &Path) -> anyhow::Result<StringModel> {
    let limits = tot_model::Limits::default();
    let file = std::fs::File::open(path).with_context(|| format!("model {}", path.display()))?;
    let cap = u64::try_from(limits.max_bytes).unwrap_or(u64::MAX).saturating_add(1);
    let mut bytes = Vec::new();
    file.take(cap).read_to_end(&mut bytes).with_context(|| format!("model {}", path.display()))?;
    let id = tot_model::id_of(&bytes, &limits).with_context(|| format!("model {}", path.display()))?;
    let loaded = tot_model::load(&bytes, &id, &limits).with_context(|| format!("model {}", path.display()))?;
    features::fits(loaded).with_context(|| format!("model {} does not read tot's string features ({})", path.display(), features::TAG))
}

/// Loads the dataset in `path`, a directory or the `manifest.json` in one.
fn load_dataset(path: &Path) -> anyhow::Result<dataset::Dataset> {
    let dir = if path.is_dir() {
        path
    } else if path.file_name().is_some_and(|n| n.eq_ignore_ascii_case(dataset::MANIFEST_FILE)) {
        path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
    } else {
        bail!("dataset {}: not a dataset directory or its {}", path.display(), dataset::MANIFEST_FILE);
    };
    dataset::load(dir, None, &dataset::Limits::default()).with_context(|| format!("dataset {}", path.display()))
}

/// The candidate's context from an example's `meta`: each reserved key, empty when missing.
fn context(meta: &BTreeMap<String, String>) -> Context<'_> {
    let get = |key: &str| meta.get(key).map_or(&[][..], |v| v.as_bytes());
    Context::new().name(get(CONTEXT_KEYS[0])).prefix(get(CONTEXT_KEYS[1])).path(get(CONTEXT_KEYS[2])).surrounding(get(CONTEXT_KEYS[3]))
}

/// Scores every example and reports the metrics. Refuses a positive label the dataset does not
/// have.
fn evaluate(model: &StringModel, ds: &dataset::Dataset, config: &Config) -> anyhow::Result<Report> {
    let labels = &ds.manifest().labels;
    if !labels.contains(&config.positive) {
        bail!("--positive {:?} is not one of the dataset's labels: {}", config.positive, labels.join(", "));
    }
    let mut margins = Vec::with_capacity(ds.examples().len());
    for ex in ds.examples() {
        let candidate = Candidate::new(ex.input.as_bytes(), &context(&ex.meta));
        let decision = model.decide(&candidate).with_context(|| format!("example {:?}", ex.id))?;
        margins.push(decision.margin());
    }
    let rows: Vec<Row<'_>> = ds.examples().iter().zip(&margins).map(|(ex, m)| Row::new(*m, &ex.label, &ex.meta)).collect();
    Ok(metrics::report(&rows, config)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_reads_the_reserved_keys_and_leaves_the_rest_empty() {
        let meta: BTreeMap<String, String> =
            [("name", "api_key"), ("path", ".env"), ("source", "code")].into_iter().map(|(k, v)| (k.to_owned(), v.to_owned())).collect();
        let ctx = context(&meta);
        assert_eq!(ctx, Context::new().name(b"api_key").path(b".env"));
        assert_eq!(context(&BTreeMap::new()), Context::new());
    }
}
