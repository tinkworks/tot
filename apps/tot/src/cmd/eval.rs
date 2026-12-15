//! `tot eval`: score every example of a dataset with a string model and report the metrics
//! (docs/evals.md).
//!
//! Each example's `input` is the candidate value; the reserved `meta` keys `name`, `prefix`,
//! `path` and `surrounding` are its context (docs/datasets.md), a missing key an empty one. The
//! model must read tot's string features (`tot_model::features::fits`); the report is
//! `tot_model::metrics`, deterministic to the bit.
//!
//! `--save` also writes the report file next to the model (`tot_model::metrics::file`) and reads
//! it back; `--accept` makes it the baseline too.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use tot_core::clock::Clock as _;
use tot_core::dataset;
use tot_model::Model as _;
use tot_model::features::{self, Candidate, Context, StringModel};
use tot_model::metrics::file::{self as report_file, BASELINE_FILE, FileError, REPORT_FILE, ReportFile};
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
    /// Also write the report file, `<model>.eval/report.json`, and read it back.
    #[arg(long, group = "record")]
    save: bool,
    /// Save, and accept the report as the baseline, `<model>.eval/baseline.json`.
    #[arg(long, group = "record")]
    accept: bool,
    /// The commit the report names [default: `git rev-parse HEAD` in the model's directory].
    #[arg(long, requires = "record")]
    commit: Option<String>,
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
    if a.save || a.accept {
        record(&a.model, &report, a.commit, a.accept)?;
    }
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

/// The date and commit a saved report names.
fn provenance(model: &Path, commit: Option<String>) -> anyhow::Result<(u64, Option<String>)> {
    // `SOURCE_DATE_EPOCH` (reproducible-builds.org) pins the date, so a saved report can be
    // reproduced byte for byte.
    let date = match std::env::var("SOURCE_DATE_EPOCH") {
        Ok(v) => v.trim().parse::<u64>().with_context(|| format!("SOURCE_DATE_EPOCH {v:?} is not whole seconds since 1970"))?,
        Err(_) => tot_core::clock::System.unix().as_secs(),
    };
    let commit = match commit {
        Some(c) if report_file::is_commit(&c) => Some(c),
        Some(c) => bail!("--commit {c:?} is not a full commit id (40 or 64 lowercase hex digits)"),
        None => head_commit(model),
    };
    Ok((date, commit))
}

/// The commit checked out where the model file is, if it is in a git repository.
#[expect(clippy::disallowed_methods, reason = "git is where the commit comes from; one call per saved report")]
fn head_commit(model: &Path) -> Option<String> {
    let dir = model.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["rev-parse", "--verify", "--quiet", "HEAD"])
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    let id = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    (out.status.success() && report_file::is_commit(&id)).then_some(id)
}

/// Reads and checks the report file at `path`.
fn read_report_file(path: &Path) -> anyhow::Result<ReportFile> {
    let file = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(report_file::MAX_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading {}", path.display()))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > report_file::MAX_FILE_BYTES {
        bail!("{}: larger than {} bytes", path.display(), report_file::MAX_FILE_BYTES);
    }
    ReportFile::parse(&bytes).with_context(|| format!("{}", path.display()))
}

/// Writes the report file next to the model and reads it back; with `accept`, writes it as the
/// baseline too. Without `accept`, a baseline for another model or dataset version is flagged:
/// the two can't be compared until a new baseline is accepted.
fn record(model: &Path, report: &Report, commit: Option<String>, accept: bool) -> anyhow::Result<()> {
    let dir = report_file::dir_for(model);
    if dir == model {
        bail!("model {}: its eval directory would be the model file itself; rename the model", model.display());
    }
    let (date, commit) = provenance(model, commit)?;
    let file = ReportFile::new(report.clone(), date, commit)?;
    let json = file.to_json();
    let report_path = dir.join(REPORT_FILE);
    let baseline_path = dir.join(BASELINE_FILE);
    let old = if baseline_path.exists() { Some(read_report_file(&baseline_path)) } else { None };
    if !accept && let Some(Err(e)) = &old {
        bail!("{e:#}; fix it, or replace it with --accept");
    }

    super::write_atomic(&report_path, json.as_bytes()).with_context(|| format!("writing {}", report_path.display()))?;
    let back = read_report_file(&report_path)?;
    if back != file {
        bail!("{}: read back a different report than was written", report_path.display());
    }
    eprintln!("wrote {}", report_path.display());

    let mismatch = |b: &ReportFile| match b.check_matches(&report.model, &report.dataset) {
        Err(FileError::Mismatch { which, found, .. }) => Some(format!("{which} {found}")),
        _ => None,
    };
    if accept {
        super::write_atomic(&baseline_path, json.as_bytes()).with_context(|| format!("writing {}", baseline_path.display()))?;
        eprintln!("accepted {}", baseline_path.display());
        match &old {
            Some(Ok(b)) => {
                if let Some(was) = mismatch(b) {
                    eprintln!("note: it replaces a baseline for {was}");
                }
            }
            Some(Err(e)) => eprintln!("note: it replaces an unreadable baseline ({e:#})"),
            None => {}
        }
    } else if let Some(Ok(b)) = &old
        && let Some(was) = mismatch(b)
    {
        eprintln!(
            "warning: the baseline {} is for {was}, not this report's; they can't be compared until one is accepted (--accept)",
            baseline_path.display()
        );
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
