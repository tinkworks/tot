//! `tot eval`: score every example of a dataset with a string, text or record model and report the
//! metrics (docs/evals.md).
//!
//! In a dataset of strings, each example's `input` is the candidate value; the reserved `meta`
//! keys `name`, `prefix`, `path` and `surrounding` are its context (docs/datasets.md), a missing key
//! an empty one, and the model must read tot's string features (`tot_model::features::fits`). A
//! model of tot's text features (`tot_model::text::fits`) reads the `input` as a text instead. In a
//! dataset of records (a manifest with a `schema`), each example's `record` is scored, and the
//! model must have been trained on that schema and version (`tot_model::record::fits`). The report
//! is `tot_model::metrics`, deterministic to the bit.
//!
//! `--save` also writes the report file in the model's eval directory
//! (`tot_model::metrics::file`) and reads it back; `--accept` makes it the baseline too. Runs on one
//! model take turns: the directory is locked while they write.
//!
//! `--min-recall` and `--max-fp-rate` are targets: the report is printed all the same, then the run
//! fails when one is missed, and `--accept` leaves the baseline as it was.

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use tot_core::clock::Clock as _;
use tot_core::dataset;
use tot_model::Model as _;
use tot_model::features::{self, Candidate, Context, StringModel};
use tot_model::metrics::file::{self as report_file, BASELINE_FILE, FileError, REPORT_FILE, ReportFile};
use tot_model::metrics::{self, Config, Costs, Metrics, Report, Row};
use tot_model::record::{Record, RecordModel, Schema};
use tot_model::text::{self, TextModel};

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
    /// The model file (tot's model format); it must read tot's string or text features, or the
    /// dataset's record schema.
    model: PathBuf,
    /// The dataset: its directory, or the `manifest.json` in it.
    dataset: PathBuf,
    /// The label that counts as positive; every other label is negative.
    #[arg(long)]
    positive: String,
    /// The decision threshold on the margin scale [default: the model's `margin_threshold`].
    #[arg(long, allow_hyphen_values = true, value_parser = finite)]
    threshold: Option<f64>,
    /// What one false positive costs (with `--fn-cost`, in any one unit).
    #[arg(long, requires = "fn_cost", allow_hyphen_values = true, value_parser = finite)]
    fp_cost: Option<f64>,
    /// What one false negative costs (with `--fp-cost`, in the same unit).
    #[arg(long, requires = "fp_cost", allow_hyphen_values = true, value_parser = finite)]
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
    /// Also write the report file, `<model file name>.eval/report.json`, and read it back.
    #[arg(long, group = "record")]
    save: bool,
    /// Save, and accept the report as the baseline, `<model file name>.eval/baseline.json`. A
    /// person's decision, made where the baseline is reviewed: CI never runs it. A report that
    /// misses `--min-recall` or `--max-fp-rate` is saved, not accepted.
    #[arg(long, group = "record")]
    accept: bool,
    /// The commit the report names [default: `git rev-parse HEAD` in the model's directory].
    #[arg(long, requires = "record")]
    commit: Option<String>,
    #[command(flatten)]
    log: super::runs::LogArgs,
    /// Also read a dataset marked `synthetic: false`, if its real directory is outside every git
    /// work tree and jj workspace and, on Unix, its files have no other hard link. Such a report
    /// can't be saved, nor sliced by a context key.
    #[arg(long)]
    allow_real: bool,
    /// Fail, after the report, when the recall at the threshold is below this share (0 to 1).
    #[arg(long, value_name = "SHARE", allow_hyphen_values = true, value_parser = share)]
    min_recall: Option<f64>,
    /// Fail, after the report, when the false-positive rate at the threshold is above this share
    /// (0 to 1).
    #[arg(long, value_name = "SHARE", allow_hyphen_values = true, value_parser = share)]
    max_fp_rate: Option<f64>,
}

/// A number for clap that is not `inf`, `-inf` or `NaN`: JSON has no such number, so a report made
/// with one could not be written.
fn finite(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("{s:?} is not a number"))?;
    if v.is_finite() { Ok(v) } else { Err(format!("{s:?} is not a finite number (inf, -inf and NaN are refused)")) }
}

/// A share for clap: a number from 0 to 1.
fn share(s: &str) -> Result<f64, String> {
    let v = finite(s)?;
    if (0.0..=1.0).contains(&v) { Ok(v) } else { Err(format!("{s:?} is not a share from 0 to 1")) }
}

/// What the report misses of the targets, one line each. A rate that is undefined, as no example
/// has the label it counts, misses its target: nothing was measured.
fn missed(all: &Metrics, min_recall: Option<f64>, max_fp_rate: Option<f64>) -> Vec<String> {
    let c = &all.confusion;
    let mut lines = Vec::new();
    if let Some(min) = min_recall
        && !all.recall.is_some_and(|r| r >= min)
    {
        lines.push(format!("recall: {} of {} positives found, --min-recall {min}", c.true_positives, all.positives));
    }
    if let Some(max) = max_fp_rate
        && !all.false_positive_rate().is_some_and(|r| r <= max)
    {
        lines.push(format!("false-positive rate: {} of {} negatives flagged, --max-fp-rate {max}", c.false_positives, all.negatives));
    }
    lines
}

pub(crate) fn run(a: Args) -> anyhow::Result<()> {
    // A negative cost parses (the flags take hyphen values so that `-1` reaches this message
    // instead of clap's "unexpected argument '-1'"), and is refused here, before any work.
    if let (Some(fp), Some(fn_)) = (a.fp_cost, a.fn_cost)
        && (fp < 0.0 || fn_ < 0.0)
    {
        bail!("--fp-cost and --fn-cost must be 0 or more, got --fp-cost {fp} and --fn-cost {fn_}");
    }
    a.log.check()?;
    let ds = load_dataset(&a.dataset, a.allow_real)?;
    if !ds.manifest().provenance.synthetic {
        refuse_for_real(&a)?;
    }
    let model = load_model(&a.model, ds.manifest().schema.as_ref())?;
    let threshold = a.threshold.unwrap_or_else(|| model.model().margin_threshold());
    let mut config = Config::new(model.model().id().as_str(), ds.id(), a.positive, threshold).with_slices(a.slices);
    if let (Some(fp), Some(fn_)) = (a.fp_cost, a.fn_cost) {
        config = config.with_costs(Costs::new(fp, fn_));
    }
    let report = evaluate(&model, &ds, &config)?;
    let missed = missed(&report.all, a.min_recall, a.max_fp_rate);
    // A commit that is named says nothing of the working tree, as in `provenance`.
    let code = match &a.commit {
        Some(commit) => Some(runz::Code { revision: commit.clone(), dirty: None }),
        None => super::runs::code(&a.model),
    };
    if a.save || a.accept {
        record(&a.model, &report, a.commit, a.accept, missed.is_empty())?;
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
    // After the report: a log that can't be written to must not cost it.
    a.log.add("tot eval", |run| {
        run.dataset = Some(ds.id().to_owned());
        run.model = Some(model.model().id().as_str().to_owned());
        run.code = code;
        run.params.insert("positive".to_owned(), super::runs::text(&config.positive));
        run.params.insert("threshold".to_owned(), runz::Value::Number(threshold));
        run.metrics.extend(super::runs::metrics(&report.all));
    })?;
    if !missed.is_empty() {
        bail!("target missed: {}", missed.join("; "));
    }
    Ok(())
}

/// Refuses to slice a dataset that is not synthetic by a context key.
pub(crate) fn refuse_context_slices(slices: &[String]) -> anyhow::Result<()> {
    if let Some(key) = slices.iter().find(|s| CONTEXT_KEYS.contains(&s.as_str())) {
        bail!("--slice {key}: a context key's values are the examples' text, which is not printed for a dataset that is not synthetic");
    }
    Ok(())
}

/// What `--allow-real` doesn't allow with a dataset that is not synthetic: a context key's values
/// are an example's text, and a saved report, written next to the model, would name data from
/// outside the repository in a file inside one.
fn refuse_for_real(a: &Args) -> anyhow::Result<()> {
    refuse_context_slices(&a.slices)?;
    if a.save || a.accept {
        bail!("--save and --accept are refused for a dataset that is not synthetic: write the report with --out, outside the repository");
    }
    Ok(())
}

/// The date, commit and dirty flag a saved report names.
fn provenance(model: &Path, commit: Option<String>) -> anyhow::Result<(u64, Option<String>, Option<bool>)> {
    // `SOURCE_DATE_EPOCH` (reproducible-builds.org) pins the date, so a saved report can be
    // reproduced byte for byte.
    let date = match std::env::var("SOURCE_DATE_EPOCH") {
        Ok(v) => v.trim().parse::<u64>().with_context(|| format!("SOURCE_DATE_EPOCH {v:?} is not whole seconds since 1970"))?,
        Err(_) => tot_core::clock::System.unix().as_secs(),
    };
    let (commit, dirty) = match commit {
        // A commit that is named is not `HEAD`: git's view of the working tree says nothing of it.
        Some(c) if report_file::is_commit(&c) => (Some(c), None),
        Some(c) => bail!("--commit {c:?} is not a full commit id (40 or 64 lowercase hex digits)"),
        // A symlinked model is judged where it really is: its own repository, its own changes.
        None => match std::fs::canonicalize(model).ok().and_then(|real| Some((head_commit(&real)?, real))) {
            Some((c, real)) => (Some(c), is_dirty(&real)),
            None => (None, None),
        },
    };
    Ok((date, commit, dirty))
}

/// The variables with which a caller points git at a repository (git sets them itself for a hook
/// or `rebase --exec`), or changes which one is found or how its objects and config are read. None
/// of them may decide where the model's commit comes from.
const GIT_REPO_VARS: &[&str] = &[
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CEILING_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_DIR",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM",
    "GIT_INDEX_FILE",
    "GIT_NAMESPACE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_QUARANTINE_PATH",
    "GIT_WORK_TREE",
];

/// `git -C dir`, with the repository found from `dir` alone, no error output, and no index
/// refresh written back.
#[expect(clippy::disallowed_methods, reason = "git is where the commit comes from; a few calls per saved report")]
fn git_in(dir: &Path) -> std::process::Command {
    let mut git = std::process::Command::new("git");
    git.arg("-C").arg(dir).stderr(std::process::Stdio::null());
    for var in GIT_REPO_VARS {
        git.env_remove(var);
    }
    // A file name is a file name, not a pathspec (`:(top)x`); and `status` takes no lock to refresh.
    git.env("GIT_OPTIONAL_LOCKS", "0").env("GIT_LITERAL_PATHSPECS", "1");
    git
}

/// The directory a model file is in, as git is told to start from it.
fn model_dir(model: &Path) -> &Path {
    model.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// The commit checked out where the model file is, if it is in a git repository.
pub(crate) fn head_commit(model: &Path) -> Option<String> {
    let out = git_in(model_dir(model)).args(["rev-parse", "--verify", "--quiet", "HEAD"]).output().ok()?;
    let id = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    (out.status.success() && report_file::is_commit(&id)).then_some(id)
}

/// Whether the model file differs from `HEAD` (changed, staged, not tracked, or ignored and so never
/// committed): `git status --porcelain --ignored` limited to that file. `None` when git can't say.
pub(crate) fn is_dirty(model: &Path) -> Option<bool> {
    let name = model.file_name()?;
    let out =
        git_in(model_dir(model)).args(["status", "--porcelain", "--untracked-files=all", "--ignored", "--"]).arg(name).output().ok()?;
    out.status.success().then_some(!out.stdout.is_empty())
}

/// Reads and checks the report file at `path`.
pub(crate) fn read_report_file(path: &Path) -> anyhow::Result<ReportFile> {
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

/// The lock on an eval directory, held while a run writes there; released when dropped, and by the
/// system if the process dies, so none is left stale.
struct DirLock {
    /// Held, never read: closing it releases the lock.
    _file: std::fs::File,
}

/// The file in the eval directory that is locked. It stays, empty.
const LOCK_FILE: &str = ".lock";

impl DirLock {
    /// Creates `dir` if need be and waits for the lock on it: advisory, so it holds against other
    /// `tot` runs, not against other programs.
    fn acquire(dir: &Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(dir.join(LOCK_FILE))?;
        // Not append-only: Windows refuses `File::lock` on a file opened for appending.
        file.lock()?;
        Ok(Self { _file: file })
    }
}

/// What a baseline's mismatches say, one field each: `dataset sha256:… (this report: sha256:…)`.
fn describe(errors: &[FileError]) -> String {
    let parts: Vec<String> = errors
        .iter()
        .map(|e| match e {
            FileError::Mismatch { which, found, expected } => format!("{which} {found} (this report: {expected})"),
            other => other.to_string(),
        })
        .collect();
    parts.join("; ")
}

/// Writes the report file in the model's eval directory and reads it back; with `accept`, writes
/// it as the baseline too. Without `accept`, a baseline made with another model, dataset version or
/// configuration is flagged: the two can't be compared until a new baseline is accepted. Unless
/// `targets_met`, `accept` writes the report and leaves the baseline, whatever it holds. Nothing is
/// written for a report that [`ReportFile::new`] refuses; the directory is locked from the first
/// read to the last write, so runs on one model take turns.
fn record(model: &Path, report: &Report, commit: Option<String>, accept: bool, targets_met: bool) -> anyhow::Result<()> {
    let dir = report_file::dir_for(model);
    let (date, commit, dirty) = provenance(model, commit)?;
    let file = ReportFile::new(report.clone(), date, commit, dirty)?;
    let json = file.to_json();
    let report_path = dir.join(REPORT_FILE);
    let baseline_path = dir.join(BASELINE_FILE);
    let _lock = DirLock::acquire(&dir).with_context(|| format!("locking {}", dir.display()))?;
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

    if accept && !targets_met {
        eprintln!("not accepted: the report misses a target; the baseline is left as it was");
        return Ok(());
    }

    let mismatch = |b: &ReportFile| b.check_matches(report).err().map(|e| describe(&e));
    if accept {
        super::write_atomic(&baseline_path, json.as_bytes()).with_context(|| format!("writing {}", baseline_path.display()))?;
        eprintln!("accepted {}", baseline_path.display());
        match &old {
            Some(Ok(b)) => {
                if let Some(was) = mismatch(b) {
                    eprintln!("note: it replaces a baseline that differs in {was}");
                }
            }
            Some(Err(e)) => eprintln!("note: it replaces an unreadable baseline ({e:#})"),
            None => {}
        }
    } else if let Some(Ok(b)) = &old
        && let Some(was) = mismatch(b)
    {
        eprintln!(
            "warning: the baseline {} differs from this report in {was}; they can't be compared until one is accepted (--accept)",
            baseline_path.display()
        );
    }
    Ok(())
}

/// A model checked against what a dataset holds: tot's string or text features, or the dataset's
/// record schema.
pub(crate) enum Fitted {
    String(StringModel),
    Text(TextModel),
    Record(RecordModel),
}

impl Fitted {
    /// The model inside.
    pub(crate) fn model(&self) -> &tot_model::LoadedModel {
        match self {
            Fitted::String(m) => m.model(),
            Fitted::Text(m) => m.model(),
            Fitted::Record(m) => m.model(),
        }
    }

    /// The decision on `input`, with the context keys of `meta` for a string model, or on `record` for a
    /// record model.
    pub(crate) fn decide(
        &self,
        input: &str,
        meta: &BTreeMap<String, String>,
        record: Option<&Record>,
    ) -> Result<tot_model::Decision, tot_model::EvalError> {
        match self {
            Fitted::String(m) => m.decide(&Candidate::new(input.as_bytes(), &context(meta))),
            Fitted::Text(m) => m.decide(input.as_bytes()),
            Fitted::Record(m) => m.decide(record.unwrap_or(&Record::new())),
        }
    }

    /// The margin for one example: its `input`, with its context for a string model, or its
    /// `record`. A text that a text model refuses is an error: it has no margin to report.
    pub(crate) fn margin(&self, ex: &dataset::Example) -> anyhow::Result<f64> {
        Ok(self.decide(ex.input.as_deref().unwrap_or_default(), &ex.meta, ex.record.as_ref())?.margin())
    }
}

/// Reads `path` (at most one byte past the format's size limit), pins it to its own id and checks
/// what it reads: records of `schema` if there is one, or else tot's string features, or its text
/// features if the model's `meta` names them.
pub(crate) fn load_model(path: &Path, schema: Option<&Schema>) -> anyhow::Result<Fitted> {
    let limits = tot_model::Limits::default();
    let file = std::fs::File::open(path).with_context(|| format!("model {}", path.display()))?;
    let cap = u64::try_from(limits.max_bytes).unwrap_or(u64::MAX).saturating_add(1);
    let mut bytes = Vec::new();
    file.take(cap).read_to_end(&mut bytes).with_context(|| format!("model {}", path.display()))?;
    model_from(&bytes, &format!("model {}", path.display()), schema)
}

/// The model in `bytes`, called `name` in errors, pinned and checked as [`load_model`] does.
pub(crate) fn model_from(bytes: &[u8], name: &str, schema: Option<&Schema>) -> anyhow::Result<Fitted> {
    let limits = tot_model::Limits::default();
    let id = tot_model::id_of(bytes, &limits).with_context(|| name.to_owned())?;
    let loaded = tot_model::load(bytes, &id, &limits).with_context(|| name.to_owned())?;
    match schema {
        None if loaded.meta().get(text::META_KEY).is_some_and(|t| text::Version::from_tag(t).is_some()) => {
            text::fits(loaded).map(Fitted::Text).with_context(|| format!("{name} does not read tot's text features"))
        }
        None => features::fits(loaded)
            .map(Fitted::String)
            .with_context(|| format!("{name} does not read tot's string features ({})", features::TAG)),
        Some(schema) => tot_model::record::fits(loaded, schema)
            .map(Fitted::Record)
            .with_context(|| format!("{name} does not read the dataset's records ({})", schema.tag())),
    }
}

/// Loads the dataset in `path`, a directory or the `manifest.json` in one. With `allow_real`, one
/// marked `synthetic: false` is read too, if it is outside every repository
/// (`dataset::load_real`).
pub(crate) fn load_dataset(path: &Path, allow_real: bool) -> anyhow::Result<dataset::Dataset> {
    let dir = if path.is_dir() {
        path
    } else if path.file_name().is_some_and(|n| n.eq_ignore_ascii_case(dataset::MANIFEST_FILE)) {
        path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
    } else {
        bail!("dataset {}: not a dataset directory or its {}", path.display(), dataset::MANIFEST_FILE);
    };
    let limits = dataset::Limits::default();
    let ds = if allow_real { dataset::load_real(dir, None, &limits) } else { dataset::load(dir, None, &limits) };
    ds.with_context(|| format!("dataset {}", path.display()))
}

/// The candidate's context from an example's `meta`: each reserved key, empty when missing.
pub(crate) fn context(meta: &BTreeMap<String, String>) -> Context<'_> {
    let get = |key: &str| meta.get(key).map_or(&[][..], |v| v.as_bytes());
    Context::new().name(get(CONTEXT_KEYS[0])).prefix(get(CONTEXT_KEYS[1])).path(get(CONTEXT_KEYS[2])).surrounding(get(CONTEXT_KEYS[3]))
}

/// What an error calls the example on `line`: its id or, in a dataset that is not synthetic, its line,
/// as an id there may hold what the example does.
pub(crate) fn name_of(ds: &dataset::Dataset, line: usize, ex: &dataset::Example) -> String {
    if ds.manifest().provenance.synthetic { format!("example {:?}", ex.id) } else { format!("dataset line {line}") }
}

/// Scores every example and reports the metrics. Refuses a positive label the dataset does not
/// have. An example that can't be scored is named ([`name_of`]).
pub(crate) fn evaluate(model: &Fitted, ds: &dataset::Dataset, config: &Config) -> anyhow::Result<Report> {
    let labels = &ds.manifest().labels;
    if !labels.contains(&config.positive) {
        bail!("--positive {:?} is not one of the dataset's labels: {}", config.positive, labels.join(", "));
    }
    let mut margins = Vec::with_capacity(ds.examples().len());
    // An example's line is its position: a loaded dataset has one example per line, none blank.
    for (line, ex) in (1_usize..).zip(ds.examples()) {
        margins.push(model.margin(ex).with_context(|| name_of(ds, line, ex))?);
    }
    let rows: Vec<Row<'_>> = ds.examples().iter().zip(&margins).map(|(ex, m)| Row::new(*m, &ex.label, &ex.meta)).collect();
    Ok(metrics::report(&rows, config)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_that_are_not_finite_are_refused() {
        assert_eq!(finite("1.5"), Ok(1.5));
        assert_eq!(finite("-2"), Ok(-2.0));
        assert_eq!(finite("1e308"), Ok(1e308));
        for bad in ["inf", "-inf", "NaN", "nan", "infinity", "1e999"] {
            assert!(finite(bad).is_err_and(|e| e.contains("finite")), "{bad}");
        }
        assert!(finite("x").is_err_and(|e| e.contains("not a number")));
    }

    #[test]
    fn a_share_is_from_0_to_1() {
        assert_eq!(share("0"), Ok(0.0));
        assert_eq!(share("1"), Ok(1.0));
        for bad in ["-0.1", "1.01", "99", "NaN", "x"] {
            assert!(share(bad).is_err(), "{bad}");
        }
    }

    /// The lock on an eval directory is exclusive while held, and free again once dropped.
    #[test]
    fn the_eval_directory_lock_excludes_until_dropped() {
        let tmp = tot_testkit::Scratch::new("eval-dir-lock");
        let dir = tmp.join("m.eval");
        let held = DirLock::acquire(&dir).expect("lock");
        let other = std::fs::OpenOptions::new().read(true).write(true).open(dir.join(LOCK_FILE)).expect("open");
        assert!(matches!(other.try_lock(), Err(std::fs::TryLockError::WouldBlock)), "held");
        drop(held);
        assert!(other.try_lock().is_ok(), "released on drop");
    }

    #[test]
    fn context_reads_the_reserved_keys_and_leaves_the_rest_empty() {
        let meta: BTreeMap<String, String> =
            [("name", "api_key"), ("path", ".env"), ("source", "code")].into_iter().map(|(k, v)| (k.to_owned(), v.to_owned())).collect();
        let ctx = context(&meta);
        assert_eq!(ctx, Context::new().name(b"api_key").path(b".env"));
        assert_eq!(context(&BTreeMap::new()), Context::new());
    }
}
