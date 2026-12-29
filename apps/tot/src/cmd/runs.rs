//! The log of runs (docs/runs.md): what `tot train` and `tot eval` add to it, and `tot runs`, which
//! lists them and compares two. The log's format and tables are `runz`'s.
//!
//! A run holds ids, names, settings and metrics, never a path or a word of a dataset: a log may be
//! shown.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, ensure};
use runz::{Code, Run, Value};
use tot_core::clock::Clock as _;
use tot_model::metrics::Metrics;

#[derive(clap::Args)]
pub(crate) struct LogArgs {
    /// Add this run to the log of runs in this file, which is made if it isn't there (docs/runs.md).
    /// An empty value is the same as none.
    #[arg(long, env = "RUNZ_LOG", value_name = "FILE")]
    run_log: Option<OsString>,
}

#[derive(clap::Args)]
pub(crate) struct Args {
    /// Compare these two runs, by their numbers in the list, instead of listing.
    #[arg(value_name = "RUN", num_args = 2)]
    compare: Vec<usize>,
    /// The log of runs.
    #[arg(long, env = "RUNZ_LOG", value_name = "FILE")]
    run_log: PathBuf,
    /// List only the runs of this tool: `tot train` or `tot eval`.
    #[arg(long, conflicts_with = "compare")]
    tool: Option<String>,
    /// List only the newest N.
    #[arg(long, value_name = "N", conflicts_with = "compare")]
    last: Option<usize>,
}

pub(crate) fn run(a: Args) -> anyhow::Result<()> {
    let name = || format!("run log {}", a.run_log.display());
    let log = runz::read(&a.run_log).with_context(name)?;
    if log.torn {
        eprintln!("{}: the last line is torn and left out", name());
    }
    if let [first, second] = a.compare[..] {
        let find = |number: usize| {
            let run = number.checked_sub(1).and_then(|at| log.runs.get(at));
            run.map(|run| (number, run)).with_context(|| format!("{}: no run {number}, it has {}", name(), log.runs.len()))
        };
        print!("{}", runz::compare(find(first)?, find(second)?));
        return Ok(());
    }
    let mut runs: Vec<(usize, &Run)> =
        (1..).zip(&log.runs).filter(|(_, run)| a.tool.as_ref().is_none_or(|tool| *tool == run.tool)).collect();
    runs.drain(..runs.len().saturating_sub(a.last.unwrap_or(usize::MAX)));
    ensure!(!runs.is_empty(), "{}: no such run", name());
    print!("{}", runz::list(&runs));
    Ok(())
}

impl LogArgs {
    /// The log to record in. `RUNZ_LOG=` is how a variable is turned off for one command.
    fn log(&self) -> Option<&Path> {
        self.run_log.as_deref().filter(|path| !path.is_empty()).map(Path::new)
    }

    /// Fails if the log can't be read or added to, before the work whose run would be lost. Makes an
    /// empty log if there is none: only that shows that it can be made.
    pub(crate) fn check(&self) -> anyhow::Result<()> {
        let Some(path) = self.log() else { return Ok(()) };
        let name = || format!("run log {}", path.display());
        std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path).with_context(name)?;
        runz::read(path).map(|_| ()).with_context(name)
    }

    /// [`code`] for the file at `path`, if there is a log to record it in: it runs git, which a command
    /// with no log has no need of.
    pub(crate) fn code(&self, path: &Path) -> Option<Code> {
        self.log().and_then(|_| code(path))
    }

    /// Adds the run that `make` gives to the log, if there is one, and says so on stderr.
    pub(crate) fn add(&self, tool: &str, make: impl FnOnce(&mut Run)) -> anyhow::Result<()> {
        let Some(path) = self.log() else { return Ok(()) };
        let mut run = Run::new(tool, tot_core::clock::System.unix().as_secs());
        run.params.insert("tot".to_owned(), text(env!("CARGO_PKG_VERSION")));
        make(&mut run);
        let number = runz::append(path, &run).with_context(|| format!("run log {}", path.display()))?;
        eprintln!("recorded as run {number} in {}", path.display());
        Ok(())
    }
}

/// A text parameter.
pub(crate) fn text(value: &str) -> Value {
    Value::Text(value.to_owned())
}

/// The commit that the file at `path` is checked out from, and whether the file differs from it.
fn code(path: &Path) -> Option<Code> {
    let real = std::fs::canonicalize(path).ok()?;
    Some(Code { revision: super::eval::head_commit(&real)?, dirty: super::eval::is_dirty(&real) })
}

/// What a run records of an eval: the counts and the metrics that are defined.
pub(crate) fn metrics(all: &Metrics) -> impl Iterator<Item = (String, f64)> {
    [
        ("positives", Some(all.positives as f64)),
        ("negatives", Some(all.negatives as f64)),
        ("precision", all.precision),
        ("recall", all.recall),
        ("f1", all.f1),
        ("false_positive_rate", all.false_positive_rate()),
        ("roc_auc", all.roc.auc),
    ]
    .into_iter()
    .filter_map(|(name, value)| Some((name.to_owned(), value?)))
}
