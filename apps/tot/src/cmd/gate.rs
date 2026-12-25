//! `tot gate`: the eval regression gate (docs/evals.md, "The regression gate").
//!
//! Finds every model with a baseline under a directory (`<model>.eval/baseline.json`), evaluates it
//! afresh on the dataset its baseline names (found by version id among the `manifest.json` files
//! under the same directory), with the baseline's positive label, costs and slice columns and the
//! model's own threshold, and compares the two (`tot_model::metrics::gate`). Writes nothing: CI runs
//! it, and only a person accepts a baseline (`tot eval --accept`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use tot_core::dataset;
use tot_model::metrics::file::{BASELINE_FILE, FileError, ReportFile};
use tot_model::metrics::gate::{self, TOLERANCES_FILE, Tolerances, Verdict};
use tot_model::metrics::{Config, Report};

use super::eval;

#[derive(clap::Args)]
pub(crate) struct Args {
    /// The directory searched for baselines (`<model>.eval/baseline.json`) and datasets.
    #[arg(default_value = ".")]
    root: PathBuf,
}

/// Directories the search never enters: hidden ones (`.git`, worktrees), build output, packages.
fn skipped(name: &str) -> bool {
    name.starts_with('.') || name == "target" || name == "node_modules"
}

/// What the search found: eval directories, and directories with a dataset manifest.
#[derive(Default)]
struct Found {
    evals: Vec<PathBuf>,
    datasets: Vec<PathBuf>,
}

/// Walks `dir` in name order, without following symbolic links.
fn walk(dir: &Path, found: &mut Found) -> anyhow::Result<()> {
    let mut entries: Vec<std::fs::DirEntry> =
        std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))?.collect::<Result<_, _>>()?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for entry in entries {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let kind = entry.file_type()?;
        if kind.is_dir() && name.ends_with(".eval") && name.len() > ".eval".len() {
            found.evals.push(entry.path());
        } else if kind.is_dir() && !skipped(&name) {
            walk(&entry.path(), found)?;
        } else if kind.is_file() && name == dataset::MANIFEST_FILE {
            found.datasets.push(dir.to_path_buf());
        }
    }
    Ok(())
}

/// The datasets under the root by version id; the first in path order when two have the same one.
/// A `manifest.json` that is not a dataset's is passed over.
fn datasets_by_id(dirs: &[PathBuf]) -> BTreeMap<String, PathBuf> {
    let limits = dataset::Limits::default();
    let mut out = BTreeMap::new();
    for dir in dirs {
        let path = dir.join(dataset::MANIFEST_FILE);
        let small = std::fs::metadata(&path).is_ok_and(|m| usize::try_from(m.len()).is_ok_and(|n| n <= limits.max_manifest_bytes));
        let manifest =
            small.then(|| std::fs::read_to_string(&path).ok()).flatten().and_then(|t| dataset::Manifest::parse(&t, &limits).ok());
        if let Some(m) = manifest {
            out.entry(m.examples.id).or_insert_with(|| dir.clone());
        }
    }
    out
}

/// `path` as the user would type it from where they ran `tot gate`: without a leading `./`.
fn shown(path: &Path) -> String {
    path.strip_prefix(".").unwrap_or(path).display().to_string()
}

/// The `tot eval --accept` that would record a new baseline with this configuration.
fn accept_command(model: &Path, dataset: &Path, report: &Report) -> String {
    let mut cmd = format!("tot eval {} {} --positive {:?}", shown(model), shown(dataset), report.positive_label);
    if let Some(c) = report.costs {
        cmd.push_str(&format!(" --fp-cost {} --fn-cost {}", c.false_positive, c.false_negative));
    }
    for column in slice_columns(report) {
        cmd.push_str(&format!(" --slice {column:?}"));
    }
    cmd.push_str(" --accept");
    cmd
}

/// The slice columns of `report`, in order.
fn slice_columns(report: &Report) -> Vec<String> {
    let mut columns: Vec<String> = Vec::new();
    for s in &report.slices {
        if !columns.contains(&s.column) {
            columns.push(s.column.clone());
        }
    }
    columns
}

/// The outcome for one model with a baseline.
struct Checked {
    verdict: Verdict,
    accept: String,
}

/// Evaluates `model` afresh as its baseline was made and compares the two.
fn check(model: &Path, eval_dir: &Path, datasets: &BTreeMap<String, PathBuf>, root: &Path) -> anyhow::Result<Checked> {
    let baseline_path = eval_dir.join(BASELINE_FILE);
    if !model.is_file() {
        bail!("no model file {} next to its baseline {}", shown(model), shown(&baseline_path));
    }
    let baseline: ReportFile = eval::read_report_file(&baseline_path)?;
    let tolerances_path = eval_dir.join(TOLERANCES_FILE);
    let tolerances = if tolerances_path.exists() {
        let bytes = std::fs::read(&tolerances_path).with_context(|| format!("reading {}", shown(&tolerances_path)))?;
        Tolerances::parse(&bytes).with_context(|| shown(&tolerances_path))?
    } else {
        Tolerances::default()
    };
    let base = &baseline.report;
    let Some(dataset_dir) = datasets.get(&base.dataset) else {
        bail!(
            "its baseline's dataset {} is not under {}: a changed or removed dataset needs a new baseline (tot eval --accept)",
            base.dataset,
            shown(root)
        );
    };
    let ds = eval::load_dataset(dataset_dir, false)?;
    let model_file = eval::load_model(model, ds.manifest().schema.as_ref())?;
    let threshold = model_file.model().margin_threshold();
    let mut config =
        Config::new(model_file.model().id().as_str(), ds.id(), base.positive_label.clone(), threshold).with_slices(slice_columns(base));
    if let Some(c) = base.costs {
        config = config.with_costs(c);
    }
    let report = eval::evaluate(&model_file, &ds, &config)?;
    let verdict = gate::compare(&baseline, &report, &tolerances);
    Ok(Checked { accept: accept_command(model, dataset_dir, &report), verdict })
}

/// One mismatch as `threshold: the baseline's 0, this report's 0.5`.
fn mismatch(e: &FileError) -> String {
    match e {
        FileError::Mismatch { which, found, expected } => format!("{which}: the baseline's {found}, this report's {expected}"),
        other => other.to_string(),
    }
}

pub(crate) fn run(a: Args) -> anyhow::Result<()> {
    let mut found = Found::default();
    walk(&a.root, &mut found)?;
    let datasets = datasets_by_id(&found.datasets);
    let (mut gated, mut failed, mut without) = (0_usize, 0_usize, 0_usize);
    for eval_dir in &found.evals {
        let name = eval_dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let model = eval_dir.with_file_name(name.strip_suffix(".eval").unwrap_or(&name));
        if !eval_dir.join(BASELINE_FILE).exists() {
            without += 1;
            println!("skip {}: no {BASELINE_FILE}, so not gated (record one with tot eval --accept)", shown(&model));
            continue;
        }
        gated += 1;
        match check(&model, eval_dir, &datasets, &a.root) {
            Ok(Checked { verdict, accept }) => {
                let passed = verdict.passed();
                println!("{} {}", if passed { "ok  " } else { "FAIL" }, shown(&model));
                if let Some((old, new)) = &verdict.model_changed {
                    println!("  model changed since the baseline: {old} -> {new}; judged by its metrics");
                }
                for m in &verdict.mismatches {
                    println!("  not comparable with the baseline, {}", mismatch(m));
                }
                for c in &verdict.regressions {
                    println!("  worse: {c}");
                }
                for c in &verdict.improvements {
                    println!("  better: {c}");
                }
                if !verdict.mismatches.is_empty() || !verdict.improvements.is_empty() {
                    println!("  a person may accept this report as the baseline: {accept}");
                }
                if !passed {
                    failed += 1;
                }
            }
            Err(e) => {
                failed += 1;
                println!("FAIL {}\n  {e:#}", shown(&model));
            }
        }
    }
    let plural = |n: usize| if n == 1 { "" } else { "s" };
    println!("gate: {gated} model{} with a baseline, {failed} failed, {without} without a baseline", plural(gated));
    if failed > 0 {
        bail!("the eval regression gate failed for {failed} of {gated} model{}", plural(gated));
    }
    Ok(())
}
