//! `tot score`: a model's decision on each input, one JSON object per line in and out
//! (docs/explanations.md, "`tot score`").
//!
//! A line is answered before the next is read, so another program can keep one `tot score` running
//! and ask it as it goes. An input can be a secret or a stranger's text: no answer and no error
//! quotes one. The names of the drivers can say what is in it, though: a text model's are words of the
//! text, and a record model's can be a category's value or the start of a path.

use std::collections::BTreeMap;
use std::io::{BufRead as _, Read as _, Write as _};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail, ensure};
use serde::{Deserialize, Serialize};
use tot_core::dataset;
use tot_model::math::logistic;
use tot_model::record::{Record, Schema};
use tot_model::{DEFAULT_DRIVERS, Decision, DecisionRecord, EvalError, ExplainConfig, Kind, RecordDriver};

use super::eval::{self, Fitted};

/// The longest input line, in bytes: a dataset's.
const MAX_LINE: usize = 1 << 20;

#[derive(clap::Args)]
pub(crate) struct Args {
    /// Model file, in tot's format.
    model: PathBuf,
    /// The inputs, one JSON object per line [default: standard input].
    inputs: Option<PathBuf>,
    /// For a record model: the `manifest.json` that has its schema, or the dataset directory it is in.
    #[arg(long, value_name = "MANIFEST")]
    schema: Option<PathBuf>,
    /// Refuse a model of any other kind. Give it once per kind to allow [default: every kind].
    #[arg(long = "kind", value_name = "KIND")]
    kinds: Vec<KindArg>,
    /// The most features to name as the reasons for a decision. Those of a text model are words of
    /// the text, and those of a record model can be a category's value or the
    /// start of a path.
    #[arg(long, value_name = "N", default_value_t = DEFAULT_DRIVERS)]
    drivers: usize,
}

/// A model kind on the command line. The kind of a new model needs its own name here.
#[derive(Clone, Copy, clap::ValueEnum)]
enum KindArg {
    Linear,
    Trees,
}

impl From<KindArg> for Kind {
    fn from(kind: KindArg) -> Self {
        match kind {
            KindArg::Linear => Kind::Linear,
            KindArg::Trees => Kind::Trees,
        }
    }
}

/// One input. An example of a dataset is one too: its label is not looked at.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Question {
    id: Option<String>,
    input: Option<String>,
    record: Option<Record>,
    #[serde(default)]
    meta: BTreeMap<String, String>,
    #[serde(rename = "label")]
    _label: Option<serde::de::IgnoredAny>,
}

/// One answer. The names are those of a decision record (docs/decision-log.md).
#[derive(Serialize)]
struct Answer<'a> {
    input_id: &'a str,
    model: &'a str,
    #[serde(flatten)]
    outcome: Outcome,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Outcome {
    Decided {
        positive: bool,
        score: f64,
        threshold: f64,
        probability: f64,
        drivers: Vec<RecordDriver>,
    },
    /// The model can't tell, and why.
    Undecided {
        undecided: String,
    },
}

pub(crate) fn run(a: Args) -> anyhow::Result<()> {
    let schema = a.schema.as_deref().map(read_schema).transpose()?;
    let model = eval::load_model(&a.model, schema.as_ref()).map_err(|e| {
        // Any other failure, such as a missing file, has nothing to do with the schema.
        if schema.is_none() && e.is::<tot_model::features::Unfit>() {
            e.context("no --schema is given, so the model has to read text")
        } else {
            e
        }
    })?;
    if !a.kinds.is_empty() {
        let allowed: Vec<Kind> = a.kinds.iter().copied().map(Kind::from).collect();
        model.model().require_kind(&allowed).with_context(|| format!("model {}", a.model.display()))?;
    }
    let names: Vec<String> = (0..model.model().features()).map(|i| name_of(&model, i)).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut reader: Box<dyn std::io::BufRead> = match &a.inputs {
        Some(path) => Box::new(std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("inputs {}", path.display()))?)),
        None => Box::new(std::io::stdin().lock()),
    };
    let mut out = std::io::stdout().lock();
    let mut line = Vec::new();
    for number in 1_u64.. {
        line.clear();
        reader.by_ref().take(MAX_LINE as u64 + 1).read_until(b'\n', &mut line).with_context(|| format!("line {number}"))?;
        if line.is_empty() {
            break;
        }
        if line.ends_with(b"\n") {
            line.pop();
        }
        ensure!(line.len() <= MAX_LINE, "line {number} is longer than {MAX_LINE} bytes");
        let mut answer = answer(&model, &names, &line, number, a.drivers).with_context(|| format!("line {number}"))?;
        answer.push(b'\n');
        match out.write_all(&answer).and_then(|()| out.flush()) {
            // Whoever reads the answers has enough.
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => break,
            written => written.context("writing the answer")?,
        }
    }
    Ok(())
}

/// The record schema in the manifest at `path`, or in the directory `path`.
fn read_schema(path: &Path) -> anyhow::Result<Schema> {
    let path = if path.is_dir() { path.join(dataset::MANIFEST_FILE) } else { path.to_owned() };
    let limits = dataset::Limits::default();
    let mut text = String::new();
    let read = std::fs::File::open(&path).and_then(|f| f.take(limits.max_manifest_bytes as u64 + 1).read_to_string(&mut text));
    read.with_context(|| format!("schema {}", path.display()))?;
    let manifest = dataset::Manifest::parse(&text, &limits).with_context(|| format!("schema {}", path.display()))?;
    manifest.schema.with_context(|| format!("schema {}: the dataset is not one of records", path.display()))
}

/// The answer to one line, as JSON. What is wrong with a line is said without quoting it.
fn answer(model: &Fitted, names: &[&str], line: &[u8], number: u64, drivers: usize) -> anyhow::Result<Vec<u8>> {
    let question: Question = serde_json::from_slice(line).map_err(|e| match e.classify() {
        serde_json::error::Category::Data => {
            anyhow::anyhow!("not an input: an object with `input` (a string) or `record`, and optionally `id` and `meta`")
        }
        _ => anyhow::anyhow!("not JSON: column {}", e.column()),
    })?;
    match (model, &question.input, &question.record) {
        (Fitted::Record(_), _, None) => bail!("the model reads records, and there is no `record`"),
        (Fitted::String(_) | Fitted::Text(_), None, _) => bail!("the model reads text, and there is no `input`"),
        _ => {}
    }
    let decided = model.decide(question.input.as_deref().unwrap_or_default(), &question.meta, question.record.as_ref());
    let line_id = format!("line {number}");
    let input_id = question.id.as_deref().filter(|id| !id.is_empty()).unwrap_or(&line_id);
    let id = model.model().id().as_str();
    let outcome = match decided {
        Ok(decision) => decided_as(model, names, &decision, input_id, drivers)?,
        Err(EvalError::InvalidRecord { field, .. }) => {
            // The reason may quote the value, and an unknown field's name is the caller's text too.
            if matches!(model, Fitted::Record(m) if m.schema().field(&field).is_some()) {
                bail!("the record does not fit the model's schema: the value of `{field}`");
            }
            bail!("the record does not fit the model's schema: it has a field that the schema does not");
        }
        Err(EvalError::Missing { feature }) => {
            Outcome::Undecided { undecided: format!("`{}` is missing, and a linear model needs it", name_of(model, feature)) }
        }
        Err(e) => Outcome::Undecided { undecided: e.to_string() },
    };
    Ok(serde_json::to_vec(&Answer { input_id, model: id, outcome })?)
}

/// The name of feature `i`, or its number if the model doesn't name its features.
fn name_of(model: &Fitted, i: usize) -> String {
    model.model().feature_name(i).map_or_else(|| format!("feature {i}"), str::to_owned)
}

fn decided_as(model: &Fitted, names: &[&str], decision: &Decision, input_id: &str, drivers: usize) -> anyhow::Result<Outcome> {
    let id = model.model().id().as_str();
    let named = DecisionRecord::from_decision(input_id, id, id, decision, names, &[], ExplainConfig::new(drivers))?;
    Ok(Outcome::Decided {
        positive: named.positive,
        score: named.score,
        threshold: named.threshold,
        probability: logistic(named.score),
        drivers: named.drivers,
    })
}
