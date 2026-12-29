//! `tot train`: train a linear or tree model from a dataset, by a recipe file, into tot's model format
//! (docs/training.md).
//!
//! The recipe names the features, which decide what an example is read as, just as a model's `meta`
//! does for `tot eval`: tot's string features, its text features, or the dataset's record schema.
//! The features are those the model is scored on, from the same code. String and record features are
//! put on one scale for the fit (mean 0, deviation 1), and the weights are then turned back to the
//! features' own; a text's vector has norm 1 already.
//!
//! The file that is written is first read back by the loader and checked as `tot eval` checks it, so
//! a model that is written can be scored. The same recipe and dataset give the same bytes.

mod boost;
mod fit;

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail, ensure};
use fit::{Fit, Rows};
use runz::Value;
use serde::{Deserialize, Serialize};
use tot_core::dataset::{self, Dataset, Example};
use tot_model::math::ln;
use tot_model::{EvalError, features, record, text};

use super::eval::{self, Fitted};

/// The version of the recipe file that this build reads.
const FORMAT: u32 = 1;

/// The largest recipe file, in bytes.
const MAX_RECIPE: u64 = 65_536;

/// The deepest trees a recipe may ask for.
const MAX_DEPTH: u32 = 12;

#[derive(clap::Args)]
pub(crate) struct Args {
    /// The recipe: a JSON file (docs/training.md).
    recipe: PathBuf,
    /// The dataset: its directory, or the `manifest.json` in it.
    dataset: PathBuf,
    /// Write the model file here.
    #[arg(long)]
    out: PathBuf,
    /// Also read a dataset marked `synthetic: false`, as `tot eval --allow-real` does. The model may
    /// then hold words of it, so `--out` must be outside every git work tree and jj workspace too.
    #[arg(long)]
    allow_real: bool,
    #[command(flatten)]
    log: super::runs::LogArgs,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Recipe {
    format: u32,
    /// The tag of the features to read (`tot-string-features-v4`, that of a [`text::Version`], or the
    /// record schema's): one of another version is refused.
    features: String,
    /// The label a higher score stands for; every other label is negative.
    pub(crate) positive: String,
    /// The id of the dataset the recipe is for; another is refused.
    dataset: Option<String>,
    #[serde(default)]
    pub(crate) margin_threshold: f64,
    /// The kind of model: this, or `trees`.
    linear: Option<Linear>,
    trees: Option<boost::Settings>,
    /// How the vocabulary is chosen: for text features, and only for them.
    text: Option<Vocabulary>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Linear {
    /// The penalty on the squared weights.
    l2: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Vocabulary {
    /// The most terms: those in the most texts are kept.
    max_terms: usize,
    /// The fewest texts a term must be in.
    min_texts: u32,
}

impl Recipe {
    /// Refuses a dataset that the recipe is not for.
    pub(crate) fn check(&self, ds: &Dataset) -> anyhow::Result<()> {
        if let Some(id) = self.dataset.as_deref().filter(|id| *id != ds.id()) {
            bail!("the recipe is for the dataset {id}, not {}", ds.id());
        }
        let labels = &ds.manifest().labels;
        ensure!(labels.contains(&self.positive), "positive {:?} is not one of the dataset's labels: {}", self.positive, labels.join(", "));
        Ok(())
    }

    /// The settings, by the names the recipe file gives them, for the log of runs.
    fn params(&self) -> BTreeMap<String, Value> {
        let mut params = BTreeMap::from([
            ("features".to_owned(), super::runs::text(&self.features)),
            ("positive".to_owned(), super::runs::text(&self.positive)),
        ]);
        let mut add = |name: &str, value: Value| _ = params.insert(name.to_owned(), value);
        // The recipe's limits keep its counts far below the largest `i64`.
        let count = |n: usize| Value::Integer(i64::try_from(n).unwrap_or(i64::MAX));
        add("margin_threshold", Value::Number(self.margin_threshold));
        if let Some(Linear { l2 }) = self.linear {
            add("linear.l2", Value::Number(l2));
        }
        if let Some(t) = &self.trees {
            add("trees.rounds", count(t.rounds));
            add("trees.depth", Value::Integer(t.depth.into()));
            add("trees.learning_rate", Value::Number(t.learning_rate));
            add("trees.l2", Value::Number(t.l2));
            add("trees.min_weight", Value::Number(t.min_weight));
        }
        if let Some(t) = &self.text {
            add("text.max_terms", count(t.max_terms));
            add("text.min_texts", Value::Integer(t.min_texts.into()));
        }
        params
    }

    /// The recipe in the file at `path`.
    pub(crate) fn read(path: &Path) -> anyhow::Result<Recipe> {
        Recipe::parse(path).with_context(|| format!("recipe {}", path.display()))
    }

    fn parse(path: &Path) -> anyhow::Result<Recipe> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.take(MAX_RECIPE + 1).read_to_end(&mut bytes)?;
        ensure!(bytes.len() as u64 <= MAX_RECIPE, "larger than {MAX_RECIPE} bytes");
        let recipe: Recipe = serde_json::from_slice(&bytes)?;
        ensure!(recipe.format == FORMAT, "format {}, and this build reads {FORMAT}", recipe.format);
        ensure!(recipe.margin_threshold.is_finite(), "margin_threshold must be finite");
        match (&recipe.linear, &recipe.trees) {
            (Some(Linear { l2 }), None) => ensure!((1e-6..=1e3).contains(l2), "linear.l2 must be from 1e-6 to 1e3, not {l2}"),
            (None, Some(t)) => {
                let most = tot_model::Limits::default().max_trees;
                ensure!((1..=most).contains(&t.rounds), "trees.rounds must be from 1 to {most}, not {}", t.rounds);
                ensure!((1..=MAX_DEPTH).contains(&t.depth), "trees.depth must be from 1 to {MAX_DEPTH}, not {}", t.depth);
                let rate = t.learning_rate;
                ensure!((1e-3..=1.0).contains(&rate), "trees.learning_rate must be from 0.001 to 1, not {rate}");
                ensure!((1e-6..=1e3).contains(&t.l2), "trees.l2 must be from 1e-6 to 1e3, not {}", t.l2);
                ensure!((0.0..=1e6).contains(&t.min_weight), "trees.min_weight must be from 0 to 1e6, not {}", t.min_weight);
                ensure!(text::Version::from_tag(&recipe.features).is_none(), "trees can't read text features; use linear");
            }
            _ => bail!("a recipe has exactly one of linear and trees"),
        }
        if let Some(text) = &recipe.text {
            let most = tot_model::Limits::default().max_vocabulary;
            ensure!(
                (1..=most as usize).contains(&text.max_terms) && text.min_texts > 0,
                "text.max_terms must be from 1 to {most}, and text.min_texts at least 1"
            );
        }
        Ok(recipe)
    }
}

/// A model file (docs/model-format.md), as it is written.
#[derive(Serialize)]
pub(crate) struct ModelFile {
    format: u32,
    features: usize,
    input_precision: &'static str,
    feature_names: Vec<String>,
    margin_threshold: f64,
    meta: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<Idf>,
    model: Body,
}

#[derive(Serialize)]
struct Idf {
    idf: Vec<f64>,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Body {
    Linear(Line),
    Trees(boost::Ensemble),
}

#[derive(Serialize)]
struct Line {
    bias: f64,
    weights: Vec<f64>,
}

impl ModelFile {
    /// A model of these features with weights of 0.
    fn new(recipe: &Recipe, ds: &Dataset, feature_names: Vec<String>, features_meta: BTreeMap<String, String>) -> ModelFile {
        let mut meta = features_meta;
        // As JSON: what `{:?}` escapes changes with Rust's Unicode tables, and the model's id with it.
        let positive = serde_json::Value::from(recipe.positive.as_str());
        meta.insert("dataset".to_owned(), ds.id().to_owned());
        let how = match (&recipe.linear, &recipe.trees) {
            (_, Some(t)) => format!(
                "boosted trees for {positive}, {} rounds, depth {}, learning rate {}, L2 {}, least weight {}",
                t.rounds, t.depth, t.learning_rate, t.l2, t.min_weight
            ),
            (l, None) => format!("logistic regression for {positive}, L2 {}", l.as_ref().map_or(0.0, |l| l.l2)),
        };
        meta.insert("recipe".to_owned(), format!("tot train: {how}"));
        ModelFile {
            format: 1,
            features: feature_names.len(),
            input_precision: "f64",
            margin_threshold: recipe.margin_threshold,
            meta,
            text: None,
            model: Body::Linear(Line { bias: 0.0, weights: vec![0.0; feature_names.len()] }),
            feature_names,
        }
    }

    pub(crate) fn to_json(&self) -> anyhow::Result<Vec<u8>> {
        // A tree model has many nodes: indented, its file would be more than twice as large.
        let compact = matches!(self.model, Body::Trees(_));
        let mut out = if compact { serde_json::to_vec(self)? } else { serde_json::to_vec_pretty(self)? };
        out.push(b'\n');
        Ok(out)
    }
}

/// An example, and the line it is on.
pub(crate) type Numbered<'a> = (usize, &'a Example);

/// The bytes of an example that a string or text model reads.
fn input(ex: &Example) -> &[u8] {
    ex.input.as_deref().unwrap_or_default().as_bytes()
}

pub(crate) fn run(a: Args) -> anyhow::Result<()> {
    a.log.check()?;
    let recipe = Recipe::read(&a.recipe)?;
    let ds = eval::load_dataset(&a.dataset, a.allow_real)?;
    recipe.check(&ds).with_context(|| format!("recipe {} on {}", a.recipe.display(), a.dataset.display()))?;
    if !ds.manifest().provenance.synthetic {
        let dir = a.out.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        dataset::check_outside_repositories(dir)
            .with_context(|| format!("--out {}: a model of a dataset that is not synthetic may hold words of it, so it goes only in a directory that exists, outside every repository", a.out.display()))?;
    }
    let lines: Vec<Numbered<'_>> = (1..).zip(ds.examples()).collect();
    let (model, took, left_out) = train(&recipe, &ds, &lines)?;
    let bytes = model.to_json()?;
    let fitted = eval::model_from(&bytes, "the trained model", ds.manifest().schema.as_ref())?;
    let right = right(&fitted, &recipe, &ds)?;
    super::write_atomic(&a.out, &bytes).with_context(|| format!("writing {}", a.out.display()))?;
    let count = ds.examples().len().saturating_sub(left_out);
    println!("wrote {}: {} features, {took}", a.out.display(), model.features);
    println!("{right} right of the {count} examples it was fitted on, {left_out} left out");
    println!("model id: {}", fitted.model().id());
    a.log.add("tot train", |run| {
        run.dataset = Some(ds.id().to_owned());
        run.recipe = a.recipe.file_name().map(|name| name.to_string_lossy().into_owned());
        run.model = Some(fitted.model().id().as_str().to_owned());
        run.code = super::runs::code(&a.recipe);
        run.params.extend(recipe.params());
        run.metrics.insert("examples".to_owned(), count as f64);
        run.metrics.insert("right_of_fitted".to_owned(), right as f64);
    })?;
    Ok(())
}

/// How many of the examples it can score the model gets right.
fn right(model: &Fitted, recipe: &Recipe, ds: &Dataset) -> anyhow::Result<usize> {
    let mut right = 0_usize;
    for (line, ex) in (1..).zip(ds.examples()) {
        match model.margin(ex) {
            Ok(margin) => right += usize::from((margin >= recipe.margin_threshold) == (ex.label == recipe.positive)),
            Err(e) if matches!(e.downcast_ref(), Some(EvalError::NoKnownTerms)) => {}
            Err(e) => return Err(e.context(eval::name_of(ds, line, ex))),
        }
    }
    Ok(right)
}

/// The model trained on `lines` of the dataset, what its fit took, and how many of them it left out.
pub(crate) fn train(recipe: &Recipe, ds: &Dataset, lines: &[Numbered<'_>]) -> anyhow::Result<(ModelFile, String, usize)> {
    let schema = ds.manifest().schema.as_ref();
    if let (Some(version), None) = (text::Version::from_tag(&recipe.features), schema) {
        return train_text(version, recipe, ds, lines);
    }
    // An older version of the string features is still trained when the recipe names it.
    let (strings, names) = features::names_of(&recipe.features).map_or((features::TAG, features::NAMES), |n| (&recipe.features, n));
    let (names, meta) = match schema {
        Some(schema) => (record::feature_names(schema), record::meta(schema)),
        None => (names.iter().map(|n| (*n).to_owned()).collect(), BTreeMap::from([(features::META_KEY.to_owned(), strings.to_owned())])),
    };
    let tag = meta.get(features::META_KEY).map_or("", String::as_str);
    ensure!(recipe.features == tag, "the recipe is for the features {:?}, and the dataset's are {tag:?}", recipe.features);
    ensure!(recipe.text.is_none(), "the recipe has a vocabulary (text), and its features are not tot's text features");
    let without_default = schema.and_then(|s| s.fields().iter().find(|f| f.default().is_none()));
    if let (Some(field), Some(_)) = (without_default, &recipe.linear) {
        bail!("the field {:?} has no default, and a linear model can't score a record without it", field.name());
    }

    let mut rows = Vec::with_capacity(lines.len());
    for (line, ex) in lines {
        rows.push(match schema {
            Some(schema) => {
                let empty = record::Record::new();
                let found = record::extract(schema, ex.record.as_ref().unwrap_or(&empty));
                found.with_context(|| eval::name_of(ds, *line, ex))?.values().to_vec()
            }
            None => features::extract(input(ex), &eval::context(&ex.meta)).values().iter().copied().take(names.len()).collect(),
        });
    }
    let positive: Vec<bool> = lines.iter().map(|(_, ex)| ex.label == recipe.positive).collect();
    check_labels(recipe, &positive)?;
    let mut model = ModelFile::new(recipe, ds, names, meta);
    if let Some(settings) = &recipe.trees {
        let fitted = boost::fit(&rows, &positive, model.features, settings)?;
        let took = format!("{} trees", fitted.trees.len());
        model.model = Body::Trees(fitted);
        return Ok((model, took, 0));
    }
    let scales: Vec<Scale> = (0..)
        .zip(&model.feature_names)
        .map(|(i, name)| {
            Scale::of(rows.iter().filter_map(|r: &Vec<f64>| r.get(i).copied()))
                .with_context(|| format!("the values of {name:?} are too far apart to be put on one scale"))
        })
        .collect::<anyhow::Result<_>>()?;
    let mut scaled = Rows::default();
    // By value, so that a row is not held twice.
    for row in rows {
        scaled.push(row.iter().zip(&scales).map(|(v, s)| (v - s.mean) / s.deviation));
    }
    let Fit { bias, weights, steps } = solve(recipe, &scaled, &positive, model.features)?;
    let weights: Vec<f64> = weights.iter().zip(&scales).map(|(w, s)| w / s.deviation).collect();
    let bias = weights.iter().zip(&scales).fold(bias, |bias, (w, s)| bias - w * s.mean);
    if let Some((name, _)) = model.feature_names.iter().zip(&weights).find(|(_, w)| !w.is_finite()) {
        bail!("the weight of {name:?} is not finite: its values are too large");
    }
    model.model = Body::Linear(Line { bias, weights });
    Ok((model, format!("{steps} steps"), 0))
}

/// Trains a model of `version` on the vectors that the model being trained gives: its vocabulary and IDFs come first, in
/// a model with weights of 0. A text with no term of the vocabulary, which the model refuses to
/// score, is left out.
fn train_text(version: text::Version, recipe: &Recipe, ds: &Dataset, lines: &[Numbered<'_>]) -> anyhow::Result<(ModelFile, String, usize)> {
    let Some(vocabulary) = &recipe.text else { bail!("text features need the recipe to say how the vocabulary is chosen (text)") };
    let mut texts: BTreeMap<String, u32> = BTreeMap::new();
    for (line, ex) in lines {
        let terms = text::terms_of(version, input(ex)).with_context(|| eval::name_of(ds, *line, ex))?;
        for term in terms.counts().keys() {
            // Not `entry`, which would need a copy of every term of every text.
            match texts.get_mut(term) {
                Some(n) => *n = n.saturating_add(1),
                None => _ = texts.insert(term.clone(), 1),
            }
        }
    }
    // Of terms in as many texts, those first in byte order are kept: the sort keeps their order.
    let mut terms: Vec<(String, u32)> = texts.into_iter().filter(|(_, n)| *n >= vocabulary.min_texts).collect();
    ensure!(!terms.is_empty(), "no term is in {} texts or more", vocabulary.min_texts);
    terms.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    terms.truncate(vocabulary.max_terms);
    terms.sort_unstable();
    let count = lines.len() as f64;
    let idf = terms.iter().map(|(_, n)| 1.0 + ln((1.0 + count) / (1.0 + f64::from(*n)))).collect();
    let names = terms.into_iter().map(|(term, _)| term).collect();
    let mut model = ModelFile::new(recipe, ds, names, BTreeMap::from([(text::META_KEY.to_owned(), version.tag().to_owned())]));
    model.format = 2;
    model.text = Some(Idf { idf });

    let Fitted::Text(untrained) = eval::model_from(&model.to_json()?, "the untrained model", None)? else {
        bail!("a model of text features was read as one of others");
    };
    let (mut rows, mut positive) = (Rows::default(), Vec::new());
    for (line, ex) in lines {
        let x = untrained.extract(input(ex)).with_context(|| eval::name_of(ds, *line, ex))?;
        if x.matched() > 0 {
            rows.push(x.values().iter().copied());
            positive.push(ex.label == recipe.positive);
        }
    }
    check_labels(recipe, &positive)?;
    let Fit { bias, weights, steps } = solve(recipe, &rows, &positive, model.features)?;
    model.model = Body::Linear(Line { bias, weights });
    Ok((model, format!("{steps} steps"), lines.len().saturating_sub(positive.len())))
}

fn check_labels(recipe: &Recipe, positive: &[bool]) -> anyhow::Result<()> {
    ensure!(
        positive.contains(&true) && positive.contains(&false),
        "need examples labeled {:?} and examples labeled otherwise",
        recipe.positive
    );
    Ok(())
}

fn solve(recipe: &Recipe, rows: &Rows, positive: &[bool], features: usize) -> anyhow::Result<Fit> {
    let Some(Linear { l2 }) = recipe.linear else { bail!("the recipe has no linear") };
    fit::fit(rows, positive, features, l2)
        .map_err(|left| anyhow::anyhow!("the fit did not end (a gradient of {left:e} is left); raise linear.l2, now {l2}"))
}

/// The most that a feature's deviation can be, as a share of its mean, and still be rounding noise:
/// `0.3` in some examples and `0.1 + 0.2` in others.
const NOISE: f64 = 1e-12;

/// A feature's mean and standard deviation over the examples.
#[derive(Debug, PartialEq)]
struct Scale {
    mean: f64,
    /// Infinite for a feature that never changes but for [`NOISE`]: scaled by it, every value is 0, and
    /// so is the weight.
    deviation: f64,
}

impl Scale {
    /// `None` if the values are too far apart for their differences to be numbers.
    fn of(values: impl Iterator<Item = f64> + Clone) -> Option<Scale> {
        let first = values.clone().next()?;
        let mean_of = |values: &mut dyn Iterator<Item = f64>| {
            let (sum, count) = values.fold((0.0, 0.0), |(sum, count), v| (sum + v, count + 1.0));
            sum / count
        };
        // From the first value, so that the rounding error doesn't grow with the number of examples
        // when all are near each other; and in units of the farthest, so that no square is too large
        // or too small for a number.
        let mean = first + mean_of(&mut values.clone().map(|v| v - first));
        let farthest = values.clone().fold(0.0, |most: f64, v| most.max((v - mean).abs()));
        if !(mean.is_finite() && farthest.is_finite()) {
            return None;
        }
        if farthest <= NOISE * mean.abs() {
            return Some(Scale { mean, deviation: f64::INFINITY });
        }
        let squares = mean_of(&mut values.map(|v| (v - mean) / farthest).map(|v| v * v));
        Some(Scale { mean, deviation: farthest * squares.sqrt() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// However many rows and however large the value, a feature that never changes, or only by a
    /// rounding error, is left out: the plain sum of 100,000 times 0.1 is not 10,000.
    #[test]
    fn a_feature_that_never_changes_is_left_out() {
        for (a, b) in [(0.1, 0.1), (0.3, 0.1 + 0.2), (1.7e18, 1.7e18), (1.234_567_890_1e22, 1.234_567_890_1e22), (0.0, -0.0)] {
            for count in [1, 1_001, 100_000] {
                let scale = Scale::of([a, b].into_iter().cycle().take(count));
                assert!(scale.as_ref().is_some_and(|s| s.deviation.is_infinite()), "{count} of {a} and {b}: {scale:?}");
            }
        }
    }

    #[test]
    fn a_feature_that_changes_scales_to_deviation_one() {
        assert_eq!(Scale::of([1.0, 5.0].into_iter()), Some(Scale { mean: 3.0, deviation: 2.0 }));
        for (a, b) in [(1e200, -1e200), (1e-170, 0.0), (1.7e308, 1.6e308), (1.0, 1.0 + 1e-9)] {
            let scale = Scale::of([a, b, a, b].into_iter()).expect("a scale");
            for v in [a, b] {
                let scaled = ((v - scale.mean) / scale.deviation).abs();
                assert!((scaled - 1.0).abs() < 1e-6, "{v} of {a} and {b}: {scaled}, {scale:?}");
            }
        }
        assert_eq!(Scale::of([f64::MAX, -f64::MAX].into_iter()), None);
    }
}
