//! `tot holdout`: how well a recipe's model does on examples newer than those it was trained on
//! (docs/evals.md, "The time split").
//!
//! The examples are put in order by a `meta` column, each recipe is trained on the older part as
//! `tot train` does, and its answers on the newest part are compared with the examples' labels and
//! with a baseline that always gives the label the older part has most. No model is written.

use std::collections::BTreeSet;
use std::path::PathBuf;

use anyhow::{Context as _, bail, ensure};
use tot_core::dataset::{Dataset, Example};
use tot_model::EvalError;
use tot_model::math::{ln, logistic};
use tot_model::metrics::{self, Config, Metrics, Row};

use super::eval;
use super::train::{self, Numbered, Recipe};

/// The fewest answers a confidence is chosen from: fewer agree by luck.
const LEAST_ANSWERS: usize = 20;

/// What a share of a count may be off by: 0.29 times 100 comes out below 29.
const ROUNDING: f64 = 1e-6;

#[derive(clap::Args)]
pub(crate) struct Args {
    /// The dataset: its directory, or the `manifest.json` in it.
    dataset: PathBuf,
    /// A recipe to train by (docs/training.md; repeatable). All must have one `positive`.
    #[arg(long = "recipe", value_name = "RECIPE", required = true)]
    recipes: Vec<PathBuf>,
    /// The `meta` column that says how new an example is, compared as text: ISO 8601 times, all in
    /// one time zone, are in order.
    #[arg(long, value_name = "COLUMN")]
    by: String,
    /// The share of the examples to hold out, the newest: above 0 and below 1.
    #[arg(long, default_value_t = 0.2)]
    share: f64,
    /// Count an answer as confident when the model gives it at least this probability.
    #[arg(long, default_value_t = 0.85, conflicts_with = "agree")]
    confidence: f64,
    /// Choose that probability instead: the lowest at which this share of the confident answers
    /// agree, on the newest `--share` of the older part, by a model trained on the rest of it.
    #[arg(long, value_name = "SHARE")]
    agree: Option<f64>,
    /// Also report per value of this `meta` column (repeatable).
    #[arg(long = "slice", value_name = "COLUMN")]
    slices: Vec<String>,
    /// Also read a dataset marked `synthetic: false`, as `tot eval --allow-real` does.
    #[arg(long)]
    allow_real: bool,
}

/// A model's answers to the held-out examples.
struct Answers {
    name: String,
    margins: Vec<f64>,
    threshold: f64,
    /// The least probability of a confident answer; `None` if no answer counts as confident.
    confidence: Option<f64>,
}

/// Whether the answer that `margin` gives agrees with the example's label, and its probability.
fn answer(margin: f64, threshold: f64, ex: &Example, positive: &str) -> (bool, f64) {
    let (yes, p) = (margin >= threshold, logistic(margin));
    (yes == (ex.label == positive), if yes { p } else { 1.0 - p })
}

/// The older part of `lines` and its newest `share`. Examples as new as the oldest of the newest go
/// with them, so that no moment is on both sides.
fn split<'a>(lines: &[Numbered<'a>], by: &str, share: f64) -> anyhow::Result<(Vec<Numbered<'a>>, Vec<Numbered<'a>>)> {
    let mut sorted = lines.to_vec();
    let when = |(_, ex): &Numbered<'a>| ex.meta.get(by);
    sorted.sort_by_key(when);
    let count = sorted.len() as f64 * share;
    let from = (0..sorted.len()).find(|i| (sorted.len() - i) as f64 <= (count + ROUNDING).max(1.0)).unwrap_or(0);
    let edge = sorted.get(from).and_then(when);
    let held = sorted.split_off(sorted.partition_point(|l| when(l) < edge));
    ensure!(!sorted.is_empty(), "no example is older than the newest {}: {by:?} doesn't tell them apart", held.len());
    Ok((sorted, held))
}

/// The margins on `held` of the model that `recipe` gives on `older`. A text with no term the model
/// knows gets the share of positive labels in `older` as its probability.
fn margins(recipe: &Recipe, ds: &Dataset, older: &[Numbered<'_>], held: &[Numbered<'_>]) -> anyhow::Result<Vec<f64>> {
    let (model, ..) = train::train(recipe, ds, older)?;
    let model = eval::model_from(&model.to_json()?, "the trained model", ds.manifest().schema.as_ref())?;
    let mut margins = Vec::with_capacity(held.len());
    for (line, ex) in held {
        margins.push(match model.margin(ex) {
            Err(e) if matches!(e.downcast_ref(), Some(EvalError::NoKnownTerms)) => log_odds(older, &recipe.positive),
            margin => margin.with_context(|| eval::name_of(ds, *line, ex))?,
        });
    }
    Ok(margins)
}

/// The log odds of the positive label in `lines`, which hold both.
fn log_odds(lines: &[Numbered<'_>], positive: &str) -> f64 {
    let yes = lines.iter().filter(|(_, ex)| ex.label == positive).count();
    ln(yes as f64 / (lines.len() - yes) as f64)
}

/// The lowest confidence at which `agree` of the answers at least so confident agree, with
/// [`LEAST_ANSWERS`] or more of them. It is halfway to the next less confident answer, or 0 if there is
/// none: a model trained again gives slightly other probabilities, and one just at the edge would
/// lose every answer that sits there.
fn choose(mut answers: Vec<(bool, f64)>, agree: f64) -> Option<f64> {
    answers.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut right = 0_usize;
    let mut lowest = None;
    for (i, (agrees, p)) in answers.iter().enumerate() {
        right += usize::from(*agrees);
        let count = i + 1;
        let next = answers.get(count).map(|next| next.1);
        if next != Some(*p) && count >= LEAST_ANSWERS && right as f64 + ROUNDING >= agree * count as f64 {
            lowest = Some(next.map_or(0.0, |next| f64::midpoint(*p, next)));
        }
    }
    lowest
}

pub(crate) fn run(a: Args) -> anyhow::Result<()> {
    ensure!(a.share > 0.0 && a.share < 1.0, "--share must be above 0 and below 1, not {}", a.share);
    for (flag, value) in [("--confidence", a.confidence), ("--agree", a.agree.unwrap_or(1.0))] {
        ensure!(value > 0.0 && value <= 1.0, "{flag} must be above 0 and at most 1, not {value}");
    }
    let recipes = a.recipes.iter().map(|path| Recipe::read(path)).collect::<anyhow::Result<Vec<_>>>()?;
    let ds = eval::load_dataset(&a.dataset, a.allow_real)?;
    for (recipe, path) in recipes.iter().zip(&a.recipes) {
        recipe.check(&ds).with_context(|| format!("recipe {}", path.display()))?;
    }
    if !ds.manifest().provenance.synthetic {
        eval::refuse_context_slices(&a.slices)?;
    }
    let Some(positive) = recipes.first().map(|r| r.positive.as_str()) else { return Ok(()) };
    ensure!(recipes.iter().all(|r| r.positive == positive), "the recipes don't all have the positive label {positive:?}");

    let lines: Vec<Numbered<'_>> = (1..).zip(ds.examples()).collect();
    if let Some((line, ex)) = lines.iter().find(|(_, ex)| !ex.meta.contains_key(&a.by)) {
        bail!("{} has no {:?} in its meta", eval::name_of(&ds, *line, ex), a.by);
    }
    if let Some(column) = a.slices.iter().find(|s| !lines.iter().any(|(_, ex)| ex.meta.contains_key(*s))) {
        bail!("--slice {column}: no example has {column:?} in its meta");
    }
    let (older, held) = split(&lines, &a.by, a.share)?;
    let most = log_odds(&older, positive);
    ensure!(most.is_finite(), "need examples labeled {positive:?} and examples labeled otherwise among the {} older ones", older.len());
    let mut all = vec![Answers {
        name: "baseline".to_owned(),
        margins: vec![most; held.len()],
        threshold: 0.0,
        confidence: a.agree.is_none().then_some(a.confidence),
    }];
    for (recipe, path) in recipes.iter().zip(&a.recipes) {
        let named = || format!("recipe {}", path.display());
        let threshold = recipe.margin_threshold;
        let confidence = match a.agree {
            None => Some(a.confidence),
            Some(agree) => {
                let choosing =
                    || format!("--agree: training on the older part of the {} older examples to choose a confidence", older.len());
                let (oldest, next) = split(&older, &a.by, a.share).with_context(choosing)?;
                let found = margins(recipe, &ds, &oldest, &next).with_context(choosing).with_context(named)?;
                choose(found.iter().zip(&next).map(|(m, (_, ex))| answer(*m, threshold, ex, positive)).collect(), agree)
            }
        };
        let margins = margins(recipe, &ds, &older, &held).with_context(named)?;
        all.push(Answers { name: path.display().to_string(), margins, threshold, confidence });
    }

    println!("dataset:  {}", ds.id());
    println!("positive: {positive}");
    println!("trained on the {} older examples, scored on the {} newest by {:?}", older.len(), held.len(), a.by);
    print(&all, &held, positive, "all", |_| true)?;
    for column in &a.slices {
        let values: BTreeSet<Option<&String>> = held.iter().map(|(_, ex)| ex.meta.get(column)).collect();
        for value in values {
            let name = value.map_or_else(|| format!("{column} missing"), |v| format!("{column}={v:?}"));
            print(&all, &held, positive, &name, |ex| ex.meta.get(column) == value)?;
        }
    }
    println!("\nreliability (p is the model's probability of {positive:?})");
    for answers in all.iter().skip(1) {
        println!("  {}", answers.name);
        for b in metrics(answers, &held, positive, |_| true)?.calibration.bins.iter().filter(|b| b.count > 0) {
            let (p, seen) = (b.mean_predicted.unwrap_or_default(), b.observed_rate.unwrap_or_default());
            println!("    p {:.1} to {:.1}  n {:>5}  mean p {p:.3}  observed {seen:.3}", b.lower, b.upper, b.count);
        }
    }
    Ok(())
}

fn metrics(answers: &Answers, held: &[Numbered<'_>], positive: &str, among: impl Fn(&Example) -> bool) -> anyhow::Result<Metrics> {
    let rows = answers.margins.iter().zip(held).filter(|(_, (_, ex))| among(ex));
    let rows: Vec<Row<'_>> = rows.map(|(m, (_, ex))| Row::new(*m, &ex.label, &ex.meta)).collect();
    Ok(metrics::report(&rows, &Config::new("", "", positive, answers.threshold))?.all)
}

/// Prints one line of numbers for each model, on the held-out examples `among` picks. The first is
/// the baseline.
fn print(all: &[Answers], held: &[Numbered<'_>], positive: &str, name: &str, among: impl Fn(&Example) -> bool) -> anyhow::Result<()> {
    let right_of = |answers: &Answers| -> Vec<(bool, f64)> {
        let each = answers.margins.iter().zip(held).filter(|(_, (_, ex))| among(ex));
        each.map(|(m, (_, ex))| answer(*m, answers.threshold, ex, positive)).collect()
    };
    let Some(base) = all.first().map(right_of) else { return Ok(()) };
    let percent = |part: usize, of: usize| if of == 0 { "-".to_owned() } else { format!("{:.1}%", 100.0 * part as f64 / of as f64) };
    println!("\n{name}: {} held out", base.len());
    println!(
        "  {:>7}  {:>9}  {:>6}  {:>6}  {:>6}  {:>9}  {:>7}  {:>8}",
        "agrees", "gain", "noise", "AUC", "Brier", "confident", "covers", "of those"
    );
    for answers in all {
        let found = right_of(answers);
        let m = metrics(answers, held, positive, &among)?;
        let right = found.iter().filter(|(agrees, _)| *agrees).count();
        // Only the examples that one of the two gets right and the other wrong can make a difference;
        // were each as likely to go either way, 95% of the differences would be within this.
        let gained = found.iter().zip(&base).filter(|(new, old)| new.0 && !old.0).count();
        let lost = found.iter().zip(&base).filter(|(new, old)| !new.0 && old.0).count();
        let count = found.len() as f64;
        let gain = 100.0 * (gained as f64 - lost as f64) / count;
        let noise = 100.0 * 1.96 * ((gained + lost) as f64).sqrt() / count;
        let sure: Vec<bool> =
            found.iter().filter(|(_, p)| answers.confidence.is_some_and(|c| *p >= c)).map(|(agrees, _)| *agrees).collect();
        println!(
            "  {:>7}  {:>9}  {:>6}  {:>6}  {:>6}  {:>9}  {:>7}  {:>8}  {}",
            percent(right, found.len()),
            format!("{gain:+.1}"),
            format!("{noise:.1}"),
            m.roc.auc.map_or("-".to_owned(), |v| format!("{v:.3}")),
            m.calibration.brier.map_or("-".to_owned(), |v| format!("{v:.3}")),
            answers.confidence.map_or("none".to_owned(), |c| format!("{c:.3}")),
            percent(sure.len(), found.len()),
            percent(sure.iter().filter(|agrees| **agrees).count(), sure.len()),
            answers.name
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tot_core::dataset::{Limits, parse_examples};

    fn examples(times: &[&str]) -> Vec<Example> {
        let line = |(i, t): (usize, &&str)| format!("{{\"id\":\"{i}\",\"input\":\"x\",\"label\":\"a\",\"meta\":{{\"t\":\"{t}\"}}}}\n");
        let lines: String = times.iter().enumerate().map(line).collect();
        parse_examples(lines.as_bytes(), &["a".to_owned()], &Limits::default()).expect("examples")
    }

    /// The newest go to the held-out part whatever the file's order, and a moment is never split.
    #[test]
    fn the_newest_are_held_out_and_no_moment_is_split() {
        let parts = |times: &[&str], share: f64| {
            let all = examples(times);
            let lines: Vec<Numbered<'_>> = (1..).zip(&all).collect();
            split(&lines, "t", share)
                .map(|(a, b)| (a.iter().map(|l| l.0).collect::<Vec<_>>(), b.iter().map(|l| l.0).collect::<Vec<_>>()))
                .ok()
        };
        assert_eq!(parts(&["3", "1", "2", "5", "4"], 0.4), Some((vec![2, 3, 1], vec![5, 4])));
        assert_eq!(parts(&["1", "2", "3", "3", "3"], 0.2), Some((vec![1, 2], vec![3, 4, 5])));
        assert_eq!(parts(&["1", "2"], 0.1), Some((vec![1], vec![2])), "one at least");
        assert_eq!(parts(&["1", "1"], 0.5), None);
        let hundred: Vec<String> = (100..200).map(|i| i.to_string()).collect();
        let hundred: Vec<&str> = hundred.iter().map(String::as_str).collect();
        assert_eq!(parts(&hundred, 0.29).map(|(_, held)| held.len()), Some(29));
    }

    /// The lowest confidence that is good enough, though a higher one is not; none when none is, or
    /// when too few answers say so.
    #[test]
    fn a_confidence_is_chosen_from_enough_answers() {
        let mut answers = vec![(true, 0.9); 18];
        answers.extend([(false, 0.95), (false, 0.8), (true, 0.8), (false, 0.6)]);
        assert_eq!(choose(answers.clone(), 0.91), None, "from 0.8 up 19 of 21 agree, and no 20 or more do better");
        assert_eq!(choose(answers.clone(), 0.9), Some(f64::midpoint(0.8, 0.6)), "both answers at 0.8 count");
        assert_eq!(choose(answers, 0.86), Some(0.0), "every answer will do");
        assert_eq!(choose((0..100).map(|i| (i < 55, 0.9)).collect(), 0.55), Some(0.0), "55 of 100 is 0.55");
        assert_eq!(choose(vec![(true, 0.9); 19], 0.5), None);
    }
}
