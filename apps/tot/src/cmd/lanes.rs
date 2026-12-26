//! `tot lanes`: a dataset of lane outcomes from an orchestrator's own records
//! ([#115](https://github.com/tinkworks/tot/issues/115), docs/datasets.md#lane-records).
//!
//! Reads waaagh orchestrate's campaign state directories (`lanes.tsv`, `reviews.tsv`) and, when
//! given, a map from lane branches to pull requests made locally, and writes a dataset of records:
//! one example per lane, labeled whether a lane on the cheaper model merged with no fix-first
//! round. Everything stays on the machine: the tool reads only the files named on the command
//! line, makes no network call, and the dataset it writes says `synthetic: false`.
//!
//! A malformed row refuses the whole input, naming its file and line; `--skip-malformed` skips it
//! instead and still names it. Neither message quotes the row, which may be private.
#![deny(clippy::arithmetic_side_effects)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use tot_core::dataset::{self, Example, Examples, Limits, Manifest, Provenance};
use tot_core::record::{MAX_ITEMS, MAX_PATH, MAX_VOCABULARY, MAX_WORD, Record, Schema, Value};

/// A lane on the cheaper model whose pull request merged with no fix-first round.
pub(crate) const CLEAN: &str = "merged_clean";
/// A lane on the cheaper model that needed a fix round, or ended without merging.
pub(crate) const NOT_CLEAN: &str = "not_clean";
/// The records can't say: another model or none recorded, unfinished, or no pull request known.
pub(crate) const UNKNOWN: &str = "unknown";
/// Where the `unknown` rows go: not in the dataset, so no reader can take one for a negative.
pub(crate) const UNLABELED_FILE: &str = "unlabeled.jsonl";
/// The model the label is about.
const CHEAPER: &str = "sonnet";
/// Largest input file read.
const MAX_INPUT_BYTES: usize = 64 << 20;

#[derive(clap::Args)]
pub(crate) struct Args {
    /// A campaign state directory, named `<owner>__<repo>`, with `lanes.tsv` and `reviews.tsv`
    /// (either may be missing; repeatable).
    #[arg(long = "campaign", value_name = "DIR", required = true)]
    campaigns: Vec<PathBuf>,
    /// Lane branches to pull requests, one `repo<TAB>branch<TAB>pr<TAB>merged|closed|open` line
    /// each, made locally (repeatable).
    #[arg(long = "prs", value_name = "FILE")]
    prs: Vec<PathBuf>,
    /// Where to write the dataset: a directory that doesn't exist yet or is empty.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    /// Skip a malformed row instead of refusing the input; its file and line are still printed.
    #[arg(long)]
    skip_malformed: bool,
}

/// A file's text and the name used for it in messages.
#[derive(Clone, Debug)]
pub(crate) struct Text {
    pub(crate) name: String,
    pub(crate) body: String,
}

/// One campaign: its repository and the record files it has.
#[derive(Clone, Debug)]
pub(crate) struct Campaign {
    pub(crate) repo: String,
    pub(crate) lanes: Option<Text>,
    pub(crate) reviews: Option<Text>,
}

/// A row that doesn't parse: where, and why in words that don't quote it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Bad {
    pub(crate) file: String,
    pub(crate) line: usize,
    pub(crate) why: &'static str,
}

impl fmt::Display for Bad {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.file, self.line, self.why)
    }
}

/// How many lanes got each label.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Summary {
    pub(crate) rows: usize,
    /// Rows left out because a later row has the same branch; not in `rows`.
    pub(crate) repeated: usize,
    pub(crate) clean: usize,
    pub(crate) not_clean: usize,
    pub(crate) unknown: usize,
}

/// What [`build`] makes: the two files of the dataset, its summary and the rows it skipped.
#[derive(Debug)]
pub(crate) struct Built {
    pub(crate) manifest: String,
    /// The labeled examples only (`merged_clean`, `not_clean`): what `tot eval` and training read.
    pub(crate) examples: String,
    /// The `unknown` ones, kept apart: eval counts every label but the positive one as negative.
    pub(crate) unlabeled: String,
    pub(crate) summary: Summary,
    pub(crate) skipped: Vec<Bad>,
}

#[derive(Clone, Debug)]
struct Lane {
    line: usize,
    time: Option<String>,
    branch: String,
    issues: Option<usize>,
    files: Option<Vec<String>>,
    model: Option<&'static str>,
    /// An earlier row of the same branch names another model, or only one of them names any.
    mixed_models: bool,
    status: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Ship,
    FixFirst,
    Rethink,
    Incomplete,
    Fixing,
    Repairing,
    Repaired,
}

impl Verdict {
    fn parse(s: &str) -> Option<Verdict> {
        Some(match s {
            "ship" => Verdict::Ship,
            "fix-first" => Verdict::FixFirst,
            "rethink" => Verdict::Rethink,
            "incomplete" => Verdict::Incomplete,
            "fixing" => Verdict::Fixing,
            "repairing" => Verdict::Repairing,
            "repaired" => Verdict::Repaired,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Review {
    time: String,
    line: usize,
    pr: u64,
    verdict: String,
    head: Option<String>,
}

/// A pull request's review history, reduced to what the label needs.
#[derive(Clone, Debug, PartialEq, Eq)]
struct History {
    first: String,
    rows: usize,
    fix_round: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrState {
    Merged,
    Closed,
    Open,
}

impl PrState {
    fn as_str(self) -> &'static str {
        match self {
            PrState::Merged => "merged",
            PrState::Closed => "closed",
            PrState::Open => "open",
        }
    }
}

/// `YYYY-MM-DDTHH:MM[:SS[.fff]]Z`, the form the ledgers write.
fn is_iso(s: &str) -> bool {
    let b = s.as_bytes();
    let digits = |r: std::ops::Range<usize>| b.get(r).is_some_and(|d| d.iter().all(u8::is_ascii_digit));
    let at = |i: usize, c: u8| b.get(i) == Some(&c);
    let rest = s.get(11..s.len().saturating_sub(1)).unwrap_or("");
    s.len() >= 17
        && digits(0..4)
        && at(4, b'-')
        && digits(5..7)
        && at(7, b'-')
        && digits(8..10)
        && at(10, b'T')
        && s.ends_with('Z')
        && rest.len() >= 5
        && rest.bytes().all(|c| c.is_ascii_digit() || c == b':' || c == b'.')
}

/// Which model a lane's agent column names: `sonnet` or `opus` as a word, and not both.
fn model_of(agent: &str) -> Option<&'static str> {
    let lower = agent.to_ascii_lowercase();
    let words: BTreeSet<&str> = lower.split(|c: char| !c.is_ascii_alphanumeric()).collect();
    match (words.contains("sonnet"), words.contains("opus")) {
        (true, false) => Some(CHEAPER),
        (false, true) => Some("opus"),
        _ => None,
    }
}

fn empty_cell(s: &str) -> bool {
    matches!(s, "" | "-" | "none")
}

/// Numbered, non-blank, non-comment lines with their tab-separated columns.
fn rows(text: &str) -> impl Iterator<Item = (usize, Vec<&str>)> {
    text.split('\n').enumerate().filter_map(|(i, raw)| {
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        (!raw.trim().is_empty() && !raw.starts_with('#')).then(|| (i.saturating_add(1), raw.split('\t').collect()))
    })
}

/// `lanes.tsv`: `worktree branch issues files agent status`, or the same with an ISO time first or
/// (an older shape) last.
fn parse_lanes(file: &Text, bad: &mut Vec<Bad>) -> Vec<Lane> {
    let mut out = Vec::new();
    for (line, cols) in rows(&file.body) {
        let mut fail = |why| bad.push(Bad { file: file.name.clone(), line, why });
        let (time, cols) = match cols.len() {
            6 => (None, &cols[..]),
            7 if is_iso(cols[0]) => (Some(cols[0].to_owned()), &cols[1..]),
            7 if is_iso(cols[6]) => (Some(cols[6].to_owned()), &cols[..6]),
            7 => {
                fail("7 columns, and neither the first nor the last is an ISO time");
                continue;
            }
            _ => {
                fail("expected 6 tab-separated columns (worktree, branch, issues, files, agent, status)");
                continue;
            }
        };
        let [_worktree, branch, issues, files, agent, status] = cols else { continue };
        let issues = issues.trim();
        let issues = if empty_cell(issues) {
            None
        } else if issues.split(',').all(|n| n.trim().trim_start_matches('#').parse::<u64>().is_ok()) {
            Some(issues.split(',').count())
        } else {
            fail("issues is not a comma-separated list of issue numbers");
            continue;
        };
        let files = files.trim();
        let files = if empty_cell(files) {
            None
        } else {
            let list: Vec<String> = files.split(',').map(str::trim).filter(|f| !f.is_empty()).map(str::to_owned).collect();
            if list.iter().any(|f| f.len() > MAX_PATH || f.chars().any(char::is_control)) {
                fail("a file is longer than the record format allows or has a control character");
                continue;
            }
            if u32::try_from(list.len()).map_or(true, |n| n > MAX_ITEMS) {
                fail("more files than the record format allows");
                continue;
            }
            (!list.is_empty()).then_some(list)
        };
        let branch = branch.trim();
        if branch.is_empty() {
            fail("empty branch");
            continue;
        }
        out.push(Lane {
            line,
            time,
            branch: branch.to_owned(),
            issues,
            files,
            model: model_of(agent),
            mixed_models: false,
            status: status.trim().to_owned(),
        });
    }
    out
}

/// One lane per branch: its last row stands (the file is appended to), and remembers whether the
/// rows disagree on the model. A row whose branch is `-` or `none` is its own lane. `lanes` is one
/// file's, in order; also returns how many rows were left out.
fn one_per_branch(lanes: Vec<Lane>) -> (Vec<Lane>, usize) {
    let mut last: BTreeMap<String, usize> = BTreeMap::new();
    let mut out: Vec<Lane> = Vec::with_capacity(lanes.len());
    let mut repeated: usize = 0;
    for mut lane in lanes {
        if empty_cell(&lane.branch) {
            out.push(lane);
        } else if let Some(kept) = last.get(&lane.branch).and_then(|i| out.get_mut(*i)) {
            lane.mixed_models = kept.mixed_models || kept.model != lane.model;
            *kept = lane;
            repeated = repeated.saturating_add(1);
        } else {
            last.insert(lane.branch.clone(), out.len());
            out.push(lane);
        }
    }
    (out, repeated)
}

/// `reviews.tsv`: `iso pr verdict head note [session]`.
fn parse_reviews(file: &Text, bad: &mut Vec<Bad>) -> Vec<Review> {
    let mut out = Vec::new();
    for (line, cols) in rows(&file.body) {
        let mut fail = |why| bad.push(Bad { file: file.name.clone(), line, why });
        let [time, pr, verdict, head, ..] = cols[..] else {
            fail("expected 5 or 6 tab-separated columns (iso, pr, verdict, head, note, session)");
            continue;
        };
        if cols.len() > 6 {
            fail("expected 5 or 6 tab-separated columns (iso, pr, verdict, head, note, session)");
            continue;
        }
        if !is_iso(time) {
            fail("the time is not ISO 8601 (YYYY-MM-DDTHH:MM:SSZ)");
            continue;
        }
        let Ok(pr) = pr.trim_start_matches('#').parse::<u64>() else {
            fail("the pull request is not a number");
            continue;
        };
        if Verdict::parse(verdict).is_none() {
            fail("unknown verdict (ship, fix-first, rethink, incomplete, fixing, repairing, repaired)");
            continue;
        }
        let head = match head {
            "-" | "" => None,
            h if (7..=64).contains(&h.len()) && h.bytes().all(|c| c.is_ascii_hexdigit()) => Some(h.to_ascii_lowercase()),
            _ => {
                fail("the head is not `-` or a commit hash");
                continue;
            }
        };
        out.push(Review { time: time.to_owned(), line, pr, verdict: verdict.to_owned(), head });
    }
    out
}

/// The commit `head` names among `heads`, all of one pull request's: the longest head it is a
/// prefix of (one commit may be named short in one row and in full in another). `None` when it is a
/// prefix of two different commits, so which one it names can't be told.
fn commit_of<'a>(head: &'a str, heads: &BTreeSet<&'a str>) -> Option<&'a str> {
    let longest = heads.iter().copied().filter(|h| h.starts_with(head)).max_by_key(|h| h.len()).unwrap_or(head);
    heads.iter().all(|h| !h.starts_with(head) || longest.starts_with(h)).then_some(longest)
}

/// Each pull request's history. Rows repeated exactly count once. Per head, the latest verdict
/// stands (a `ship` after a `fix-first` on the same head reverses it); a fix round is a head whose
/// standing verdict is `fix-first` or `rethink`, or any `fixing`, `repairing` or `repaired` row
/// (a fix or repair pass ran, whatever the head), or a `fix-first` or `rethink` with no head or with
/// a short one that fits two commits ([`commit_of`]).
fn histories(mut reviews: Vec<Review>) -> BTreeMap<u64, History> {
    reviews.sort();
    let mut by_pr: BTreeMap<u64, Vec<Review>> = BTreeMap::new();
    for r in reviews {
        by_pr.entry(r.pr).or_default().push(r);
    }
    by_pr
        .into_iter()
        .map(|(pr, list)| {
            let distinct: BTreeSet<(&str, &str, Option<&str>)> =
                list.iter().map(|r| (r.time.as_str(), r.verdict.as_str(), r.head.as_deref())).collect();
            let heads: BTreeSet<&str> = list.iter().filter_map(|r| r.head.as_deref()).collect();
            let mut standing: BTreeMap<&str, Verdict> = BTreeMap::new();
            let mut pass = false;
            for r in &list {
                let v = Verdict::parse(&r.verdict).unwrap_or(Verdict::Incomplete);
                if matches!(v, Verdict::Fixing | Verdict::Repairing | Verdict::Repaired) {
                    pass = true;
                } else if let Some(commit) = r.head.as_deref().and_then(|h| commit_of(h, &heads)) {
                    standing.insert(commit, v);
                } else if matches!(v, Verdict::FixFirst | Verdict::Rethink) {
                    // No one commit: nothing ties a later `ship` to the same one, so it stands.
                    pass = true;
                }
            }
            let fix_round = pass || standing.values().any(|v| matches!(v, Verdict::FixFirst | Verdict::Rethink));
            let first = list.first().map(|r| r.time.clone()).unwrap_or_default();
            (pr, History { first, rows: distinct.len(), fix_round })
        })
        .collect()
}

/// The branch map: `repo branch pr state`.
fn parse_prs(file: &Text, map: &mut BTreeMap<(String, String), (u64, PrState)>, bad: &mut Vec<Bad>) {
    for (line, cols) in rows(&file.body) {
        let mut fail = |why| bad.push(Bad { file: file.name.clone(), line, why });
        let [repo, branch, pr, state] = cols[..] else {
            fail("expected 4 tab-separated columns (repo, branch, pr, state)");
            continue;
        };
        let Ok(pr) = pr.trim_start_matches('#').parse::<u64>() else {
            fail("the pull request is not a number");
            continue;
        };
        let state = match state.trim().to_ascii_lowercase().as_str() {
            "merged" => PrState::Merged,
            "closed" => PrState::Closed,
            "open" => PrState::Open,
            _ => {
                fail("the state is not merged, closed or open");
                continue;
            }
        };
        if repo.is_empty() || branch.is_empty() {
            fail("empty repository or branch");
            continue;
        }
        if map.insert((repo.to_owned(), branch.to_owned()), (pr, state)).is_some() {
            fail("this repository's branch is mapped twice");
        }
    }
}

/// The label of one lane and why, from its model, its status and its pull request if known.
fn label(lane: &Lane, pr: Option<(PrState, Option<&History>)>) -> (&'static str, &'static str) {
    if lane.mixed_models {
        return (UNKNOWN, "the branch's rows disagree on the model");
    }
    match lane.model {
        None => return (UNKNOWN, "no model recorded"),
        Some(m) if m != CHEAPER => return (UNKNOWN, "not the cheaper model"),
        Some(_) => {}
    }
    match pr {
        Some((PrState::Merged, Some(h))) if h.fix_round => (NOT_CLEAN, "merged after a fix round"),
        Some((PrState::Merged, Some(_))) => (CLEAN, "merged with no fix round"),
        Some((PrState::Merged, None)) => (UNKNOWN, "merged with no review rows"),
        Some((PrState::Closed, _)) => (NOT_CLEAN, "pull request closed unmerged"),
        Some((PrState::Open, _)) => (UNKNOWN, "pull request still open"),
        None => match lane.status.as_str() {
            "abandoned" | "closed" => (NOT_CLEAN, "lane ended unmerged"),
            "merged" | "done" => (UNKNOWN, "no pull request for the lane"),
            _ => (UNKNOWN, "lane not finished"),
        },
    }
}

/// A path's top-level part: up to its first `/` included, or all of it.
fn top(path: &str) -> &str {
    path.find('/').and_then(|i| path.get(..=i)).unwrap_or(path)
}

fn schema(repos: &BTreeSet<String>, prefixes: &[String]) -> anyhow::Result<Schema> {
    let mut fields = vec![
        serde_json::json!({"name": "repository", "type": "category", "values": repos, "encoding": "one_hot"}),
        serde_json::json!({"name": "issues", "type": "number"}),
        serde_json::json!({"name": "file_count", "type": "number"}),
    ];
    if !prefixes.is_empty() {
        fields.push(serde_json::json!({"name": "files", "type": "paths", "prefixes": prefixes, "max": MAX_ITEMS}));
    }
    let spec = serde_json::json!({"name": "lane_outcome", "version": 1, "fields": fields});
    Schema::parse(&spec.to_string()).map_err(|e| anyhow::anyhow!("the lane schema: {e}"))
}

fn count(n: usize) -> Option<Value> {
    u32::try_from(n).ok().and_then(|n| Value::number(f64::from(n)))
}

/// The prefixes of the `files` field: the most common top-level parts of the lanes' files, at
/// most [`MAX_VOCABULARY`], sorted.
fn prefixes_of(lanes: &[(String, Lane)]) -> Vec<String> {
    let mut tops: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, l) in lanes {
        for f in l.files.iter().flatten() {
            let n = tops.entry(top(f)).or_default();
            *n = n.saturating_add(1);
        }
    }
    let mut ranked: Vec<(&str, usize)> = tops.into_iter().filter(|(p, _)| p.len() <= MAX_WORD).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let mut prefixes: Vec<String> = ranked.into_iter().take(MAX_VOCABULARY).map(|(p, _)| p.to_owned()).collect();
    prefixes.sort();
    prefixes
}

/// One lane's example: its record, its label and, in `meta`, what the label was read from.
fn example_of(
    repo: &str,
    lane: &Lane,
    pr: Option<(u64, PrState)>,
    hist: Option<&History>,
    label: &str,
    why: &str,
    with_files: bool,
) -> Example {
    let mut record = Record::new().with("repository", Value::Category(repo.to_owned()));
    if let Some(v) = lane.issues.and_then(count) {
        record.insert("issues", v);
    }
    if let Some(files) = &lane.files {
        if let Some(v) = count(files.len()) {
            record.insert("file_count", v);
        }
        if with_files {
            record.insert("files", Value::paths(files.iter().cloned()));
        }
    }
    let mut meta = BTreeMap::new();
    meta.insert("model".to_owned(), lane.model.unwrap_or(UNKNOWN).to_owned());
    meta.insert("repository".to_owned(), repo.to_owned());
    meta.insert("status".to_owned(), lane.status.clone());
    meta.insert("why".to_owned(), why.to_owned());
    if let Some(t) = &lane.time {
        meta.insert("lane_time".to_owned(), t.clone());
    }
    if let Some((n, s)) = pr {
        meta.insert("pr".to_owned(), n.to_string());
        meta.insert("pr_state".to_owned(), s.as_str().to_owned());
    }
    if let Some(h) = hist {
        meta.insert("first_review".to_owned(), h.first.clone());
        meta.insert("review_rows".to_owned(), h.rows.to_string());
        meta.insert("fix_round".to_owned(), if h.fix_round { "yes" } else { "no" }.to_owned());
    }
    Example { id: format!("{repo}:{}", lane.line), input: None, record: Some(record), label: label.to_owned(), meta }
}

/// Builds the dataset from records already read. Refuses the first malformed row unless
/// `skip_malformed`; then every skipped row is in [`Built::skipped`].
pub(crate) fn build(campaigns: &[Campaign], prs: &[Text], skip_malformed: bool) -> anyhow::Result<Built> {
    let mut bad = Vec::new();
    let mut pr_map = BTreeMap::new();
    for f in prs {
        parse_prs(f, &mut pr_map, &mut bad);
    }
    let mut repos = BTreeSet::new();
    let mut lanes: Vec<(String, Lane)> = Vec::new();
    let mut summary = Summary::default();
    let mut history: BTreeMap<(String, u64), History> = BTreeMap::new();
    for c in campaigns {
        if c.repo.is_empty() || c.repo.len() > MAX_WORD || c.repo.chars().any(char::is_control) {
            bail!("campaign repository name must be 1 to {MAX_WORD} bytes without control characters");
        }
        if !repos.insert(c.repo.clone()) {
            bail!("a campaign's repository is given twice");
        }
        if let Some(f) = &c.lanes {
            let (kept, repeated) = one_per_branch(parse_lanes(f, &mut bad));
            summary.repeated = summary.repeated.saturating_add(repeated);
            lanes.extend(kept.into_iter().map(|l| (c.repo.clone(), l)));
        }
        if let Some(f) = &c.reviews {
            for (pr, h) in histories(parse_reviews(f, &mut bad)) {
                history.insert((c.repo.clone(), pr), h);
            }
        }
    }
    if let Some(first) = bad.first().filter(|_| !skip_malformed) {
        bail!("{first} (pass --skip-malformed to skip such rows)");
    }
    if repos.is_empty() || repos.len() > MAX_VOCABULARY {
        bail!("give 1 to {MAX_VOCABULARY} campaigns, not {}", repos.len());
    }
    let prefixes = prefixes_of(&lanes);
    let schema = schema(&repos, &prefixes)?;

    lanes.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.line.cmp(&b.1.line)));
    let mut latest = String::new();
    let mut examples = Vec::with_capacity(lanes.len());
    let mut unlabeled = Vec::new();
    for (repo, lane) in &lanes {
        let pr = pr_map.get(&(repo.clone(), lane.branch.clone())).copied();
        let hist = pr.and_then(|(n, _)| history.get(&(repo.clone(), n)));
        let (label, why) = label(lane, pr.map(|(_, s)| (s, hist)));
        let example = example_of(repo, lane, pr, hist, label, why, !prefixes.is_empty());
        if let Some(t) = &lane.time {
            latest = latest.max(t.clone());
        }
        let counter = match label {
            CLEAN => &mut summary.clean,
            NOT_CLEAN => &mut summary.not_clean,
            _ => &mut summary.unknown,
        };
        *counter = counter.saturating_add(1);
        if label == UNKNOWN {
            unlabeled.push(example);
        } else {
            examples.push(example);
        }
    }
    summary.rows = lanes.len();
    for h in history.values() {
        latest = latest.max(h.first.clone());
    }
    let mut manifest = Manifest {
        format: dataset::FORMAT,
        name: "lane-outcome".to_owned(),
        version: "1.0.0".to_owned(),
        description:
            "Lanes of an orchestrator: did a lane on the cheaper model merge with no fix-first round? Private, made locally by `tot lanes`."
                .to_owned(),
        labels: vec![CLEAN.to_owned(), NOT_CLEAN.to_owned()],
        provenance: Provenance {
            source: "tot lanes: orchestrate lane and review records, read locally".to_owned(),
            synthetic: false,
            license: "private: not for redistribution".to_owned(),
            labeled_by: "tot lanes (docs/datasets.md#lane-records)".to_owned(),
            created: latest.get(..10).unwrap_or("unknown").to_owned(),
        },
        schema: Some(schema),
        examples: Examples { file: "examples.jsonl".to_owned(), count: u64::try_from(examples.len())?, id: String::new() },
    };
    manifest.examples.id = dataset::version_id(&manifest, &examples);
    let mut lines = String::new();
    for e in &examples {
        lines.push_str(&serde_json::to_string(e)?);
        lines.push('\n');
    }
    let mut other = String::new();
    for e in &unlabeled {
        other.push_str(&serde_json::to_string(e)?);
        other.push('\n');
    }
    let mut text = serde_json::to_string_pretty(&manifest)?;
    text.push('\n');
    Ok(Built { manifest: text, examples: lines, unlabeled: other, summary, skipped: if skip_malformed { bad } else { Vec::new() } })
}

/// The limits the tool reads its own output back with: private data, so not synthetic.
pub(crate) fn private_limits() -> Limits {
    Limits { require_synthetic: false, ..Limits::default() }
}

fn read_text(path: &Path) -> anyhow::Result<Option<Text>> {
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mut buf = Vec::new();
    file.take(u64::try_from(MAX_INPUT_BYTES)?.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("reading {}", path.display()))?;
    if buf.len() > MAX_INPUT_BYTES {
        bail!("{} is larger than {MAX_INPUT_BYTES} bytes", path.display());
    }
    let body = String::from_utf8(buf).with_context(|| format!("{} is not UTF-8", path.display()))?;
    Ok(Some(Text { name: path.display().to_string(), body }))
}

/// A campaign directory's repository: its name with the first `__` read as `/`.
fn repo_of(dir: &Path) -> anyhow::Result<String> {
    let name = dir.file_name().and_then(|n| n.to_str()).with_context(|| format!("{} has no UTF-8 name", dir.display()))?;
    Ok(name.replacen("__", "/", 1))
}

pub(crate) fn run(args: Args) -> anyhow::Result<()> {
    let mut campaigns = Vec::new();
    for dir in &args.campaigns {
        if !dir.is_dir() {
            bail!("{} is not a directory", dir.display());
        }
        campaigns.push(Campaign {
            repo: repo_of(dir)?,
            lanes: read_text(&dir.join("lanes.tsv"))?,
            reviews: read_text(&dir.join("reviews.tsv"))?,
        });
    }
    let mut prs = Vec::new();
    for p in &args.prs {
        prs.push(read_text(p)?.with_context(|| format!("{} not found", p.display()))?);
    }
    let built = build(&campaigns, &prs, args.skip_malformed)?;
    if args.out.exists() && std::fs::read_dir(&args.out).with_context(|| format!("reading {}", args.out.display()))?.next().is_some() {
        bail!("{} is not empty", args.out.display());
    }
    super::write_atomic(&args.out.join("examples.jsonl"), built.examples.as_bytes())?;
    super::write_atomic(&args.out.join(dataset::MANIFEST_FILE), built.manifest.as_bytes())?;
    if !built.unlabeled.is_empty() {
        super::write_atomic(&args.out.join(UNLABELED_FILE), built.unlabeled.as_bytes())?;
    }
    let ds = dataset::load(&args.out, None, &private_limits()).context("reading the written dataset back")?;
    for b in &built.skipped {
        eprintln!("skipped {b}");
    }
    let s = built.summary;
    println!(
        "{} rows ({} {CLEAN}, {} {NOT_CLEAN}, {} {UNKNOWN} written to {UNLABELED_FILE}, not in the dataset), {} repeated branch rows left out, {} malformed rows skipped, dataset {}",
        s.rows,
        s.clean,
        s.not_clean,
        s.unknown,
        s.repeated,
        built.skipped.len(),
        ds.id()
    );
    Ok(())
}

#[cfg(test)]
mod props;

#[cfg(test)]
mod tests;
