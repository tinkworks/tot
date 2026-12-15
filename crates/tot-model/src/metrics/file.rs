//! The eval report file and the baseline (docs/evals.md, "Report files and baselines").
//!
//! A [`ReportFile`] is a [`Report`] in an envelope that says when and from which commit it was
//! made, and whether the model had uncommitted changes. The report inside depends only on the
//! model, the dataset and the flags, to the bit; the envelope's `date`, `commit` and `dirty` are the
//! only fields that change from run to run, and each is one line of the file.
//! [`ReportFile::to_json`] writes pretty JSON with every object's keys sorted, one value per line,
//! so changing one metric changes one line of a diff (a curve point is an array element: a change
//! in how many there are changes several lines).
//!
//! The files live in the model's eval directory ([`dir_for`]): [`REPORT_FILE`], the last report
//! written, and [`BASELINE_FILE`], the last one accepted.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::{REPORT_VERSION, Report};
use crate::id::ID_PREFIX;

/// The `format` of the report file this code reads and writes. Any change a reader of format 1
/// would misread is a new format; the report inside has its own [`Report::version`].
pub const FILE_FORMAT: u32 = 1;

/// The last report written, in the model's eval directory.
pub const REPORT_FILE: &str = "report.json";

/// The last report accepted, in the model's eval directory.
pub const BASELINE_FILE: &str = "baseline.json";

/// The largest report file read back. A report holds one curve point per distinct margin, so a
/// large dataset makes a large file; 256 MiB is far above any dataset tot reads.
pub const MAX_FILE_BYTES: u64 = 256 << 20;

/// An eval report with when and where it was made.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ReportFile {
    /// [`FILE_FORMAT`].
    pub format: u32,
    /// When the report was made, UTC, `YYYY-MM-DDTHH:MM:SSZ`.
    pub date: String,
    /// The commit the model was evaluated at (40 or 64 lowercase hex digits), `None` when unknown.
    pub commit: Option<String>,
    /// Whether the model file had uncommitted changes when `commit` was read: `None` when that was
    /// not asked of git (the commit was named, or there is none).
    pub dirty: Option<bool>,
    /// The report, as `tot eval --format json` prints it.
    pub report: Report,
}

/// Why a report file was refused.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum FileError {
    #[error("not a report file: {0}")]
    Json(String),
    #[error("report file format {0} is not one this tot reads ({FILE_FORMAT})")]
    Format(u64),
    #[error("report version {0} is not one this tot reads ({REPORT_VERSION})")]
    ReportVersion(u32),
    #[error("the {which} id {value:?} is not `sha256:` and 64 lowercase hex digits")]
    BadId { which: &'static str, value: String },
    #[error("the date {0:?} is not UTC `YYYY-MM-DDTHH:MM:SSZ`")]
    BadDate(String),
    #[error("the commit {0:?} is not 40 or 64 lowercase hex digits")]
    BadCommit(String),
    #[error("the report holds a number that is not finite: {0}")]
    NotFinite(&'static str),
    #[error("it is for {which} {found}, not {expected}")]
    Mismatch { which: &'static str, found: String, expected: String },
}

impl ReportFile {
    /// `report`, made at `unix_secs` (seconds since the Unix epoch) from `commit`, with the model
    /// `dirty` or not. Refuses ids, a commit or a report version that [`ReportFile::parse`] would
    /// refuse, and a report with a number that is not finite (JSON has none: it would be written as
    /// `null`), so what is written reads back.
    pub fn new(report: Report, unix_secs: u64, commit: Option<String>, dirty: Option<bool>) -> Result<Self, FileError> {
        let file = Self { format: FILE_FORMAT, date: utc_date(unix_secs), commit, dirty, report };
        file.check()?;
        file.check_finite()?;
        Ok(file)
    }

    /// The file as pretty JSON, every object's keys sorted, ending in a newline. Numbers are the
    /// shortest decimal that reads back to the same `f64`, the same on every platform.
    pub fn to_json(&self) -> String {
        // These structs serialize to a `Value` without fail: string keys only, and every number
        // in a report is finite ([`ReportFile::new`] refuses one that is not).
        let mut v = serde_json::to_value(self).unwrap_or_default();
        v.sort_all_objects();
        let mut s = serde_json::to_string_pretty(&v).unwrap_or_default();
        s.push('\n');
        s
    }

    /// Reads a report file and checks it: the format first, so a newer file says so, then the
    /// shape, the report version, the ids, the date and the commit.
    pub fn parse(bytes: &[u8]) -> Result<Self, FileError> {
        let v: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| FileError::Json(e.to_string()))?;
        match v.get("format").and_then(serde_json::Value::as_u64) {
            Some(f) if f == u64::from(FILE_FORMAT) => {}
            Some(f) => return Err(FileError::Format(f)),
            None => return Err(FileError::Json("no `format` number".into())),
        }
        let file: Self = serde_json::from_value(v).map_err(|e| FileError::Json(e.to_string()))?;
        file.check()?;
        Ok(file)
    }

    /// Refuses a file whose report was made with another configuration than `other`'s: a
    /// different model, dataset version, positive label, threshold, costs or slices. Every
    /// difference is returned, as a [`FileError::Mismatch`] naming the field. A baseline is compared
    /// only with a report made the same way.
    ///
    /// # Errors
    /// Each field that differs.
    pub fn check_matches(&self, other: &Report) -> Result<(), Vec<FileError>> {
        let (a, b) = (&self.report, other);
        let mut out = Vec::new();
        let mut differ = |which: &'static str, same: bool, found: &dyn Fn() -> String, expected: &dyn Fn() -> String| {
            if !same {
                out.push(FileError::Mismatch { which, found: found(), expected: expected() });
            }
        };
        differ("model", a.model == b.model, &|| a.model.clone(), &|| b.model.clone());
        differ("dataset", a.dataset == b.dataset, &|| a.dataset.clone(), &|| b.dataset.clone());
        differ("positive label", a.positive_label == b.positive_label, &|| format!("{:?}", a.positive_label), &|| {
            format!("{:?}", b.positive_label)
        });
        let same_threshold = a.threshold.partial_cmp(&b.threshold) == Some(std::cmp::Ordering::Equal);
        differ("threshold", same_threshold, &|| a.threshold.to_string(), &|| b.threshold.to_string());
        differ("costs", a.costs == b.costs, &|| costs_text(a.costs.as_ref()), &|| costs_text(b.costs.as_ref()));
        differ("slices", slice_keys(a) == slice_keys(b), &|| slices_text(a), &|| slices_text(b));
        if out.is_empty() { Ok(()) } else { Err(out) }
    }

    /// Refuses a report with a number that JSON can't hold. The threshold and the costs come from
    /// the caller; any other number is a metric, and a non-finite one (a cost or count that
    /// overflowed) serializes as `null`, which a report that read back would not equal.
    fn check_finite(&self) -> Result<(), FileError> {
        let r = &self.report;
        if !r.threshold.is_finite() {
            return Err(FileError::NotFinite("the threshold"));
        }
        if let Some(c) = &r.costs
            && !(c.false_positive.is_finite() && c.false_negative.is_finite())
        {
            return Err(FileError::NotFinite("a cost"));
        }
        let back = serde_json::to_value(r).and_then(serde_json::from_value::<Report>);
        if back.ok().as_ref() != Some(r) {
            return Err(FileError::NotFinite("a metric (a cost total or a count overflowed)"));
        }
        Ok(())
    }

    fn check(&self) -> Result<(), FileError> {
        if self.report.version != REPORT_VERSION {
            return Err(FileError::ReportVersion(self.report.version));
        }
        for (which, value) in [("model", &self.report.model), ("dataset", &self.report.dataset)] {
            if !is_sha256_id(value) {
                return Err(FileError::BadId { which, value: value.chars().take(80).collect() });
            }
        }
        if !is_utc_date(&self.date) {
            return Err(FileError::BadDate(self.date.chars().take(40).collect()));
        }
        if let Some(c) = &self.commit
            && !is_commit(c)
        {
            return Err(FileError::BadCommit(c.chars().take(80).collect()));
        }
        Ok(())
    }
}

/// What the slices of `report` are, without their metrics.
fn slice_keys(report: &Report) -> Vec<(&String, &Option<String>)> {
    report.slices.iter().map(|s| (&s.column, &s.value)).collect()
}

fn costs_text(costs: Option<&super::Costs>) -> String {
    costs.map_or_else(|| "none".to_owned(), |c| format!("false positive {}, false negative {}", c.false_positive, c.false_negative))
}

/// The slice columns of `report` in order, and how many slices there are.
fn slices_text(report: &Report) -> String {
    let mut columns: Vec<&str> = Vec::new();
    for s in &report.slices {
        if !columns.contains(&s.column.as_str()) {
            columns.push(&s.column);
        }
    }
    if columns.is_empty() { "none".to_owned() } else { format!("{} ({} slices)", columns.join(", "), report.slices.len()) }
}

/// The eval directory of the model file at `model`: `.eval` appended to its whole file name, so a
/// dot in the name is part of it (`models/secret.json` → `models/secret.json.eval`, and `v1.2` and
/// `v1.3` stay apart as `v1.2.eval` and `v1.3.eval`).
#[must_use]
pub fn dir_for(model: &Path) -> PathBuf {
    // A path with no file name (`..`, `/`) is not a model; it gets the suffix whole.
    let mut dir = model.file_name().unwrap_or(model.as_os_str()).to_os_string();
    dir.push(".eval");
    if model.file_name().is_some() { model.with_file_name(dir) } else { PathBuf::from(dir) }
}

fn is_lower_hex(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_sha256_id(s: &str) -> bool {
    s.strip_prefix(ID_PREFIX).is_some_and(|h| h.len() == 64 && is_lower_hex(h))
}

/// A full git object name: SHA-1 (40) or SHA-256 (64), lowercase hex.
#[must_use]
pub fn is_commit(s: &str) -> bool {
    matches!(s.len(), 40 | 64) && is_lower_hex(s)
}

/// `YYYY-MM-DDTHH:MM:SSZ` with a real date and time of day: month 1-12, a day the month has
/// (February 29 only in a leap year), hour 0-23, minute and second 0-59.
fn is_utc_date(s: &str) -> bool {
    let b = s.as_bytes();
    let layout = b.len() == 20
        && b.iter().enumerate().all(|(i, &c)| match i {
            4 | 7 => c == b'-',
            10 => c == b'T',
            13 | 16 => c == b':',
            19 => c == b'Z',
            _ => c.is_ascii_digit(),
        });
    // The layout is ASCII, so every range below is a whole field.
    let field = |from: usize, to: usize| s.get(from..to).and_then(|f| f.parse::<u32>().ok());
    let (Some(year), Some(month), Some(day), Some(hour), Some(minute), Some(second)) =
        (field(0, 4), field(5, 7), field(8, 10), field(11, 13), field(14, 16), field(17, 19))
    else {
        return false;
    };
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return false,
    };
    layout && (1..=days).contains(&day) && hour < 24 && minute < 60 && second < 60
}

/// `unix_secs` as UTC `YYYY-MM-DDTHH:MM:SSZ` (proleptic Gregorian; Howard Hinnant's
/// `civil_from_days`). Years past 9999 are clamped to the last second of 9999.
#[must_use]
pub fn utc_date(unix_secs: u64) -> String {
    // 9999-12-31T23:59:59Z: keeps four year digits and every sum below in range.
    let secs = unix_secs.min(253_402_300_799);
    let (days, rem) = (secs / 86_400, secs % 86_400);
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z % 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tear_pbt::prelude::*;
    use tear_pbt::property;

    use super::super::{Config, Costs, Row, report};
    use super::*;

    const MODEL: &str = "sha256:e1af88531200e15485ee514ba1c1192ba693932e194202289e5409ed36ffab7f";
    const DATASET: &str = "sha256:a09649988c9df9e3356f8d70ea6497b566873d0f967be5c535a30c6555d269a9";
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    fn sample() -> ReportFile {
        let meta = BTreeMap::from([("source".to_owned(), "code".to_owned())]);
        let empty = BTreeMap::new();
        let rows = [Row::new(2.0, "yes", &meta), Row::new(0.5, "no", &meta), Row::new(-1.0, "yes", &empty), Row::new(-3.0, "no", &empty)];
        let cfg = Config::new(MODEL, DATASET, "yes", 0.0).with_costs(Costs::new(1.0, 5.0)).with_slices(vec!["source".into()]);
        ReportFile::new(report(&rows, &cfg).expect("report"), 1_765_800_000, Some(COMMIT.into()), Some(false)).expect("file")
    }

    #[test]
    fn dates_are_utc() {
        assert_eq!(utc_date(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_date(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc_date(1_765_800_000), "2025-12-15T12:00:00Z");
        assert_eq!(utc_date(4_107_542_399), "2100-02-28T23:59:59Z");
        assert_eq!(utc_date(u64::MAX), "9999-12-31T23:59:59Z");
    }

    /// Every object in `v`, at any depth, has its keys in order.
    fn sorted(v: &serde_json::Value) -> bool {
        match v {
            serde_json::Value::Object(m) => m.keys().is_sorted() && m.values().all(sorted),
            serde_json::Value::Array(a) => a.iter().all(sorted),
            _ => true,
        }
    }

    #[test]
    fn a_file_round_trips_and_its_keys_are_sorted() {
        let file = sample();
        let json = file.to_json();
        assert_eq!(ReportFile::parse(json.as_bytes()).expect("parse"), file);
        assert_eq!(ReportFile::parse(json.as_bytes()).expect("parse").to_json(), json);
        let top: Vec<&str> = json.lines().filter(|l| l.starts_with("  \"")).map(|l| l.trim().split('"').nth(1).unwrap_or("")).collect();
        assert_eq!(top, ["commit", "date", "dirty", "format", "report"]);
        let v: serde_json::Value = serde_json::from_str(&json).expect("json");
        assert!(sorted(&v), "{json}");
        // The report body is the deterministic part; `tot eval --format json` prints the same values.
        assert_eq!(serde_json::from_value::<Report>(v["report"].clone()).expect("report"), file.report);
    }

    /// Changing one metric changes one line, and so does a new date, commit or dirty flag.
    #[test]
    fn one_change_is_one_line() {
        let base = sample();
        let changed_lines = |other: &ReportFile| {
            let (a, b) = (base.to_json(), other.to_json());
            assert_eq!(a.lines().count(), b.lines().count());
            a.lines().zip(b.lines()).filter(|(x, y)| x != y).count()
        };
        let mut f = base.clone();
        f.report.all.precision = Some(0.25);
        assert_eq!(changed_lines(&f), 1, "precision");
        let mut f = base.clone();
        f.report.slices[0].metrics.roc.auc = Some(0.125);
        assert_eq!(changed_lines(&f), 1, "a slice's ROC AUC");
        let mut f = base.clone();
        f.report.all.confusion.true_positives += 1;
        assert_eq!(changed_lines(&f), 1, "a count");
        let mut f = base.clone();
        f.date = utc_date(1_765_900_000);
        assert_eq!(changed_lines(&f), 1, "the date");
        let mut f = base.clone();
        f.commit = Some("f".repeat(40));
        assert_eq!(changed_lines(&f), 1, "the commit");
        let mut f = base.clone();
        f.dirty = Some(true);
        assert_eq!(changed_lines(&f), 1, "dirty");
    }

    #[test]
    fn bad_files_are_refused() {
        let good: serde_json::Value = serde_json::from_str(&sample().to_json()).expect("json");
        let with = |path: &[&str], value: serde_json::Value| {
            let mut v = good.clone();
            let mut at = &mut v;
            for (i, key) in path.iter().enumerate() {
                if i + 1 == path.len() {
                    at[*key] = value.clone();
                } else {
                    at = &mut at[*key];
                }
            }
            ReportFile::parse(v.to_string().as_bytes())
        };
        assert_eq!(with(&["format"], 2.into()), Err(FileError::Format(2)));
        assert!(matches!(with(&["format"], "1".into()), Err(FileError::Json(_))));
        assert_eq!(with(&["report", "version"], 2.into()), Err(FileError::ReportVersion(2)));
        assert!(matches!(with(&["report", "model"], "sha256:abc".into()), Err(FileError::BadId { which: "model", .. })));
        assert!(matches!(with(&["report", "dataset"], MODEL.to_uppercase().into()), Err(FileError::BadId { which: "dataset", .. })));
        assert!(matches!(with(&["date"], "2025-12-15".into()), Err(FileError::BadDate(_))));
        assert!(matches!(with(&["date"], "2025-99-99T99:99:99Z".into()), Err(FileError::BadDate(_))));
        assert!(matches!(with(&["date"], "2025-02-29T00:00:00Z".into()), Err(FileError::BadDate(_))));
        assert!(with(&["date"], "2024-02-29T00:00:00Z".into()).is_ok());
        assert!(matches!(with(&["commit"], "abc123".into()), Err(FileError::BadCommit(_))));
        assert!(with(&["commit"], serde_json::Value::Null).is_ok(), "an unknown commit is null");
        assert!(matches!(with(&["report", "all"], serde_json::Value::Null), Err(FileError::Json(_))));
        assert!(matches!(ReportFile::parse(b"[]"), Err(FileError::Json(_))));
        assert!(matches!(ReportFile::parse(b""), Err(FileError::Json(_))));
    }

    #[test]
    fn a_baseline_is_for_one_model_dataset_and_configuration() {
        let file = sample();
        assert_eq!(file.check_matches(&file.report), Ok(()));
        let other = format!("sha256:{}", "0".repeat(64));
        let differs = |edit: &dyn Fn(&mut Report)| {
            let mut r = file.report.clone();
            edit(&mut r);
            file.check_matches(&r)
        };
        let mismatch = |which, found: &str, expected: &str| FileError::Mismatch { which, found: found.into(), expected: expected.into() };
        assert_eq!(differs(&|r| r.model.clone_from(&other)), Err(vec![mismatch("model", MODEL, &other)]));
        assert_eq!(differs(&|r| r.dataset.clone_from(&other)), Err(vec![mismatch("dataset", DATASET, &other)]));
        assert_eq!(differs(&|r| r.positive_label = "no".into()), Err(vec![mismatch("positive label", "\"yes\"", "\"no\"")]));
        assert_eq!(differs(&|r| r.threshold = 1.5), Err(vec![mismatch("threshold", "0", "1.5")]));
        assert_eq!(
            differs(&|r| r.costs = None),
            Err(vec![mismatch("costs", "false positive 1, false negative 5", "none")]),
            "a baseline with costs is not one without"
        );
        assert_eq!(differs(&|r| r.costs = Some(Costs::new(1.0, 6.0))).map_err(|e| e.len()), Err(1));
        assert_eq!(differs(&|r| r.slices.clear()), Err(vec![mismatch("slices", "source (2 slices)", "none")]));
        // Each field that differs is named, in this order.
        let all = differs(&|r| {
            r.model.clone_from(&other);
            r.threshold = -1.0;
            r.positive_label = "no".into();
        });
        let named: Vec<&str> = all
            .as_ref()
            .expect_err("differs")
            .iter()
            .filter_map(|e| if let FileError::Mismatch { which, .. } = e { Some(*which) } else { None })
            .collect();
        assert_eq!(named, ["model", "positive label", "threshold"]);
        // The date, the commit and whether the model was dirty are not configuration.
        let mut later = file.clone();
        (later.date, later.commit, later.dirty) = (utc_date(0), None, Some(true));
        assert_eq!(file.check_matches(&later.report), Ok(()));
    }

    #[test]
    fn dirty_is_a_flag_or_null() {
        let good: serde_json::Value = serde_json::from_str(&sample().to_json()).expect("json");
        let with = |dirty: Option<serde_json::Value>| {
            let mut v = good.clone();
            match dirty {
                Some(d) => v["dirty"] = d,
                None => {
                    v.as_object_mut().expect("object").remove("dirty");
                }
            }
            ReportFile::parse(v.to_string().as_bytes())
        };
        assert_eq!(with(Some(true.into())).expect("dirty").dirty, Some(true));
        assert_eq!(with(Some(serde_json::Value::Null)).expect("null").dirty, None);
        assert_eq!(with(None).expect("missing").dirty, None, "a missing flag is unknown");
        assert!(matches!(with(Some("yes".into())), Err(FileError::Json(_))));
        assert!(sample().to_json().contains("  \"dirty\": false,\n"));
    }

    #[test]
    fn new_refuses_what_parse_would() {
        let rep = sample().report;
        assert!(matches!(ReportFile::new(rep.clone(), 0, Some("HEAD".into()), None), Err(FileError::BadCommit(_))));
        let mut bad = rep;
        bad.model = "sha256:model".into();
        assert!(matches!(ReportFile::new(bad, 0, None, None), Err(FileError::BadId { which: "model", .. })));
    }

    #[test]
    fn the_eval_directory_is_next_to_the_model() {
        assert_eq!(dir_for(Path::new("models/secret.json")), Path::new("models/secret.json.eval"));
        assert_eq!(dir_for(Path::new("secret")), Path::new("secret.eval"));
    }

    /// A dot in a model's name is part of the name: `v1.2` and `v1.3` keep separate directories.
    #[test]
    fn dotted_model_names_keep_separate_directories() {
        assert_eq!(dir_for(Path::new("m/v1.2.json")), Path::new("m/v1.2.json.eval"));
        assert_eq!(dir_for(Path::new("m/v1.2")), Path::new("m/v1.2.eval"));
        assert_eq!(dir_for(Path::new("m/v1.3")), Path::new("m/v1.3.eval"));
        assert_ne!(dir_for(Path::new("m/v1.2")), dir_for(Path::new("m/v1.3")));
        assert_ne!(dir_for(Path::new("m/v1.2")), dir_for(Path::new("m/v1.2.json")));
        assert_eq!(dir_for(Path::new("model.tar.gz")), Path::new("model.tar.gz.eval"));
        assert_eq!(dir_for(Path::new(".hidden")), Path::new(".hidden.eval"));
    }

    #[test]
    fn dates_are_checked_for_range_as_well_as_layout() {
        for good in ["1970-01-01T00:00:00Z", "2024-02-29T23:59:59Z", "2000-02-29T00:00:00Z", "2025-12-31T12:30:45Z", "2025-04-30T00:00:00Z"]
        {
            assert!(is_utc_date(good), "{good}");
        }
        for bad in [
            "2025-99-99T99:99:99Z",
            "2025-00-10T00:00:00Z",
            "2025-13-01T00:00:00Z",
            "2025-01-00T00:00:00Z",
            "2025-01-32T00:00:00Z",
            "2025-04-31T00:00:00Z",
            "2025-02-29T00:00:00Z",
            "2100-02-29T00:00:00Z",
            "2024-02-30T00:00:00Z",
            "2025-01-01T24:00:00Z",
            "2025-01-01T00:60:00Z",
            "2025-01-01T00:00:60Z",
        ] {
            assert!(!is_utc_date(bad), "{bad}");
        }
        // Every date `utc_date` writes is one it reads, over leap days and the ends of months.
        for secs in [0, 86_399, 951_782_400, 951_868_800, 1_709_164_800, 1_765_800_000, 4_107_542_399, 253_402_300_799] {
            assert!(is_utc_date(&utc_date(secs)), "{secs}");
        }
    }

    #[test]
    fn a_report_with_a_number_that_is_not_finite_is_refused() {
        let mut rep = sample().report;
        rep.threshold = f64::INFINITY;
        assert!(ReportFile::new(rep, 0, None, None).is_err(), "an infinite threshold");
        let mut rep = sample().report;
        rep.costs = Some(Costs::new(f64::NAN, 1.0));
        assert!(ReportFile::new(rep, 0, None, None).is_err(), "a NaN cost");
        let mut rep = sample().report;
        rep.all.precision = Some(f64::INFINITY);
        assert!(ReportFile::new(rep, 0, None, None).is_err(), "an infinite metric");
        let mut rep = sample().report;
        rep.slices[0].metrics.roc.auc = Some(f64::NAN);
        assert!(ReportFile::new(rep, 0, None, None).is_err(), "a NaN metric in a slice");
    }

    /// Parsing mutated report files never panics: a refusal or a file that writes back as it read.
    #[test]
    fn mutated_files_never_panic() {
        let json = sample().to_json().into_bytes();
        let edit = (gens::usize_range(0..=4096), gens::u8_range(0..=255));
        property(gens::vec(gens::tuple(edit), 1..=4), |cx, edits: Vec<(usize, u8)>| {
            let mut bytes = json.clone();
            for (at, b) in edits {
                let at = at % bytes.len();
                bytes[at] = b;
            }
            match ReportFile::parse(&bytes) {
                Ok(f) => {
                    cx.collect("parsed");
                    prop_assert_eq!(ReportFile::parse(f.to_json().as_bytes()).as_ref(), Ok(&f));
                }
                Err(_) => cx.collect("refused"),
            }
        })
        .check();
    }
}
