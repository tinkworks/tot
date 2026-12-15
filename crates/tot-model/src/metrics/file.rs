//! The eval report file and the baseline (docs/evals.md, "Report files and baselines").
//!
//! A [`ReportFile`] is a [`Report`] in an envelope that says when and from which commit it was
//! made. The report inside depends only on the model, the dataset and the flags, to the bit; the
//! envelope's `date` and `commit` are the only fields that change from run to run, and each is one
//! line of the file. [`ReportFile::to_json`] writes pretty JSON with every object's keys sorted, one
//! value per line, so changing one metric changes one line of a diff.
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
    #[error("it is for {which} {found}, not {expected}")]
    Mismatch { which: &'static str, found: String, expected: String },
}

impl ReportFile {
    /// `report`, made at `unix_secs` (seconds since the Unix epoch) from `commit`. Refuses ids,
    /// a commit or a report version that [`ReportFile::parse`] would refuse, so what is written
    /// reads back.
    pub fn new(report: Report, unix_secs: u64, commit: Option<String>) -> Result<Self, FileError> {
        let file = Self { format: FILE_FORMAT, date: utc_date(unix_secs), commit, report };
        file.check()?;
        Ok(file)
    }

    /// The file as pretty JSON, every object's keys sorted, ending in a newline. Numbers are the
    /// shortest decimal that reads back to the same `f64`, the same on every platform.
    pub fn to_json(&self) -> String {
        // These structs serialize to a `Value` without fail: string keys only, and every number
        // in a report is finite.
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

    /// Refuses a file whose report is for another model or another dataset version than these.
    /// A baseline is compared only with a report of the same model on the same dataset.
    pub fn check_matches(&self, model: &str, dataset: &str) -> Result<(), FileError> {
        for (which, found, expected) in [("model", &self.report.model, model), ("dataset", &self.report.dataset, dataset)] {
            if found != expected {
                return Err(FileError::Mismatch { which, found: found.clone(), expected: expected.to_owned() });
            }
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

/// The eval directory of the model file at `model`: its path with the extension replaced by
/// `.eval` (`models/secret.json` → `models/secret.eval`).
#[must_use]
pub fn dir_for(model: &Path) -> PathBuf {
    model.with_extension("eval")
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

fn is_utc_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 20
        && b.iter().enumerate().all(|(i, &c)| match i {
            4 | 7 => c == b'-',
            10 => c == b'T',
            13 | 16 => c == b':',
            19 => c == b'Z',
            _ => c.is_ascii_digit(),
        })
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
        ReportFile::new(report(&rows, &cfg).expect("report"), 1_765_800_000, Some(COMMIT.into())).expect("file")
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
        assert_eq!(top, ["commit", "date", "format", "report"]);
        let v: serde_json::Value = serde_json::from_str(&json).expect("json");
        assert!(sorted(&v), "{json}");
        // The report body is the deterministic part; `tot eval --format json` prints the same values.
        assert_eq!(serde_json::from_value::<Report>(v["report"].clone()).expect("report"), file.report);
    }

    /// Changing one metric changes one line, and so does a new date or commit.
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
        assert!(matches!(with(&["commit"], "abc123".into()), Err(FileError::BadCommit(_))));
        assert!(with(&["commit"], serde_json::Value::Null).is_ok(), "an unknown commit is null");
        assert!(matches!(with(&["report", "all"], serde_json::Value::Null), Err(FileError::Json(_))));
        assert!(matches!(ReportFile::parse(b"[]"), Err(FileError::Json(_))));
        assert!(matches!(ReportFile::parse(b""), Err(FileError::Json(_))));
    }

    #[test]
    fn a_baseline_is_for_one_model_and_dataset() {
        let file = sample();
        assert_eq!(file.check_matches(MODEL, DATASET), Ok(()));
        let other = format!("sha256:{}", "0".repeat(64));
        assert_eq!(
            file.check_matches(&other, DATASET),
            Err(FileError::Mismatch { which: "model", found: MODEL.into(), expected: other.clone() })
        );
        assert_eq!(
            file.check_matches(MODEL, &other),
            Err(FileError::Mismatch { which: "dataset", found: DATASET.into(), expected: other.clone() })
        );
    }

    #[test]
    fn new_refuses_what_parse_would() {
        let rep = sample().report;
        assert!(matches!(ReportFile::new(rep.clone(), 0, Some("HEAD".into())), Err(FileError::BadCommit(_))));
        let mut bad = rep;
        bad.model = "sha256:model".into();
        assert!(matches!(ReportFile::new(bad, 0, None), Err(FileError::BadId { which: "model", .. })));
    }

    #[test]
    fn the_eval_directory_is_next_to_the_model() {
        assert_eq!(dir_for(Path::new("models/secret.json")), Path::new("models/secret.eval"));
        assert_eq!(dir_for(Path::new("secret")), Path::new("secret.eval"));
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
