//! Datasets: labeled examples with provenance and a version, read and verified by hash.
//!
//! A dataset is a directory with a `manifest.json` and one JSON Lines file of examples. Its
//! version is the SHA-256 of the examples' canonical form ([`canonical`]), so the same examples
//! have the same version on every machine, whatever the whitespace or key order of the file they
//! came from. [`load`] reads a directory, rejects anything malformed or over a [`Limits`] bound,
//! and fails unless the hash matches the manifest (and the caller's pin, if given). The format is
//! specified in docs/datasets.md.
//!
//! Everything read from a file is bounded and parsed without panicking; the parser is fuzzed
//! (`fuzz/fuzz_targets/dataset_parse.rs`).
#![deny(clippy::arithmetic_side_effects)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read as _;
use std::path::Path;

use ring::digest;
use serde::{Deserialize, Serialize};

/// The manifest `format` this code reads and writes.
pub const FORMAT: u32 = 1;
/// The manifest's file name inside a dataset directory.
pub const MANIFEST_FILE: &str = "manifest.json";
/// Prefix of a version id: `sha256:` and 64 lowercase hex digits.
pub const ID_PREFIX: &str = "sha256:";

/// Bounds on what a loader reads, so a hostile or corrupt file can't exhaust memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Largest manifest, in bytes.
    pub max_manifest_bytes: usize,
    /// Largest examples file, in bytes.
    pub max_bytes: usize,
    /// Longest single line, in bytes.
    pub max_line_bytes: usize,
    /// Most examples.
    pub max_examples: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { max_manifest_bytes: 1 << 20, max_bytes: 64 << 20, max_line_bytes: 1 << 20, max_examples: 1_000_000 }
    }
}

/// One labeled example. `input` is text; features are derived from it by the model, never stored.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Example {
    /// Unique within the dataset.
    pub id: String,
    pub input: String,
    /// One of the manifest's `labels`.
    pub label: String,
    /// Free-form string notes (a slice name, a generator); sorted by key in the canonical form.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub meta: BTreeMap<String, String>,
}

/// Where the examples came from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// How the examples were made: a generator, a labeling process, a public corpus and its URL.
    pub source: String,
    /// Must be `true` for a dataset committed to this repository: no real user data.
    pub synthetic: bool,
    /// SPDX license id or a short statement of the terms.
    pub license: String,
    /// Who or what labeled them.
    pub labeled_by: String,
    /// `YYYY-MM-DD`.
    pub created: String,
}

/// The `examples` entry of a manifest: which file, how many, and the version.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Examples {
    /// File name next to the manifest: no directory part.
    pub file: String,
    pub count: u64,
    /// The dataset version id, `sha256:<hex>` over the canonical form.
    pub id: String,
}

/// `manifest.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format: u32,
    pub name: String,
    /// A human label (`1.2.0`); the identity is `examples.id`.
    pub version: String,
    pub description: String,
    /// The closed set of labels; sorted, no duplicates.
    pub labels: Vec<String>,
    pub provenance: Provenance,
    pub examples: Examples,
}

/// A dataset that passed verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dataset {
    pub manifest: Manifest,
    pub examples: Vec<Example>,
}

/// Why a dataset was refused.
#[derive(Debug)]
pub enum Error {
    Io(String),
    /// A file is over its [`Limits`] bound.
    TooLarge {
        what: &'static str,
        limit: usize,
    },
    /// A manifest that isn't valid JSON of the expected shape, or breaks a rule.
    Manifest(String),
    /// Line `line` (1-based) of the examples file is not a valid example.
    Line {
        line: usize,
        reason: String,
    },
    /// The content hashes to `actual`, not `expected`.
    HashMismatch {
        expected: String,
        actual: String,
    },
    /// The manifest says `expected` examples; the file has `actual`.
    CountMismatch {
        expected: u64,
        actual: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "dataset i/o: {e}"),
            Error::TooLarge { what, limit } => write!(f, "dataset {what} is over the limit of {limit}"),
            Error::Manifest(e) => write!(f, "dataset manifest: {e}"),
            Error::Line { line, reason } => write!(f, "dataset line {line}: {reason}"),
            Error::HashMismatch { expected, actual } => write!(f, "dataset hash is {actual}, expected {expected}"),
            Error::CountMismatch { expected, actual } => write!(f, "dataset has {actual} examples, manifest says {expected}"),
        }
    }
}

impl std::error::Error for Error {}

impl Manifest {
    /// Parses and checks a manifest: shape, format, names, labels, id syntax.
    pub fn parse(text: &str, limits: &Limits) -> Result<Manifest, Error> {
        if text.len() > limits.max_manifest_bytes {
            return Err(Error::TooLarge { what: "manifest", limit: limits.max_manifest_bytes });
        }
        let m: Manifest = serde_json::from_str(text).map_err(|e| Error::Manifest(e.to_string()))?;
        m.check()?;
        Ok(m)
    }

    fn check(&self) -> Result<(), Error> {
        let bad = |why: &str| Err(Error::Manifest(why.to_owned()));
        if self.format != FORMAT {
            return Err(Error::Manifest(format!("format {} is not supported (this reads {FORMAT})", self.format)));
        }
        if self.name.is_empty() || self.version.is_empty() {
            return bad("name and version must not be empty");
        }
        if self.labels.is_empty() || self.labels.iter().any(String::is_empty) {
            return bad("labels must be a non-empty list of non-empty strings");
        }
        if !self.labels.windows(2).all(|w| w[0] < w[1]) {
            return bad("labels must be sorted and unique");
        }
        let file = &self.examples.file;
        if file.is_empty() || file.contains(['/', '\\']) || file == "." || file == ".." || file == MANIFEST_FILE {
            return bad("examples.file must be a plain file name next to the manifest");
        }
        if !is_id(&self.examples.id) {
            return bad("examples.id must be `sha256:` and 64 lowercase hex digits");
        }
        Ok(())
    }
}

fn is_id(s: &str) -> bool {
    s.strip_prefix(ID_PREFIX).is_some_and(|h| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

/// Parses JSON Lines of [`Example`]s. Every line ends in `\n` (a missing final one is accepted),
/// is valid UTF-8 and one example with a label from `labels`; ids are unique; blank lines are
/// refused. Reports the first bad line.
pub fn parse_examples(bytes: &[u8], labels: &[String], limits: &Limits) -> Result<Vec<Example>, Error> {
    if bytes.len() > limits.max_bytes {
        return Err(Error::TooLarge { what: "examples file", limit: limits.max_bytes });
    }
    let mut out: Vec<Example> = Vec::new();
    let mut ids: BTreeSet<String> = BTreeSet::new();
    let body = bytes.strip_suffix(b"\n").unwrap_or(bytes);
    if bytes.is_empty() {
        return Ok(out);
    }
    for (i, raw) in body.split(|b| *b == b'\n').enumerate() {
        let line = i.saturating_add(1);
        let fail = |reason: &str| Err(Error::Line { line, reason: reason.to_owned() });
        if raw.len() > limits.max_line_bytes {
            return Err(Error::TooLarge { what: "line", limit: limits.max_line_bytes });
        }
        if out.len() >= limits.max_examples {
            return Err(Error::TooLarge { what: "example count", limit: limits.max_examples });
        }
        if raw.is_empty() {
            return fail("blank line");
        }
        let ex: Example = match serde_json::from_slice(raw) {
            Ok(ex) => ex,
            Err(e) => return fail(&e.to_string()),
        };
        if ex.id.is_empty() {
            return fail("empty id");
        }
        if !labels.contains(&ex.label) {
            return fail("label is not in the manifest's labels");
        }
        if !ids.insert(ex.id.clone()) {
            return fail("duplicate id");
        }
        out.push(ex);
    }
    Ok(out)
}

/// The canonical form: each example as compact JSON with fields in the order `id`, `input`,
/// `label`, `meta` (keys sorted, `meta` left out when empty), one per line, each ending in `\n`,
/// in file order. UTF-8, no BOM, strings escaped the way `serde_json` does.
#[must_use]
pub fn canonical(examples: &[Example]) -> Vec<u8> {
    let mut out = Vec::new();
    for ex in examples {
        // Serializing strings and string maps can't fail.
        if serde_json::to_writer(&mut out, ex).is_ok() {
            out.push(b'\n');
        }
    }
    out
}

/// The version id of `examples`: `sha256:` and the hex SHA-256 of [`canonical`].
#[must_use]
pub fn version_id(examples: &[Example]) -> String {
    let sum = digest::digest(&digest::SHA256, &canonical(examples));
    let mut id = String::from(ID_PREFIX);
    for b in sum.as_ref() {
        id.push(char::from_digit(u32::from(b >> 4), 16).unwrap_or('0'));
        id.push(char::from_digit(u32::from(b & 15), 16).unwrap_or('0'));
    }
    id
}

/// Parses `manifest_text` and `examples_bytes` and verifies them: the count and the hash must
/// match the manifest, and `pin` (an id the caller trusts) must equal the manifest's id.
pub fn verify(manifest_text: &str, examples_bytes: &[u8], pin: Option<&str>, limits: &Limits) -> Result<Dataset, Error> {
    let manifest = Manifest::parse(manifest_text, limits)?;
    if let Some(pin) = pin
        && pin != manifest.examples.id
    {
        return Err(Error::HashMismatch { expected: pin.to_owned(), actual: manifest.examples.id });
    }
    let examples = parse_examples(examples_bytes, &manifest.labels, limits)?;
    let actual = version_id(&examples);
    if actual != manifest.examples.id {
        return Err(Error::HashMismatch { expected: manifest.examples.id, actual });
    }
    if u64::try_from(examples.len()).ok() != Some(manifest.examples.count) {
        return Err(Error::CountMismatch { expected: manifest.examples.count, actual: examples.len() });
    }
    Ok(Dataset { manifest, examples })
}

/// Reads the dataset in `dir` (its manifest and the file the manifest names) and verifies it, as
/// [`verify`] does. Reads at most one byte past each limit.
pub fn load(dir: &Path, pin: Option<&str>, limits: &Limits) -> Result<Dataset, Error> {
    let manifest_bytes = read_bounded(&dir.join(MANIFEST_FILE), limits.max_manifest_bytes, "manifest")?;
    let manifest_text = String::from_utf8(manifest_bytes).map_err(|_| Error::Manifest("not valid UTF-8".to_owned()))?;
    // The manifest names the file; `Manifest::parse` (inside `verify`) refuses a path, so check
    // before joining it to the directory.
    let manifest = Manifest::parse(&manifest_text, limits)?;
    let bytes = read_bounded(&dir.join(&manifest.examples.file), limits.max_bytes, "examples file")?;
    verify(&manifest_text, &bytes, pin, limits)
}

fn read_bounded(path: &Path, limit: usize, what: &'static str) -> Result<Vec<u8>, Error> {
    let file = std::fs::File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let cap = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut buf = Vec::new();
    file.take(cap).read_to_end(&mut buf).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if buf.len() > limit {
        return Err(Error::TooLarge { what, limit });
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tot_testkit::Scratch;

    const LINES: &str = concat!(
        "{\"id\":\"s1\",\"input\":\"win a free prize now\",\"label\":\"spam\"}\n",
        "{\"id\":\"s2\",\"input\":\"lunch at noon?\",\"label\":\"ham\",\"meta\":{\"slice\":\"short\"}}\n",
    );

    fn labels() -> Vec<String> {
        vec!["ham".to_owned(), "spam".to_owned()]
    }

    fn manifest_for(lines: &str) -> String {
        let examples = parse_examples(lines.as_bytes(), &labels(), &Limits::default()).expect("fixture parses");
        let m = Manifest {
            format: FORMAT,
            name: "toy-spam".to_owned(),
            version: "1.0.0".to_owned(),
            description: "Synthetic two-class toy set.".to_owned(),
            labels: labels(),
            provenance: Provenance {
                source: "hand-written for tests".to_owned(),
                synthetic: true,
                license: "CC0-1.0".to_owned(),
                labeled_by: "author".to_owned(),
                created: "2026-12-15".to_owned(),
            },
            examples: Examples { file: "examples.jsonl".to_owned(), count: examples.len() as u64, id: version_id(&examples) },
        };
        serde_json::to_string_pretty(&m).expect("serializes")
    }

    #[test]
    fn good_dataset_loads_from_disk() {
        let dir = Scratch::new("dataset-good");
        std::fs::write(dir.join(MANIFEST_FILE), manifest_for(LINES)).expect("write");
        std::fs::write(dir.join("examples.jsonl"), LINES).expect("write");
        let ds = load(&dir, None, &Limits::default()).expect("verifies");
        assert_eq!(ds.examples.len(), 2);
        assert_eq!(ds.manifest.name, "toy-spam");
        let pin = ds.manifest.examples.id.clone();
        assert!(load(&dir, Some(&pin), &Limits::default()).is_ok());
    }

    #[test]
    fn version_ignores_whitespace_and_key_order() {
        let reordered = concat!(
            "{ \"label\": \"spam\", \"input\": \"win a free prize now\", \"id\": \"s1\" }\n",
            "{\"meta\":{\"slice\":\"short\"},\"label\":\"ham\",\"input\":\"lunch at noon?\",\"id\":\"s2\"}",
        );
        let a = parse_examples(LINES.as_bytes(), &labels(), &Limits::default()).expect("a");
        let b = parse_examples(reordered.as_bytes(), &labels(), &Limits::default()).expect("b");
        assert_eq!(version_id(&a), version_id(&b));
        assert!(verify(&manifest_for(LINES), reordered.as_bytes(), None, &Limits::default()).is_ok());
    }

    #[test]
    fn version_changes_with_order_and_content() {
        let a = parse_examples(LINES.as_bytes(), &labels(), &Limits::default()).expect("a");
        let mut swapped = a.clone();
        swapped.reverse();
        assert_ne!(version_id(&a), version_id(&swapped));
        let mut edited = a.clone();
        edited[0].label = "ham".to_owned();
        assert_ne!(version_id(&a), version_id(&edited));
    }

    #[test]
    fn tampered_example_is_refused() {
        let tampered = LINES.replace("free prize", "free lunch");
        let err = verify(&manifest_for(LINES), tampered.as_bytes(), None, &Limits::default()).expect_err("hash differs");
        assert!(matches!(err, Error::HashMismatch { .. }), "{err}");
        let relabeled = LINES.replace("\"spam\"", "\"ham\"");
        assert!(matches!(verify(&manifest_for(LINES), relabeled.as_bytes(), None, &Limits::default()), Err(Error::HashMismatch { .. })));
    }

    #[test]
    fn dropped_example_is_refused() {
        let first = LINES.lines().next().expect("line").to_owned() + "\n";
        assert!(matches!(verify(&manifest_for(LINES), first.as_bytes(), None, &Limits::default()), Err(Error::HashMismatch { .. })));
    }

    #[test]
    fn wrong_hash_is_refused() {
        let good = manifest_for(LINES);
        let wrong = format!("{ID_PREFIX}{}", "0".repeat(64));
        let id = Manifest::parse(&good, &Limits::default()).expect("parses").examples.id;
        // A manifest whose id is not the content's hash.
        let forged = good.replace(&id, &wrong);
        assert!(matches!(verify(&forged, LINES.as_bytes(), None, &Limits::default()), Err(Error::HashMismatch { .. })));
        // A caller's pin that is not the manifest's id (a swapped dataset with its own valid manifest).
        let err = verify(&good, LINES.as_bytes(), Some(&wrong), &Limits::default()).expect_err("pin differs");
        match err {
            Error::HashMismatch { expected, actual } => assert_eq!((expected, actual), (wrong, id)),
            e => panic!("{e}"),
        }
    }

    #[test]
    fn count_must_match() {
        let good = manifest_for(LINES);
        let bad = good.replace("\"count\": 2", "\"count\": 3");
        assert_ne!(good, bad);
        assert!(matches!(verify(&bad, LINES.as_bytes(), None, &Limits::default()), Err(Error::CountMismatch { expected: 3, actual: 2 })));
    }

    #[test]
    fn malformed_lines_are_refused_with_their_number() {
        let cases: &[(&[u8], &str)] = &[
            (b"{\"id\":\"a\",\"input\":\"x\",\"label\":\"ham\"}\nnot json\n", "expected"),
            (b"{\"id\":\"a\",\"input\":\"x\",\"label\":\"ham\"}\n\n", "blank"),
            (b"{\"id\":\"a\",\"input\":\"x\",\"label\":\"nope\"}\n", "label"),
            (b"{\"id\":\"a\",\"input\":\"x\"}\n", "missing field"),
            (b"{\"id\":\"a\",\"input\":\"x\",\"label\":\"ham\",\"extra\":1}\n", "unknown field"),
            (b"{\"id\":\"a\",\"input\":1,\"label\":\"ham\"}\n", "invalid type"),
            (b"{\"id\":\"\",\"input\":\"x\",\"label\":\"ham\"}\n", "empty id"),
            (b"{\"id\":\"a\",\"input\":\"x\",\"label\":\"ham\"}\n{\"id\":\"a\",\"input\":\"y\",\"label\":\"ham\"}\n", "duplicate"),
            (b"{\"id\":\"a\",\"input\":\"\xff\",\"label\":\"ham\"}\n", "unicode"),
        ];
        for (text, needle) in cases {
            match parse_examples(text, &labels(), &Limits::default()) {
                Err(Error::Line { line, reason }) => {
                    assert!(reason.contains(needle), "{text:?}: {reason}");
                    assert!(line >= 1);
                }
                other => panic!("{text:?} gave {other:?}"),
            }
        }
        let Err(Error::Line { line, .. }) = parse_examples(cases[0].0, &labels(), &Limits::default()) else {
            panic!("line error");
        };
        assert_eq!(line, 2);
    }

    #[test]
    fn manifest_rules() {
        let good = manifest_for(LINES);
        let l = Limits::default();
        let swap = |from: &str, to: &str| {
            let t = good.replace(from, to);
            assert_ne!(t, good, "{from}");
            Manifest::parse(&t, &l)
        };
        assert!(swap("\"format\": 1", "\"format\": 2").is_err());
        assert!(swap("\"examples.jsonl\"", "\"../examples.jsonl\"").is_err());
        assert!(swap("\"examples.jsonl\"", "\"manifest.json\"").is_err());
        assert!(swap("\"ham\",", "\"spam\",").is_err());
        assert!(swap("\"sha256:", "\"md5:").is_err());
        assert!(Manifest::parse(&good.replace("\"name\"", "\"nom\""), &l).is_err());
        assert!(Manifest::parse("", &l).is_err());
        assert!(Manifest::parse("{}", &l).is_err());
    }

    #[test]
    fn oversized_input_is_bounded() {
        let small = Limits { max_manifest_bytes: 64, max_bytes: 100, max_line_bytes: 60, max_examples: 2 };
        // File over the byte limit.
        let big = LINES.repeat(3);
        assert!(matches!(parse_examples(big.as_bytes(), &labels(), &small), Err(Error::TooLarge { what: "examples file", .. })));
        // One long line under the file limit.
        let long = Limits { max_bytes: 10_000, ..small.clone() };
        let line = format!("{{\"id\":\"a\",\"input\":\"{}\",\"label\":\"ham\"}}\n", "x".repeat(200));
        assert!(matches!(parse_examples(line.as_bytes(), &labels(), &long), Err(Error::TooLarge { what: "line", .. })));
        // Too many short examples.
        let many: String = (0..3).map(|i| format!("{{\"id\":\"{i}\",\"input\":\"\",\"label\":\"ham\"}}\n")).collect();
        let count = Limits { max_bytes: 10_000, max_line_bytes: 100, ..small.clone() };
        assert!(matches!(parse_examples(many.as_bytes(), &labels(), &count), Err(Error::TooLarge { what: "example count", .. })));
        // Manifest over its limit.
        assert!(matches!(Manifest::parse(&manifest_for(LINES), &small), Err(Error::TooLarge { what: "manifest", .. })));
    }

    #[test]
    fn oversized_files_are_not_read_whole() {
        let dir = Scratch::new("dataset-big");
        std::fs::write(dir.join(MANIFEST_FILE), manifest_for(LINES)).expect("write");
        std::fs::write(dir.join("examples.jsonl"), "x".repeat(5000)).expect("write");
        let limits = Limits { max_bytes: 1000, ..Limits::default() };
        assert!(matches!(load(&dir, None, &limits), Err(Error::TooLarge { what: "examples file", limit: 1000 })));
    }

    #[test]
    fn missing_files_are_io_errors() {
        let dir = Scratch::new("dataset-missing");
        assert!(matches!(load(&dir, None, &Limits::default()), Err(Error::Io(_))));
        std::fs::write(dir.join(MANIFEST_FILE), manifest_for(LINES)).expect("write");
        assert!(matches!(load(&dir, None, &Limits::default()), Err(Error::Io(_))));
    }

    #[test]
    fn empty_dataset_has_a_stable_version() {
        // SHA-256 of the empty string.
        assert_eq!(version_id(&[]), "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(parse_examples(b"", &labels(), &Limits::default()).expect("empty").len(), 0);
    }

    /// The hash is part of the format: pin the fixture's id so a change to the canonical form
    /// can't pass unnoticed.
    #[test]
    fn canonical_form_is_pinned() {
        let ex = parse_examples(LINES.as_bytes(), &labels(), &Limits::default()).expect("parses");
        assert_eq!(canonical(&ex), LINES.as_bytes());
        assert_eq!(version_id(&ex), PINNED);
    }

    const PINNED: &str = "sha256:ac1e7170f424fba51ffea031f24df0a67c41f5b707c4b6a187942bebfaa43f1f";
}
