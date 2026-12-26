//! Datasets: labeled examples with provenance and a version, read and verified by hash.
//!
//! A dataset is a directory with a `manifest.json` and one JSON Lines file of examples. Its
//! version id is the SHA-256 of a domain tag, the manifest's identifying fields ([`header`]: name,
//! version, description, labels, provenance) and the examples' canonical form ([`canonical`]), so
//! the same dataset has the same id on every machine, whatever the whitespace or key order of the
//! files it came from, and changing the labels or provenance changes the id too. [`load`] reads a
//! directory, rejects anything malformed or over a [`Limits`] bound, and fails unless the hash
//! matches the manifest (and the caller's pin, if given). [`load_real`] also reads a dataset that is
//! not synthetic, only from outside every git work tree and jj workspace. The format is specified
//! in docs/datasets.md.
//!
//! Everything read from a file is bounded and parsed without panicking; the parser is fuzzed
//! (`fuzz/fuzz_targets/dataset_parse.rs`).
#![deny(clippy::arithmetic_side_effects)]

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;
use std::io::Read as _;
use std::path::Path;

use ring::digest;
use serde::{Deserialize, Serialize};

use crate::record::{Record, Schema};

/// The manifest `format` this code reads and writes.
pub const FORMAT: u32 = 1;
/// The manifest's file name inside a dataset directory.
pub const MANIFEST_FILE: &str = "manifest.json";
/// Prefix of a version id: `sha256:` and 64 lowercase hex digits.
pub const ID_PREFIX: &str = "sha256:";
/// Domain tag hashed before the header and examples, so a dataset id can't collide with a hash
/// of the same bytes made for another purpose.
pub const DOMAIN: &str = "tot-dataset-v1";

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
    /// Refuse a dataset whose provenance says `synthetic: false`. On by default: only a project
    /// loading its own private data (docs/datasets.md) turns it off.
    pub require_synthetic: bool,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_manifest_bytes: 1 << 20,
            max_bytes: 64 << 20,
            max_line_bytes: 1 << 20,
            max_examples: 1_000_000,
            require_synthetic: true,
        }
    }
}

/// One labeled example: text in `input`, or a [`Record`] in `record` when the manifest has a
/// schema (with `input` beside it or not). Features are derived from them by the model, never
/// stored.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Example {
    /// Unique within the dataset.
    pub id: String,
    /// Required in a dataset without a schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    /// Required in a dataset with a schema, and refused in one without; it fits the schema.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<Record>,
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
    /// The record schema, for a dataset of records (docs/datasets.md#records). Absent for a
    /// dataset of strings, whose header and id are then what they were before records existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<Schema>,
    pub examples: Examples,
}

/// A dataset that passed verification. Only [`verify`] and [`load`] make one, so holding a value
/// proves the checks passed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dataset {
    manifest: Manifest,
    examples: Vec<Example>,
}

impl Dataset {
    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    #[must_use]
    pub fn examples(&self) -> &[Example] {
        &self.examples
    }

    /// The dataset's version id (the manifest's `examples.id`, which verification matched).
    #[must_use]
    pub fn id(&self) -> &str {
        &self.manifest.examples.id
    }

    #[must_use]
    pub fn into_parts(self) -> (Manifest, Vec<Example>) {
        (self.manifest, self.examples)
    }
}

/// Why a dataset was refused.
#[derive(Debug)]
#[non_exhaustive]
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
    /// The provenance says the examples are not synthetic, and [`Limits::require_synthetic`] is set.
    NotSynthetic,
    /// [`load_real`]: the dataset is not synthetic and its directory is inside the git work tree
    /// or jj workspace at this path.
    RealInRepository(String),
    /// [`load_real`]: the dataset is not synthetic and its file at `path` has more than one hard
    /// link, so the same file may be inside a repository too.
    RealHardLinked {
        path: String,
        links: u64,
    },
    /// [`load_real`]: whether the dataset is inside a repository can't be decided.
    Undecided(String),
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
            Error::NotSynthetic => write!(f, "dataset is not marked synthetic"),
            Error::RealInRepository(tree) => {
                write!(
                    f,
                    "dataset is not synthetic and lies inside the repository {tree} (git or jj): real data is read only from outside a repository"
                )
            }
            Error::RealHardLinked { path, links } => {
                write!(
                    f,
                    "dataset is not synthetic and its file {path} has {links} hard links: another of its names may be inside a repository. \
                     Copy the dataset to a new directory outside every repository, without hard links (`cp -R OLD NEW`), and read the copy"
                )
            }
            Error::Undecided(why) => write!(f, "dataset is refused: can't decide whether it lies inside a repository ({why})"),
        }
    }
}

impl std::error::Error for Error {}

/// Where and what kind of fault `e` is, never the text it found: serde's own message quotes the
/// offending value (`invalid type: string "..."`), and a real dataset's manifest is not ours to print.
fn describe_json_error(e: &serde_json::Error) -> String {
    let what = match e.classify() {
        serde_json::error::Category::Io => "unreadable",
        serde_json::error::Category::Syntax => "not valid JSON",
        serde_json::error::Category::Data => "not the expected shape",
        serde_json::error::Category::Eof => "ends early",
    };
    format!("{what} at line {} column {}", e.line(), e.column())
}

impl Manifest {
    /// Parses and checks a manifest: shape, format, names, labels, id syntax.
    pub fn parse(text: &str, limits: &Limits) -> Result<Manifest, Error> {
        if text.len() > limits.max_manifest_bytes {
            return Err(Error::TooLarge { what: "manifest", limit: limits.max_manifest_bytes });
        }
        let m: Manifest = serde_json::from_str(text).map_err(|e| Error::Manifest(describe_json_error(&e)))?;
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
        if !is_plain_file_name(file) || file.eq_ignore_ascii_case(MANIFEST_FILE) {
            return bad("examples.file must be a plain file name next to the manifest");
        }
        if !is_id(&self.examples.id) {
            return bad("examples.id must be `sha256:` and 64 lowercase hex digits");
        }
        Ok(())
    }
}

/// Whether `name` is one plain file name that means the same on every platform: no separator,
/// drive or stream (`:`), no `.`/`..`, no control character, no trailing dot or space, and not a
/// Windows device name (`CON`, `NUL`, `COM1`, ... with or without an extension).
#[must_use]
pub fn is_plain_file_name(name: &str) -> bool {
    if name.is_empty() || name == "." || name == ".." || name.ends_with(['.', ' ']) {
        return false;
    }
    if name.chars().any(|c| c.is_control() || matches!(c, '/' | '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*')) {
        return false;
    }
    let upper = name.split('.').next().unwrap_or(name).trim_end_matches(' ').to_ascii_uppercase();
    let numbered = |prefix: &str| {
        upper
            .strip_prefix(prefix)
            .is_some_and(|n| matches!(n.chars().collect::<Vec<_>>()[..], ['1'..='9' | '\u{b9}' | '\u{b2}' | '\u{b3}']))
    };
    !(matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$") || numbered("COM") || numbered("LPT"))
}

fn is_id(s: &str) -> bool {
    s.strip_prefix(ID_PREFIX).is_some_and(|h| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

/// Parses JSON Lines of [`Example`]s of a dataset without a schema: [`parse_examples_with`] and
/// no schema.
pub fn parse_examples(bytes: &[u8], labels: &[String], limits: &Limits) -> Result<Vec<Example>, Error> {
    parse_examples_with(bytes, labels, None, limits)
}

/// Parses JSON Lines of [`Example`]s. Every line ends in `\n` (a missing final one is accepted),
/// is valid UTF-8 and one example with a label from `labels`; ids are unique; blank lines are
/// refused. Without a `schema` every example has an `input` and none a `record`; with one every
/// example has a `record` that fits it. Reports the first bad line.
pub fn parse_examples_with(bytes: &[u8], labels: &[String], schema: Option<&Schema>, limits: &Limits) -> Result<Vec<Example>, Error> {
    parse_lines(bytes, labels, schema, limits, false)
}

/// What a line error says in place of a detail that may quote the example, for a dataset that is
/// not synthetic.
pub const WITHHELD: &str = "details withheld: the dataset is not synthetic";

/// [`parse_examples_with`]; with `withhold`, a reason that could quote the line's content (a JSON
/// value or key, a record's value or key) is replaced by its kind and [`WITHHELD`]. A JSON syntax
/// error, which names only a position, is kept.
fn parse_lines(bytes: &[u8], labels: &[String], schema: Option<&Schema>, limits: &Limits, withhold: bool) -> Result<Vec<Example>, Error> {
    if bytes.len() > limits.max_bytes {
        return Err(Error::TooLarge { what: "examples file", limit: limits.max_bytes });
    }
    let mut out: Vec<Example> = Vec::new();
    let mut ids: BTreeSet<String> = BTreeSet::new();
    let known: HashSet<&str> = labels.iter().map(String::as_str).collect();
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
            Err(e) if withhold && !matches!(e.classify(), serde_json::error::Category::Syntax | serde_json::error::Category::Eof) => {
                return fail(&format!("not an example of the expected shape ({WITHHELD})"));
            }
            Err(e) => return fail(&e.to_string()),
        };
        if ex.id.is_empty() {
            return fail("empty id");
        }
        if !known.contains(ex.label.as_str()) {
            return fail("label is not in the manifest's labels");
        }
        match (schema, &ex.record) {
            (None, Some(_)) => return fail("a record, and the manifest has no schema"),
            (None, None) if ex.input.is_none() => return fail("missing field `input`"),
            (Some(s), None) => return fail(&format!("missing field `record` (the manifest's schema is {})", s.tag())),
            (Some(s), Some(r)) => {
                if let Err(e) = s.check(r) {
                    return if withhold {
                        fail(&format!("record: does not fit the schema ({WITHHELD})"))
                    } else {
                        fail(&format!("record: {e}"))
                    };
                }
            }
            (None, None) => {}
        }
        if !ids.insert(ex.id.clone()) {
            return fail("duplicate id");
        }
        out.push(ex);
    }
    Ok(out)
}

/// The canonical form: each example as compact JSON with fields in the order `id`, `input`,
/// `record`, `label`, `meta` (`input` and `record` left out when absent, record and meta keys
/// sorted, a record's missing fields left out, `meta` left out when empty), one per line, each
/// ending in `\n`, in file order. UTF-8, no BOM, strings and numbers written the way `serde_json`
/// does.
#[must_use]
pub fn canonical(examples: &[Example]) -> Vec<u8> {
    let mut out = Vec::new();
    for ex in examples {
        // Serializing strings, string maps and records (finite numbers) can't fail.
        if serde_json::to_writer(&mut out, ex).is_ok() {
            out.push(b'\n');
        }
    }
    out
}

/// The manifest fields the id covers, in the order they are hashed. Borrowed, so hashing copies
/// nothing.
#[derive(Serialize)]
struct Header<'a> {
    format: u32,
    name: &'a str,
    version: &'a str,
    description: &'a str,
    labels: &'a [String],
    provenance: &'a Provenance,
    #[serde(skip_serializing_if = "Option::is_none")]
    schema: Option<&'a Schema>,
}

/// The canonical header of `manifest`: one line of compact JSON, fields in the order `format`,
/// `name`, `version`, `description`, `labels`, `provenance` (itself `source`, `synthetic`,
/// `license`, `labeled_by`, `created`), then `schema` in its canonical form when there is one,
/// ending in `\n`. It leaves out `examples`: the file name and count don't define the dataset,
/// and the id can't contain itself.
#[must_use]
pub fn header(manifest: &Manifest) -> Vec<u8> {
    let h = Header {
        format: manifest.format,
        name: &manifest.name,
        version: &manifest.version,
        description: &manifest.description,
        labels: &manifest.labels,
        provenance: &manifest.provenance,
        schema: manifest.schema.as_ref(),
    };
    let mut out = Vec::new();
    // Serializing strings, a bool, a number and a schema can't fail.
    if serde_json::to_writer(&mut out, &h).is_ok() {
        out.push(b'\n');
    }
    out
}

/// The version id of a dataset: `sha256:` and the hex SHA-256 of [`DOMAIN`], `\n`, the
/// [`header`] of `manifest` and the [`canonical`] form of `examples`. The header is one line of
/// JSON, which has no raw newline, so where it ends and the examples begin is unambiguous.
#[must_use]
pub fn version_id(manifest: &Manifest, examples: &[Example]) -> String {
    let mut ctx = digest::Context::new(&digest::SHA256);
    ctx.update(DOMAIN.as_bytes());
    ctx.update(b"\n");
    ctx.update(&header(manifest));
    ctx.update(&canonical(examples));
    let sum = ctx.finish();
    let mut id = String::from(ID_PREFIX);
    for b in sum.as_ref() {
        id.push(char::from_digit(u32::from(b >> 4), 16).unwrap_or('0'));
        id.push(char::from_digit(u32::from(b & 15), 16).unwrap_or('0'));
    }
    id
}

/// Parses `manifest_text` and `examples_bytes` and verifies them: the count and the hash (of the
/// manifest's identifying fields and the examples) must match the manifest, and `pin` (an id the
/// caller trusts) must equal the manifest's id. The pin is checked before the examples are parsed.
/// For a dataset that is not synthetic, a line error never quotes the line ([`WITHHELD`]).
pub fn verify(manifest_text: &str, examples_bytes: &[u8], pin: Option<&str>, limits: &Limits) -> Result<Dataset, Error> {
    let manifest = Manifest::parse(manifest_text, limits)?;
    if let Some(pin) = pin
        && pin != manifest.examples.id
    {
        return Err(Error::HashMismatch { expected: pin.to_owned(), actual: manifest.examples.id });
    }
    if limits.require_synthetic && !manifest.provenance.synthetic {
        return Err(Error::NotSynthetic);
    }
    let examples = parse_lines(examples_bytes, &manifest.labels, manifest.schema.as_ref(), limits, !manifest.provenance.synthetic)?;
    let actual = version_id(&manifest, &examples);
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
    load_files(dir, pin, limits, false)
}

/// [`load`]; with `one_name`, a dataset that is not synthetic is refused if a file of it has more
/// than one hard link ([`refuse_linked`]), before its examples are read.
fn load_files(dir: &Path, pin: Option<&str>, limits: &Limits, one_name: bool) -> Result<Dataset, Error> {
    let manifest_path = dir.join(MANIFEST_FILE);
    let (file, manifest_meta) = open_regular(&manifest_path)?;
    let manifest_bytes = read_bounded(file, &manifest_path, limits.max_manifest_bytes, "manifest")?;
    let manifest_text = String::from_utf8(manifest_bytes).map_err(|_| Error::Manifest("not valid UTF-8".to_owned()))?;
    // The manifest names the file; `Manifest::parse` (inside `verify`) refuses a path, so check
    // before joining it to the directory.
    let manifest = Manifest::parse(&manifest_text, limits)?;
    // `Manifest::parse` accepted `file` only as a plain file name, so this stays inside `dir`.
    let examples_path = dir.join(&manifest.examples.file);
    let (file, examples_meta) = open_regular(&examples_path)?;
    if one_name && !manifest.provenance.synthetic {
        refuse_linked(&manifest_path, link_count(&manifest_meta))?;
        refuse_linked(&examples_path, link_count(&examples_meta))?;
    }
    let bytes = read_bounded(file, &examples_path, limits.max_bytes, "examples file")?;
    verify(&manifest_text, &bytes, pin, limits)
}

/// Reads the dataset in `dir` as [`load`] does, and reads one that is not synthetic only from
/// outside every git work tree and jj workspace (docs/datasets.md#datasets-built-locally). `dir` is
/// resolved first (symbolic links, `.`, `..`), and the dataset is read from where it resolves to. A
/// dataset whose resolved directory, or a directory above it, holds a `.git` or `.jj` entry is read
/// with [`Limits::require_synthetic`] set, and refused with [`Error::RealInRepository`] if it is not
/// synthetic. When that can't be decided (`dir` doesn't resolve, an entry can't be looked up), it is
/// refused with [`Error::Undecided`], synthetic or not.
///
/// A path can't show that a file has another name inside a repository, so on Unix a dataset that is
/// not synthetic is also refused, with [`Error::RealHardLinked`], if its manifest or examples file
/// has more than one hard link when it is opened. Elsewhere the links are not counted.
pub fn load_real(dir: &Path, pin: Option<&str>, limits: &Limits) -> Result<Dataset, Error> {
    let real = std::fs::canonicalize(dir).map_err(|e| Error::Undecided(format!("{}: {e}", dir.display())))?;
    match repository_around(&real)? {
        Some(tree) => {
            let strict = Limits { require_synthetic: true, ..limits.clone() };
            load(&real, pin, &strict).map_err(|e| match e {
                Error::NotSynthetic => Error::RealInRepository(tree.display().to_string()),
                e => e,
            })
        }
        None => load_files(&real, pin, &Limits { require_synthetic: false, ..limits.clone() }, true),
    }
}

/// Refuses `dir` if it, or a directory above where it resolves to, is a git work tree or a jj
/// workspace, as [`load_real`] refuses a dataset there: for what is made from one that is not
/// synthetic.
pub fn check_outside_repositories(dir: &Path) -> Result<(), Error> {
    let real = std::fs::canonicalize(dir).map_err(|e| Error::Undecided(format!("{}: {e}", dir.display())))?;
    match repository_around(&real)? {
        Some(tree) => Err(Error::RealInRepository(tree.display().to_string())),
        None => Ok(()),
    }
}

/// What marks the root of a repository's files: `.git` (a directory, or the file of a linked work
/// tree or submodule) and `.jj` (a jj workspace, which may have no `.git`).
const REPOSITORY_ENTRIES: &[&str] = &[".git", ".jj"];

/// The nearest of `dir` and the directories above it that holds one of [`REPOSITORY_ENTRIES`].
/// `dir` is already resolved.
fn repository_around(dir: &Path) -> Result<Option<&Path>, Error> {
    for d in dir.ancestors() {
        for name in REPOSITORY_ENTRIES {
            let entry = d.join(name);
            match std::fs::symlink_metadata(&entry) {
                Ok(_) => return Ok(Some(d)),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(Error::Undecided(format!("{}: {e}", entry.display()))),
            }
        }
    }
    Ok(None)
}

/// Refuses the file at `path` of a dataset that is not synthetic when `links`, its [`link_count`],
/// is over 1. Where links can't be counted (`Unsupported`), nothing is refused; any other error
/// leaves it undecided.
fn refuse_linked(path: &Path, links: std::io::Result<u64>) -> Result<(), Error> {
    match links {
        Ok(links) if links > 1 => Err(Error::RealHardLinked { path: path.display().to_string(), links }),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::Unsupported => Ok(()),
        Err(e) => Err(Error::Undecided(format!("{}: {e}", path.display()))),
    }
}

/// How many names (hard links) an open file has.
#[cfg(unix)]
#[expect(clippy::unnecessary_wraps, reason = "the stub for other systems fails")]
fn link_count(meta: &std::fs::Metadata) -> std::io::Result<u64> {
    Ok(std::os::unix::fs::MetadataExt::nlink(meta))
}

/// Not Unix: std has no stable way to count a file's links, so this is `Unsupported`.
#[cfg(not(unix))]
fn link_count(_meta: &std::fs::Metadata) -> std::io::Result<u64> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// Opens the regular file at `path`, with what the open handle says about it.
fn open_regular(path: &Path) -> Result<(std::fs::File, std::fs::Metadata), Error> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    // Refuse a symlink (or anything but a regular file) rather than follow it out of the dataset
    // directory. Checked before opening and again on the open handle; a swap between the two
    // checks needs write access to the directory, which already decides the dataset's content.
    if !std::fs::symlink_metadata(path).map_err(io)?.is_file() {
        return Err(Error::Io(format!("{}: not a regular file", path.display())));
    }
    let file = std::fs::File::open(path).map_err(io)?;
    let meta = file.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(Error::Io(format!("{}: not a regular file", path.display())));
    }
    Ok((file, meta))
}

/// Reads `file`, opened from `path`, at most one byte past `limit`.
fn read_bounded(file: std::fs::File, path: &Path, limit: usize, what: &'static str) -> Result<Vec<u8>, Error> {
    let cap = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut buf = Vec::new();
    file.take(cap).read_to_end(&mut buf).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if buf.len() > limit {
        return Err(Error::TooLarge { what, limit });
    }
    Ok(buf)
}

#[cfg(test)]
mod props;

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
        serde_json::to_string_pretty(&sample(lines)).expect("serializes")
    }

    fn sample(lines: &str) -> Manifest {
        let examples = parse_examples(lines.as_bytes(), &labels(), &Limits::default()).expect("fixture parses");
        let mut m = Manifest {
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
            schema: None,
            examples: Examples { file: "examples.jsonl".to_owned(), count: examples.len() as u64, id: String::new() },
        };
        m.examples.id = version_id(&m, &examples);
        m
    }

    #[test]
    fn good_dataset_loads_from_disk() {
        let dir = Scratch::new("dataset-good");
        std::fs::write(dir.join(MANIFEST_FILE), manifest_for(LINES)).expect("write");
        std::fs::write(dir.join("examples.jsonl"), LINES).expect("write");
        let ds = load(&dir, None, &Limits::default()).expect("verifies");
        assert_eq!(ds.examples().len(), 2);
        assert_eq!(ds.manifest().name, "toy-spam");
        let pin = ds.id().to_owned();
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
        let m = sample(LINES);
        assert_eq!(version_id(&m, &a), version_id(&m, &b));
        assert!(verify(&manifest_for(LINES), reordered.as_bytes(), None, &Limits::default()).is_ok());
    }

    #[test]
    fn version_changes_with_order_and_content() {
        let a = parse_examples(LINES.as_bytes(), &labels(), &Limits::default()).expect("a");
        let mut swapped = a.clone();
        swapped.reverse();
        let m = sample(LINES);
        assert_ne!(version_id(&m, &a), version_id(&m, &swapped));
        let mut edited = a.clone();
        edited[0].label = "ham".to_owned();
        assert_ne!(version_id(&m, &a), version_id(&m, &edited));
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
        let small = Limits { max_manifest_bytes: 64, max_bytes: 100, max_line_bytes: 60, max_examples: 2, require_synthetic: true };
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
        // The id of the fixture's header with no examples: pinned like `PINNED`.
        assert_eq!(version_id(&sample(""), &[]), EMPTY);
        assert_eq!(parse_examples(b"", &labels(), &Limits::default()).expect("empty").len(), 0);
    }

    /// Loads `manifest` (edited by `edit`) with the fixture's examples, pinned to the unedited id.
    fn pinned_load_after(edit: impl FnOnce(&mut Manifest)) -> Result<Dataset, Error> {
        let original = sample(LINES);
        let mut m = original.clone();
        edit(&mut m);
        // Keep the old id in the manifest: the edit is a tamper, not a re-issue.
        let text = serde_json::to_string(&m).expect("serializes");
        verify(&text, LINES.as_bytes(), Some(&original.examples.id), &Limits::default())
    }

    #[test]
    fn id_covers_every_manifest_field_that_defines_the_dataset() {
        type Edit = (&'static str, fn(&mut Manifest));
        let edits: &[Edit] = &[
            ("name", |m| m.name.push('x')),
            ("version", |m| m.version = "1.0.1".to_owned()),
            ("description", |m| m.description.push('x')),
            ("labels", |m| m.labels.push("zzz".to_owned())),
            ("source", |m| m.provenance.source.push('x')),
            ("license", |m| m.provenance.license = "MIT".to_owned()),
            ("labeled_by", |m| m.provenance.labeled_by.push('x')),
            ("created", |m| m.provenance.created = "2026-12-16".to_owned()),
            ("synthetic", |m| m.provenance.synthetic = false),
        ];
        let base = sample(LINES);
        let examples = parse_examples(LINES.as_bytes(), &labels(), &Limits::default()).expect("parses");
        for (what, edit) in edits {
            let mut m = base.clone();
            edit(&mut m);
            assert_ne!(version_id(&m, &examples), base.examples.id, "{what} is not covered by the id");
            // With the stale id kept, the dataset no longer verifies, even under a pin.
            // (`synthetic` is refused earlier, by the default limits.)
            let err = pinned_load_after(edit).expect_err(what);
            assert!(matches!(err, Error::HashMismatch { .. } | Error::NotSynthetic), "{what}: {err}");
            // And with the tamper re-hashed into the manifest, the pin still refuses it.
            m.examples.id = version_id(&m, &examples);
            let text = serde_json::to_string(&m).expect("serializes");
            let relaxed = Limits { require_synthetic: false, ..Limits::default() };
            let err = verify(&text, LINES.as_bytes(), Some(&base.examples.id), &relaxed).expect_err(what);
            assert!(matches!(err, Error::HashMismatch { .. }), "{what}: {err}");
        }
    }

    #[test]
    fn id_ignores_where_the_examples_are_stored() {
        let base = sample(LINES);
        let mut m = base.clone();
        m.examples.file = "other.jsonl".to_owned();
        m.examples.count = 99;
        let examples = parse_examples(LINES.as_bytes(), &labels(), &Limits::default()).expect("parses");
        assert_eq!(version_id(&m, &examples), base.examples.id);
    }

    #[test]
    fn header_is_domain_separated_and_unambiguous() {
        let m = sample(LINES);
        let h = header(&m);
        assert!(h.ends_with(b"\n"));
        assert_eq!(h.iter().position(|b| *b == b'\n'), Some(h.len() - 1));
        assert!(h.starts_with(b"{\"format\":1,\"name\":\"toy-spam\",\"version\":\"1.0.0\""));
        // The domain tag is hashed: the same bytes without it are another digest.
        let mut plain = header(&m);
        plain.extend_from_slice(&canonical(&[]));
        let bare = digest::digest(&digest::SHA256, &plain);
        let tagged = version_id(&m, &[]);
        assert_ne!(tagged.strip_prefix(ID_PREFIX), Some(bare.as_ref().iter().map(|b| format!("{b:02x}")).collect::<String>().as_str()));
    }

    #[test]
    fn non_synthetic_is_refused_by_default() {
        let mut m = sample(LINES);
        m.provenance.synthetic = false;
        let examples = parse_examples(LINES.as_bytes(), &labels(), &Limits::default()).expect("parses");
        m.examples.id = version_id(&m, &examples);
        let text = serde_json::to_string(&m).expect("serializes");
        assert!(matches!(verify(&text, LINES.as_bytes(), None, &Limits::default()), Err(Error::NotSynthetic)));
        let private = Limits { require_synthetic: false, ..Limits::default() };
        assert!(verify(&text, LINES.as_bytes(), None, &private).is_ok());
    }

    /// The fixture marked `synthetic: false`, written in `dir`.
    fn write_real(dir: &Path) {
        let mut m = sample(LINES);
        m.provenance.synthetic = false;
        let examples = parse_examples(LINES.as_bytes(), &labels(), &Limits::default()).expect("parses");
        m.examples.id = version_id(&m, &examples);
        std::fs::create_dir_all(dir).expect("mkdir");
        std::fs::write(dir.join(MANIFEST_FILE), serde_json::to_string_pretty(&m).expect("serializes")).expect("write");
        std::fs::write(dir.join("examples.jsonl"), LINES).expect("write");
    }

    /// A scratch directory, after checking that the system temp directory is not itself inside a
    /// repository, which would make every dataset in it count as inside one.
    fn scratch_outside_any_repository(tag: &str) -> Scratch {
        let tmp = Scratch::new(tag);
        let real = std::fs::canonicalize(&tmp).expect("resolves");
        assert_eq!(repository_around(&real).expect("decided"), None, "the temp directory {} is inside a repository", real.display());
        tmp
    }

    #[test]
    fn a_malformed_manifest_error_names_the_place_and_never_quotes_the_text() {
        // Wrong type: serde's own message would quote the string.
        let wrong = r#"{"format":"hunter2-not-a-number","name":"x"}"#;
        let msg = Manifest::parse(wrong, &Limits::default()).expect_err("refused").to_string();
        assert!(!msg.contains("hunter2"), "{msg}");
        assert!(msg.contains("line 1 column"), "{msg}");
        // Unknown field: serde names it.
        let unknown = "{\n\"hunter2\": 1}";
        let msg = Manifest::parse(unknown, &Limits::default()).expect_err("refused").to_string();
        assert!(!msg.contains("hunter2"), "{msg}");
        assert!(msg.contains("line 2 column"), "{msg}");
    }

    #[test]
    fn load_real_reads_a_dataset_that_is_not_synthetic_only_outside_a_repository() {
        let tmp = scratch_outside_any_repository("dataset-real");
        let outside = tmp.join("outside");
        write_real(&outside);
        assert!(matches!(load(&outside, None, &Limits::default()), Err(Error::NotSynthetic)), "load still refuses it");
        let ds = load_real(&outside, None, &Limits::default()).expect("read outside a work tree");
        assert!(!ds.manifest().provenance.synthetic);
        assert_eq!(ds.examples().len(), 2);

        // The same dataset in a work tree: `.git` a directory, or the file of a linked work tree.
        let repo = tmp.join("repo");
        std::fs::create_dir_all(repo.join(".git")).expect("mkdir .git");
        let inside = repo.join("data").join("real");
        write_real(&inside);
        let tree = std::fs::canonicalize(&repo).expect("resolves").display().to_string();
        match load_real(&inside, None, &Limits::default()) {
            Err(Error::RealInRepository(t)) => assert_eq!(t, tree),
            other => panic!("{other:?}"),
        }
        let linked = tmp.join("linked");
        std::fs::create_dir_all(&linked).expect("mkdir");
        std::fs::write(linked.join(".git"), "gitdir: elsewhere\n").expect("write .git file");
        write_real(&linked);
        assert!(matches!(load_real(&linked, None, &Limits::default()), Err(Error::RealInRepository(_))));
        // A jj workspace with no `.git`.
        let jj = tmp.join("jj");
        std::fs::create_dir_all(jj.join(".jj")).expect("mkdir .jj");
        let inside = jj.join("data");
        write_real(&inside);
        let workspace = std::fs::canonicalize(&jj).expect("resolves").display().to_string();
        match load_real(&inside, None, &Limits::default()) {
            Err(Error::RealInRepository(t)) => assert_eq!(t, workspace),
            other => panic!("{other:?}"),
        }

        // `..` is resolved before the check: the path starts outside and ends inside.
        let dotted = outside.join("..").join("repo").join("data").join("real");
        assert!(matches!(load_real(&dotted, None, &Limits::default()), Err(Error::RealInRepository(_))));

        // A synthetic dataset inside a work tree still loads.
        let synthetic = repo.join("data").join("synthetic");
        std::fs::create_dir_all(&synthetic).expect("mkdir");
        std::fs::write(synthetic.join(MANIFEST_FILE), manifest_for(LINES)).expect("write");
        std::fs::write(synthetic.join("examples.jsonl"), LINES).expect("write");
        assert!(load_real(&synthetic, None, &Limits::default()).is_ok());

        // A directory that doesn't resolve can't be placed: refused.
        let err = load_real(&tmp.join("missing"), None, &Limits::default()).expect_err("missing");
        assert!(matches!(err, Error::Undecided(_)), "{err}");
    }

    /// A link from outside to a dataset inside a work tree is followed before the check.
    #[cfg(unix)]
    #[test]
    fn load_real_follows_a_link_into_a_work_tree() {
        let tmp = scratch_outside_any_repository("dataset-real-link");
        let repo = tmp.join("repo");
        std::fs::create_dir_all(repo.join(".git")).expect("mkdir .git");
        write_real(&repo.join("real"));
        let link = tmp.join("link");
        std::os::unix::fs::symlink(repo.join("real"), &link).expect("link");
        assert!(matches!(load_real(&link, None, &Limits::default()), Err(Error::RealInRepository(_))));
        // A linked parent too.
        let parent = tmp.join("parent");
        std::os::unix::fs::symlink(&repo, &parent).expect("link");
        assert!(matches!(load_real(&parent.join("real"), None, &Limits::default()), Err(Error::RealInRepository(_))));
    }

    /// A file of a dataset that is not synthetic, outside every repository by its path, that has
    /// another name inside one: refused, whichever file it is, saying what to do; a copy is read.
    #[cfg(unix)]
    #[test]
    fn load_real_refuses_a_hard_linked_file() {
        let tmp = scratch_outside_any_repository("dataset-real-hard-link");
        let repo = tmp.join("repo");
        std::fs::create_dir_all(repo.join(".git")).expect("mkdir .git");
        for linked in [MANIFEST_FILE, "examples.jsonl"] {
            let dir = tmp.join(format!("linked-{linked}"));
            write_real(&dir);
            std::fs::hard_link(dir.join(linked), repo.join(linked)).expect("hard link");
            let err = load_real(&dir, None, &Limits::default()).expect_err(linked);
            assert!(matches!(&err, Error::RealHardLinked { path, links: 2 } if path.ends_with(linked)), "{err:?}");
            assert!(err.to_string().contains("`cp -R OLD NEW`"), "{err}");

            let copy = tmp.join(format!("copy-{linked}"));
            std::fs::create_dir_all(&copy).expect("mkdir");
            for file in [MANIFEST_FILE, "examples.jsonl"] {
                std::fs::copy(dir.join(file), copy.join(file)).expect("copy");
            }
            assert!(load_real(&copy, None, &Limits::default()).is_ok(), "a copy is read");
            // `load`, for a project's own private data, doesn't look at links.
            let private = Limits { require_synthetic: false, ..Limits::default() };
            assert!(load(&dir, None, &private).is_ok());
        }
        // A synthetic dataset may be linked.
        let synthetic = tmp.join("synthetic");
        std::fs::create_dir_all(&synthetic).expect("mkdir");
        std::fs::write(synthetic.join(MANIFEST_FILE), manifest_for(LINES)).expect("write");
        std::fs::write(synthetic.join("examples.jsonl"), LINES).expect("write");
        std::fs::hard_link(synthetic.join("examples.jsonl"), repo.join("synthetic.jsonl")).expect("hard link");
        assert!(load_real(&synthetic, None, &Limits::default()).is_ok());
    }

    /// What a link count decides, on every host: a count over 1 refuses, no way to count refuses
    /// nothing, and a failed count is undecided.
    #[test]
    fn link_counts_decide() {
        let path = Path::new("examples.jsonl");
        assert!(refuse_linked(path, Ok(1)).is_ok());
        assert!(matches!(refuse_linked(path, Ok(3)), Err(Error::RealHardLinked { links: 3, .. })));
        assert!(refuse_linked(path, Err(std::io::ErrorKind::Unsupported.into())).is_ok());
        assert!(matches!(refuse_linked(path, Err(std::io::ErrorKind::PermissionDenied.into())), Err(Error::Undecided(_))));
    }

    /// A `.git` that can't be looked up, for a reason other than that there is none, decides nothing.
    #[cfg(unix)]
    #[test]
    fn a_git_entry_that_cannot_be_looked_up_is_undecided() {
        let tmp = Scratch::new("dataset-real-undecided");
        let file = tmp.join("file");
        std::fs::write(&file, "").expect("write");
        // `file/.git` fails with "not a directory".
        assert!(matches!(repository_around(&file), Err(Error::Undecided(_))));
    }

    /// A line error in a dataset that is not synthetic says what kind of error and where, never
    /// what the line holds; in a synthetic one it keeps the detail.
    #[test]
    fn line_errors_of_a_real_dataset_never_quote_the_line() {
        let leaky = "leaky-example-text";
        let mut real = sample(LINES);
        real.provenance.synthetic = false;
        let mut real_records = record_sample(RECORD_LINES);
        real_records.provenance.synthetic = false;
        let allow = Limits { require_synthetic: false, ..Limits::default() };
        let cases: &[(&Manifest, String)] = &[
            (&real, format!("{{\"id\":\"a\",\"input\":\"x\",\"label\":\"ham\",\"meta\":\"{leaky}\"}}\n")),
            (&real, format!("{{\"id\":\"a\",\"input\":\"x\",\"label\":\"ham\",\"{leaky}\":1}}\n")),
            (&real_records, format!("{{\"id\":\"a\",\"record\":{{\"os\":\"{leaky}\"}},\"label\":\"real\"}}\n")),
            (&real_records, format!("{{\"id\":\"a\",\"record\":{{\"{leaky}\":1}},\"label\":\"real\"}}\n")),
        ];
        for (manifest, line) in cases {
            let text = serde_json::to_string(manifest).expect("serializes");
            let err = verify(&text, line.as_bytes(), None, &allow).expect_err(line).to_string();
            assert!(err.starts_with("dataset line 1:") && err.contains(WITHHELD) && !err.contains(leaky), "{line}: {err}");
            // The same line in a synthetic dataset names what is wrong, quoting it.
            let mut synthetic = (*manifest).clone();
            synthetic.provenance.synthetic = true;
            let text = serde_json::to_string(&synthetic).expect("serializes");
            let err = verify(&text, line.as_bytes(), None, &Limits::default()).expect_err(line).to_string();
            assert!(err.contains(leaky), "{line}: {err}");
        }
        // A syntax error names only a position, and is kept.
        let text = serde_json::to_string(&real).expect("serializes");
        let err = verify(&text, b"{\"id\":\"a\",\"input\":\"x\" oops", None, &allow).expect_err("syntax").to_string();
        assert!(err.contains("at line 1 column") && !err.contains(WITHHELD), "{err}");
    }

    #[test]
    fn plain_file_names() {
        for ok in ["examples.jsonl", "a", "data.v2.jsonl", "conx.jsonl", "COM10", "com0", "LPT", "x y.jsonl"] {
            assert!(is_plain_file_name(ok), "{ok}");
        }
        let bad = [
            "",
            ".",
            "..",
            "a/b",
            "a\\b",
            "../x",
            "/etc/passwd",
            "C:examples.jsonl",
            "C:\\x",
            "c:",
            "a:stream",
            "\\\\host\\share",
            "CON",
            "con",
            "Con.jsonl",
            "PRN",
            "AUX.txt",
            "NUL",
            "nul.jsonl",
            "COM1",
            "com9.jsonl",
            "LPT1",
            "lpt9",
            "CONIN$",
            "COM\u{b9}",
            "CON .txt",
            "x.",
            "x ",
            "a\0b",
            "a\nb",
            "a*",
            "a?",
            "a|b",
            "<a>",
            "\"a\"",
        ];
        for name in bad {
            assert!(!is_plain_file_name(name), "{name:?}");
        }
    }

    #[test]
    fn manifest_refuses_unplain_file_names() {
        let good = manifest_for(LINES);
        for name in ["C:examples.jsonl", "CON", "nul.jsonl", "a\\\\b", "..", "Manifest.JSON"] {
            let t = good.replace("\"examples.jsonl\"", &format!("\"{name}\""));
            assert!(Manifest::parse(&t, &Limits::default()).is_err(), "{name}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_are_not_followed() {
        let dir = Scratch::new("dataset-link");
        let outside = Scratch::new("dataset-outside");
        std::fs::write(outside.join("examples.jsonl"), LINES).expect("write");
        std::fs::write(dir.join(MANIFEST_FILE), manifest_for(LINES)).expect("write");
        std::os::unix::fs::symlink(outside.join("examples.jsonl"), dir.join("examples.jsonl")).expect("link");
        let err = load(&dir, None, &Limits::default()).expect_err("symlinked examples");
        assert!(matches!(err, Error::Io(ref e) if e.contains("not a regular file")), "{err}");
        // A symlinked manifest too.
        let dir2 = Scratch::new("dataset-link2");
        std::fs::write(outside.join(MANIFEST_FILE), manifest_for(LINES)).expect("write");
        std::fs::write(dir2.join("examples.jsonl"), LINES).expect("write");
        std::os::unix::fs::symlink(outside.join(MANIFEST_FILE), dir2.join(MANIFEST_FILE)).expect("link");
        assert!(matches!(load(&dir2, None, &Limits::default()), Err(Error::Io(_))));
    }

    #[test]
    fn a_directory_is_not_a_dataset_file() {
        let dir = Scratch::new("dataset-dir");
        std::fs::create_dir(dir.join(MANIFEST_FILE)).expect("mkdir");
        assert!(matches!(load(&dir, None, &Limits::default()), Err(Error::Io(_))));
    }

    /// A forged manifest with a huge label set must not make each example's label check linear in
    /// it: 300 000 labels and 100 000 examples all using the last label would be 3 * 10^10
    /// comparisons with a scan.
    #[test]
    fn many_labels_do_not_make_parsing_quadratic() {
        let labels: Vec<String> = (0..300_000).map(|i| format!("l{i:07}")).collect();
        let last = labels.last().expect("labels").clone();
        let lines: String = (0..100_000).map(|i| format!("{{\"id\":\"{i}\",\"input\":\"\",\"label\":\"{last}\"}}\n")).collect();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let r = parse_examples(lines.as_bytes(), &labels, &Limits::default()).map(|e| e.len());
            let _ = tx.send(r.ok());
        });
        // A generous cap, not a measurement: the scan takes minutes, the set well under a second.
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(30)).expect("parsed within the cap"), Some(100_000));
    }

    #[test]
    fn a_pin_is_checked_before_the_examples_are_read() {
        let wrong = format!("{ID_PREFIX}{}", "1".repeat(64));
        // Bytes that would fail to parse: a pin mismatch is reported first, without parsing them.
        let err = verify(&manifest_for(LINES), b"not json", Some(&wrong), &Limits::default()).expect_err("pin");
        assert!(matches!(err, Error::HashMismatch { .. }), "{err}");
    }

    /// The hash is part of the format: pin the fixture's id so a change to the canonical form
    /// can't pass unnoticed.
    #[test]
    fn canonical_form_is_pinned() {
        let ex = parse_examples(LINES.as_bytes(), &labels(), &Limits::default()).expect("parses");
        assert_eq!(canonical(&ex), LINES.as_bytes());
        assert_eq!(version_id(&sample(LINES), &ex), PINNED);
        assert_eq!(sample(LINES).examples.id, PINNED);
    }

    const RECORD_SCHEMA: &str = r#"{"name":"flaky","version":1,"fields":[
        {"name":"reruns","type":"number","default":0},
        {"name":"os","type":"category","values":["linux","macos"],"encoding":"one_hot"},
        {"name":"changed","type":"paths","prefixes":["crates/","docs/"],"max":4}
    ]}"#;

    const RECORD_LINES: &str = concat!(
        "{\"id\":\"r1\",\"record\":{\"changed\":[\"crates/a.rs\"],\"os\":\"linux\",\"reruns\":2.0},\"label\":\"real\"}\n",
        "{\"id\":\"r2\",\"input\":\"test_x timed out\",\"record\":{\"reruns\":0.5},\"label\":\"flake\"}\n",
    );

    fn record_sample(lines: &str) -> Manifest {
        let mut m = sample("");
        m.name = "toy-flaky".to_owned();
        m.labels = vec!["flake".to_owned(), "real".to_owned()];
        m.schema = Some(Schema::parse(RECORD_SCHEMA).expect("schema"));
        let examples = parse_examples_with(lines.as_bytes(), &m.labels, m.schema.as_ref(), &Limits::default()).expect("fixture parses");
        m.examples.count = examples.len() as u64;
        m.examples.id = version_id(&m, &examples);
        m
    }

    #[test]
    fn a_dataset_of_records_loads_and_its_id_is_pinned() {
        let dir = Scratch::new("dataset-records");
        let m = record_sample(RECORD_LINES);
        std::fs::write(dir.join(MANIFEST_FILE), serde_json::to_string_pretty(&m).expect("serializes")).expect("write");
        std::fs::write(dir.join("examples.jsonl"), RECORD_LINES).expect("write");
        let ds = load(&dir, Some(RECORD_PINNED), &Limits::default()).expect("verifies against the pin");
        assert_eq!(ds.examples().len(), 2);
        assert_eq!(ds.manifest().schema, m.schema);
        assert_eq!(ds.examples()[1].input.as_deref(), Some("test_x timed out"));
        assert_eq!(canonical(ds.examples()), RECORD_LINES.as_bytes(), "the fixture is written canonically");
        let h = header(&m);
        assert!(h.ends_with(b",\"schema\":{\"name\":\"flaky\",\"version\":1,\"fields\":[{\"name\":\"reruns\",\"type\":\"number\",\"default\":0.0},{\"name\":\"os\",\"type\":\"category\",\"values\":[\"linux\",\"macos\"],\"encoding\":\"one_hot\"},{\"name\":\"changed\",\"type\":\"paths\",\"prefixes\":[\"crates/\",\"docs/\"],\"max\":4}]}}\n"));
    }

    #[test]
    fn a_record_is_normalized_before_it_is_hashed() {
        let m = record_sample(RECORD_LINES);
        let messy = concat!(
            "{\"label\":\"real\",\"record\":{\"reruns\":2,\"os\":\"linux\",\"changed\":[\"crates/a.rs\",\"crates/a.rs\"]},\"id\":\"r1\"}\n",
            "{\"id\":\"r2\",\"input\":\"test_x timed out\",\"record\":{\"reruns\":5e-1,\"os\":null},\"label\":\"flake\"}",
        );
        let text = serde_json::to_string(&m).expect("serializes");
        let ds = verify(&text, messy.as_bytes(), Some(RECORD_PINNED), &Limits::default()).expect("same dataset");
        assert_eq!(canonical(ds.examples()), RECORD_LINES.as_bytes());
    }

    #[test]
    fn the_id_covers_the_schema_and_the_records() {
        let m = record_sample(RECORD_LINES);
        let examples = parse_examples_with(RECORD_LINES.as_bytes(), &m.labels, m.schema.as_ref(), &Limits::default()).expect("parses");
        let mut other = m.clone();
        other.schema = Some(Schema::parse(&RECORD_SCHEMA.replace("\"max\":4", "\"max\":5")).expect("schema"));
        assert_ne!(version_id(&other, &examples), m.examples.id, "the schema is covered");
        let mut edited = examples.clone();
        edited[0].record = Some(Record::new());
        assert_ne!(version_id(&m, &edited), m.examples.id, "the records are covered");
    }

    #[test]
    fn records_and_schemas_must_agree() {
        let m = record_sample(RECORD_LINES);
        let schema = m.schema.as_ref();
        let l = Limits::default();
        let cases: &[(&str, Option<&Schema>, &str)] = &[
            ("{\"id\":\"a\",\"input\":\"x\",\"label\":\"real\"}\n", schema, "missing field `record`"),
            ("{\"id\":\"a\",\"record\":{\"reruns\":true},\"label\":\"real\"}\n", schema, "field `reruns` is a boolean, not a number"),
            ("{\"id\":\"a\",\"record\":{\"os\":\"beos\"},\"label\":\"real\"}\n", schema, "field `os`"),
            ("{\"id\":\"a\",\"record\":{\"other\":1},\"label\":\"real\"}\n", schema, "field `other` is not a field of tot-record:flaky/v1"),
            ("{\"id\":\"a\",\"record\":{\"os\":\"linux\",\"os\":\"macos\"},\"label\":\"real\"}\n", schema, "twice"),
            ("{\"id\":\"a\",\"record\":{},\"label\":\"real\"}\n", None, "no schema"),
            ("{\"id\":\"a\",\"label\":\"real\"}\n", None, "missing field `input`"),
        ];
        for (line, schema, needle) in cases {
            match parse_examples_with(line.as_bytes(), &m.labels, *schema, &l) {
                Err(Error::Line { line: 1, reason }) => assert!(reason.contains(needle), "{line}: {reason}"),
                other => panic!("{line} gave {other:?}"),
            }
        }
        // A record example with neither input nor any field is fine: every field may be missing.
        assert!(parse_examples_with(b"{\"id\":\"a\",\"record\":{},\"label\":\"real\"}\n", &m.labels, schema, &l).is_ok());
        assert!(Manifest::parse(&serde_json::to_string(&m).expect("json").replace("\"version\":1", "\"version\":0"), &l).is_err());
    }

    /// A dataset of strings has the header it had before records existed: no `schema` key.
    #[test]
    fn a_dataset_without_a_schema_keeps_its_header() {
        let h = String::from_utf8(header(&sample(LINES))).expect("utf8");
        assert!(!h.contains("schema"), "{h}");
        assert!(!serde_json::to_string(&sample(LINES)).expect("json").contains("schema"));
    }

    const RECORD_PINNED: &str = "sha256:a633f90dbb5e70eb8fee228e6bb917895432776ce4479aecbd3fc388513d3301";
    const EMPTY: &str = "sha256:02ffa55e863eb806c4516dbcf34e4ba8ace6e9c9b161209a6c0bc5135937d14f";
    const PINNED: &str = "sha256:61aeb47b69ead47303a7f0fbbb1e9b4488d497e597ca587e86f159745fabede5";
}
