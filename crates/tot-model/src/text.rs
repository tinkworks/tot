//! Text features: a TF-IDF vector over words and character n-grams, for free text such as issue and
//! request bodies (docs/features.md#text, #128).
//!
//! [`terms`] reads a text (UTF-8, up to [`MAX_TEXT`] bytes) and counts its terms: words (`w:`),
//! character n-grams of [`NGRAM_MIN`] to [`NGRAM_MAX`] code points (`c:`), the hosts of its URLs
//! (`h:`) and two marks (`m:url`, `m:code_fence`). A text model is a format-2 model file
//! (docs/model-format.md#text-models) whose feature names are its vocabulary and whose `text.idf`
//! holds one inverse document frequency per term. [`fits`] checks a [`LoadedModel`] against this
//! version and wraps it in a [`TextModel`], which turns a text into the model's input: for each
//! vocabulary term, `(1 + ln tf) * idf`, then the vector divided by its L2 norm.
//!
//! The rules:
//!
//! - **Exactly defined.** Normalization lowercases ASCII letters only, removes a fixed list of
//!   invisible code points and reads a fixed list of spaces and every control as a space. It uses no
//!   Unicode table, so a new Rust or Unicode version cannot change a term. Every list here is part
//!   of version [`VERSION`]; `the_spec_is_pinned` hashes them. [`Version::V2`] adds NFKC and case
//!   folding with the tables of one Unicode version, which its tag names.
//! - **Deterministic.** `ln` is [`math::ln`](crate::math::ln), tot's own; the squares are summed in
//!   vocabulary order; `sqrt` and `/` are IEEE 754 basic operations, correctly rounded everywhere.
//!   The `bit_exact` test pins the vectors and margins of a small text model.
//! - **Bounded.** At most [`MAX_TEXT`] bytes are read, so the work is linear in them whatever the
//!   caller passes; the vocabulary is bounded by the loader (`Limits::max_vocabulary`).
//! - **Refuses what it cannot read.** A text that is not UTF-8 in the part read is
//!   [`EvalError::NotUtf8`]; a text with no vocabulary term is [`EvalError::NoKnownTerms`] when
//!   scored, never a score of the bias alone.
#![deny(clippy::arithmetic_side_effects)]

use std::collections::BTreeMap;

use crate::math::ln;
use crate::{Decision, EvalError, LoadedModel, Model, Precision};

mod index;
mod unicode;

use index::{Index, Kind, Padded};

/// The version of the text features: normalization, the term kinds and every list and cap below.
pub const VERSION: u32 = 1;

/// What a text model records in its `meta`, under [`META_KEY`].
pub const TAG: &str = "tot-text-features-v1";

/// What a model of [`Version::V2`] records there: its Unicode tables are part of the version.
pub const TAG_V2: &str = "tot-text-features-v2+unicode-16.0";

/// The versions of the text features that this build reads. A model names its own by tag, and
/// [`fits`] reads each by its own rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Version {
    /// [`TAG`]: only ASCII letters are lowercased, and no Unicode table is used.
    V1,
    /// [`TAG_V2`]: as version 1, and each line is also put in NFKC and case-folded, so fullwidth
    /// `ＦＲＥＥ` is `free` and `É` is `é`.
    V2,
}

impl Version {
    /// Every version, oldest first.
    pub const ALL: &[Version] = &[Version::V1, Version::V2];

    /// What a model of this version records in its `meta`, under [`META_KEY`].
    pub const fn tag(self) -> &'static str {
        match self {
            Version::V1 => TAG,
            Version::V2 => TAG_V2,
        }
    }

    /// The version that `tag` names, if this build reads it.
    pub fn from_tag(tag: &str) -> Option<Version> {
        Version::ALL.iter().copied().find(|v| v.tag() == tag)
    }
}

/// The `meta` key that names a model's feature set, as for the string features.
pub const META_KEY: &str = crate::features::META_KEY;

/// The most bytes of a text that are read: the first ones, backed up to a character boundary.
pub const MAX_TEXT: usize = 16_384;

/// The shortest and longest character n-grams, in code points.
pub const NGRAM_MIN: usize = 3;
pub const NGRAM_MAX: usize = 5;

/// The longest word that is a term, in bytes; a longer one gives no word term (its n-grams still
/// count).
pub const MAX_WORD: usize = 64;

/// The longest host that is a term, in bytes (a DNS name's limit); a longer one gives none.
pub const MAX_HOST: usize = 253;

/// The prefixes of the four kinds of term.
pub const WORD: &str = "w:";
pub const NGRAM: &str = "c:";
pub const HOST: &str = "h:";
pub const MARK: &str = "m:";

/// The marks: one per URL, one per code fence line. [`MARK`], then one of the two below.
pub const URL_MARK: &str = "m:url";
pub const FENCE_MARK: &str = "m:code_fence";
const URL: &str = "url";
const FENCE: &str = "code_fence";

/// Code points removed before anything else is read: soft hyphen, zero-width space, non-joiner and
/// joiner, word joiner, byte order mark. Sorted.
const IGNORED: &[char] = &['\u{ad}', '\u{200b}', '\u{200c}', '\u{200d}', '\u{2060}', '\u{feff}'];

/// Code points above ASCII read as a space: Unicode's `White_Space` (PropList.txt) outside ASCII,
/// fixed here as a list. Sorted.
const SPACES: &[char] = &[
    '\u{85}', '\u{a0}', '\u{1680}', '\u{2000}', '\u{2001}', '\u{2002}', '\u{2003}', '\u{2004}', '\u{2005}', '\u{2006}', '\u{2007}',
    '\u{2008}', '\u{2009}', '\u{200a}', '\u{2028}', '\u{2029}', '\u{202f}', '\u{205f}', '\u{3000}',
];

/// What starts a URL, after normalization, where the code point before is not an ASCII letter or
/// digit. Sorted.
const URL_STARTS: &[&str] = &["http://", "https://", "www."];

/// What ends a URL, besides a space and the end of the line. Sorted.
const URL_ENDS: &[char] = &['"', '\'', '(', ')', '<', '>', '[', ']', '`', '{', '}'];

/// What ends a URL's host: the path, query, fragment or port. Sorted.
const HOST_ENDS: &[char] = &['#', '/', ':', '?'];

/// What a code fence line starts with, after at most [`FENCE_INDENT`] spaces: at least
/// [`FENCE_LEN`] of one of these.
const FENCE_CHARS: &[char] = &['`', '~'];
const FENCE_INDENT: usize = 3;
const FENCE_LEN: usize = 3;

/// A code point as normalized: `None` if it is removed, a space for a space or a control, ASCII
/// letters in lower case, every other code point as it is.
fn normalize(c: char) -> Option<char> {
    if IGNORED.contains(&c) {
        None
    } else if c == ' ' || c <= '\u{1f}' || ('\u{7f}'..='\u{9f}').contains(&c) || SPACES.contains(&c) {
        Some(' ')
    } else {
        Some(c.to_ascii_lowercase())
    }
}

/// A code point a word is made of: an ASCII letter or digit, or any code point above ASCII that
/// normalization keeps as it is and is not a space.
fn word_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || (!c.is_ascii() && normalize(c) == Some(c) && c != ' ')
}

/// The read part of `text`: its first [`MAX_TEXT`] bytes, less the start of a character the cap
/// cuts, which must be UTF-8. Whether bytes were left unread. Only the bytes read decide either.
fn read(text: &[u8]) -> Result<(&str, bool), EvalError> {
    let truncated = text.len() > MAX_TEXT;
    let part = text.get(..MAX_TEXT).unwrap_or(text);
    let refuse = |e: std::str::Utf8Error| EvalError::NotUtf8 { valid_up_to: e.valid_up_to() };
    match std::str::from_utf8(part) {
        Ok(s) => Ok((s, truncated)),
        // The read part ends inside a character: the cap cut it, so it is dropped.
        Err(e) if truncated && e.error_len().is_none() => {
            std::str::from_utf8(part.get(..e.valid_up_to()).unwrap_or_default()).map(|s| (s, truncated)).map_err(refuse)
        }
        Err(e) => Err(refuse(e)),
    }
}

/// A code fence line: at most [`FENCE_INDENT`] spaces, then at least [`FENCE_LEN`] backticks or
/// tildes (the same one), then anything (an info string), but no backtick after backticks: that
/// line is inline code, whose text a reader sees (`CommonMark` 4.5).
fn fence(line: &str) -> bool {
    let rest = line.trim_start_matches(' ');
    let indent = line.len().saturating_sub(rest.len());
    let Some(first) = rest.chars().next().filter(|c| FENCE_CHARS.contains(c)) else {
        return false;
    };
    let info = rest.trim_start_matches(first);
    let run = rest.len().saturating_sub(info.len()); // both fence characters are one byte
    indent <= FENCE_INDENT && run >= FENCE_LEN && !(first == '`' && info.contains('`'))
}

/// The text as the terms see it, with its marks and hosts.
struct Normalized {
    /// One space, then the normalized text with URLs and fence lines taken out and every run of
    /// spaces as one, then one space; empty if nothing is left.
    chars: String,
    urls: u32,
    fences: u32,
    hosts: Vec<String>,
}

impl Normalized {
    fn of(version: Version, text: &str) -> Normalized {
        let mut n = Normalized { chars: String::from(" "), urls: 0, fences: 0, hosts: Vec::new() };
        let mut line = String::new();
        for raw in text.split(['\n', '\r']) {
            if fence(raw) {
                n.fences = n.fences.saturating_add(1);
                n.space();
                continue;
            }
            line.clear();
            line.extend(raw.chars().filter_map(normalize));
            // ASCII is in NFKC, and its capitals are already in lower case.
            if version == Version::V2 && !line.is_ascii() {
                line = unicode::fold(&line);
            }
            n.add_line(&line);
            n.space();
        }
        if n.chars == " " {
            n.chars.clear();
        }
        n
    }

    fn push(&mut self, c: char) {
        if c != ' ' || !self.chars.ends_with(' ') {
            self.chars.push(c);
        }
    }

    fn space(&mut self) {
        self.push(' ');
    }

    /// A normalized line: URLs out, each with its mark and host; the rest in.
    fn add_line(&mut self, line: &str) {
        let mut i = 0;
        let mut prev: Option<char> = None;
        while let Some(rest) = line.get(i..) {
            let Some(c) = rest.chars().next() else { break };
            let at_url = !prev.is_some_and(|p| p.is_ascii_alphanumeric()) && URL_STARTS.iter().any(|s| rest.starts_with(s));
            if at_url {
                let len = rest.find(|c: char| c == ' ' || URL_ENDS.contains(&c)).unwrap_or(rest.len());
                self.url(rest.get(..len).unwrap_or_default());
                self.space();
                i = i.saturating_add(len);
                prev = Some(' ');
                continue;
            }
            self.push(c);
            prev = Some(c);
            i = i.saturating_add(c.len_utf8());
        }
    }

    /// A URL's mark, and its host if it has one of at most [`MAX_HOST`] bytes: after the scheme
    /// and any `user@`, before the path, query, fragment or port, without a leading `www.` or
    /// trailing ASCII punctuation (the sentence's, or Markdown's `**`).
    fn url(&mut self, url: &str) {
        self.urls = self.urls.saturating_add(1);
        // Only a scheme at the start: `www.a.example/?u=http://b.example` is on `www.a.example`.
        let rest = url.strip_prefix("https://").or_else(|| url.strip_prefix("http://")).unwrap_or(url);
        let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
        let host = authority.rsplit('@').next().unwrap_or_default();
        let host = host.split(|c: char| HOST_ENDS.contains(&c)).next().unwrap_or_default();
        let host = host.strip_prefix("www.").unwrap_or(host).trim_end_matches(|c: char| c.is_ascii_punctuation());
        if !host.is_empty() && host.len() <= MAX_HOST {
            self.hosts.push(host.to_owned());
        }
    }
}

/// Calls `f` with every term of a normalized text but its n-grams, once per occurrence, by its kind
/// and what follows the prefix: the marks, the hosts, then the words.
fn for_each_token(n: &Normalized, mut f: impl FnMut(Kind, &str)) {
    for _ in 0..n.urls {
        f(Kind::Mark, URL);
    }
    for _ in 0..n.fences {
        f(Kind::Mark, FENCE);
    }
    for host in &n.hosts {
        f(Kind::Host, host);
    }
    for word in n.chars.split(|c: char| !word_char(c)).filter(|w| !w.is_empty() && w.len() <= MAX_WORD) {
        f(Kind::Word, word);
    }
}

/// Calls `f` with where every n-gram of a normalized text, from [`NGRAM_MIN`] to [`NGRAM_MAX`] code
/// points, starts and ends.
fn for_each_ngram(n: &Normalized, mut f: impl FnMut(usize, usize)) {
    let starts: Vec<usize> = n.chars.char_indices().map(|(i, _)| i).chain([n.chars.len()]).collect();
    for len in NGRAM_MIN..=NGRAM_MAX {
        for (start, end) in starts.iter().zip(starts.get(len..).unwrap_or_default()) {
            f(*start, *end);
        }
    }
}

/// Every term of a text and how often it occurs: what a trainer builds a vocabulary and document
/// frequencies from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Terms {
    counts: BTreeMap<String, u32>,
    truncated: bool,
}

impl Terms {
    /// Each term with its count, in the terms' byte order.
    pub fn counts(&self) -> &BTreeMap<String, u32> {
        &self.counts
    }

    /// Whether the text was longer than [`MAX_TEXT`] and only its start was read.
    pub fn truncated(&self) -> bool {
        self.truncated
    }
}

/// The terms of `text` in version 1 with their counts, as [`terms_of`] gives them.
pub fn terms(text: &[u8]) -> Result<Terms, EvalError> {
    terms_of(Version::V1, text)
}

/// The terms of `text` in `version` with their counts. Refuses a text that is not UTF-8 in the part
/// read.
pub fn terms_of(version: Version, text: &[u8]) -> Result<Terms, EvalError> {
    let (s, truncated) = read(text)?;
    let n = Normalized::of(version, s);
    let mut counts = BTreeMap::new();
    let mut count = |kind: Kind, body: &str| {
        let c: &mut u32 = counts.entry([kind.prefix(), body].concat()).or_default();
        *c = c.saturating_add(1);
    };
    for_each_token(&n, &mut count);
    for_each_ngram(&n, |start, end| count(Kind::Ngram, n.chars.get(start..end).unwrap_or_default()));
    Ok(Terms { counts, truncated })
}

/// Why a model does not read these text features ([`fits`]).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Unfit {
    /// The model's `meta` names another feature set under [`META_KEY`], or none.
    #[error("the model's meta names the feature set {got:?}, not {expected:?} or a later version this build reads")]
    Tag { expected: &'static str, got: Option<String> },
    /// The model has no `text` block, so no IDF weights.
    #[error("the model has no text block (format 2)")]
    NotText,
    /// The model reads its inputs at `f32`; a TF-IDF value is used as computed.
    #[error("the model reads its input at f32; a text model reads it at f64")]
    Precision,
    /// A feature name is not a term the model's version can produce, so it would never match.
    #[error("feature {index} ({term:?}) is not a term of the model's text features: {reason}")]
    Term { index: usize, term: String, reason: &'static str },
}

/// Why `term` is not one `version` can produce, if it is not.
fn bad_term(version: Version, term: &str) -> Option<&'static str> {
    if version == Version::V2 && !unicode::is_folded(term) {
        return Some("not in NFKC and case-folded");
    }
    let kept = |c: char| normalize(c) == Some(c);
    if let Some(body) = term.strip_prefix(WORD) {
        (body.is_empty() || body.len() > MAX_WORD || !body.chars().all(|c| word_char(c) && kept(c)))
            .then_some("not a normalized word of 1 to 64 bytes")
    } else if let Some(body) = term.strip_prefix(NGRAM) {
        let n = body.chars().count();
        (!(NGRAM_MIN..=NGRAM_MAX).contains(&n) || !body.chars().all(kept) || body.contains("  "))
            .then_some("not a normalized n-gram of 3 to 5 code points")
    } else if let Some(body) = term.strip_prefix(HOST) {
        let bad = |c: char| !kept(c) || c == ' ' || c == '@' || URL_ENDS.contains(&c) || HOST_ENDS.contains(&c);
        (body.is_empty() || body.len() > MAX_HOST || body.chars().any(bad) || body.ends_with(|c: char| c.is_ascii_punctuation()))
            .then_some("not a normalized host of 1 to 253 bytes")
    } else if term.starts_with(MARK) {
        (term != URL_MARK && term != FENCE_MARK).then_some("not a known mark")
    } else {
        Some("no known prefix (w:, c:, h:, m:)")
    }
}

/// Checks that `model` reads these text features and wraps it: its `meta` has the tag of a
/// [`Version`] under [`META_KEY`], it has a `text` block, reads its input at `f64`, and every feature
/// name is a term of that version.
pub fn fits(model: LoadedModel) -> Result<TextModel, Unfit> {
    let tag = model.meta().get(META_KEY);
    let Some(version) = tag.and_then(|t| Version::from_tag(t)) else {
        return Err(Unfit::Tag { expected: TAG, got: tag.cloned() });
    };
    if model.idf().is_none() {
        return Err(Unfit::NotText);
    }
    if model.input_precision() != Precision::F64 {
        return Err(Unfit::Precision);
    }
    for i in 0..model.features() {
        // The loader requires names with a text block, unique and non-empty.
        let term = model.feature_name(i).unwrap_or_default();
        if let Some(reason) = bad_term(version, term) {
            return Err(Unfit::Term { index: i, term: term.to_owned(), reason });
        }
    }
    let index = Index::new(&model);
    let tf_weights = (0..TF_WEIGHTS).map(tf_weight).collect();
    Ok(TextModel { version, model, index, tf_weights })
}

/// How many of the smallest term counts have their [`tf_weight`] kept.
const TF_WEIGHTS: u32 = 256;

/// What a term that occurs `tf` times weighs before its IDF.
fn tf_weight(tf: u32) -> f64 {
    1.0 + ln(f64::from(tf.max(1)))
}

/// A model that reads these text features: [`fits`] made it. It scores a text, refusing one it
/// cannot read or that has no term of its vocabulary.
#[derive(Clone, Debug)]
pub struct TextModel {
    version: Version,
    model: LoadedModel,
    index: Index,
    /// The [`tf_weight`] of each count below [`TF_WEIGHTS`].
    tf_weights: Vec<f64>,
}

/// A text's input to a [`TextModel`]: one TF-IDF value per vocabulary term, in vocabulary order.
#[derive(Clone, Debug, PartialEq)]
pub struct TextFeatures {
    values: Vec<f64>,
    matched: usize,
    truncated: bool,
}

impl TextFeatures {
    /// The values, in the model's feature order. Each is at least 0; their squares sum to about 1,
    /// or every value is 0 when no term matched.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// How many distinct vocabulary terms the text has.
    pub fn matched(&self) -> usize {
        self.matched
    }

    /// Whether the text was longer than [`MAX_TEXT`] and only its start was read.
    pub fn truncated(&self) -> bool {
        self.truncated
    }
}

impl TextModel {
    /// The model inside.
    pub fn model(&self) -> &LoadedModel {
        &self.model
    }

    /// The version of the text features the model reads.
    pub fn version(&self) -> Version {
        self.version
    }

    /// The model inside, unwrapped.
    pub fn into_model(self) -> LoadedModel {
        self.model
    }

    /// The TF-IDF vector of `text` over this model's vocabulary: for each term, `(1 + ln tf) * idf`,
    /// then each divided by the square root of the sum of their squares, summed in vocabulary
    /// order. All zeros when no term matched. Refuses a text that is not UTF-8 in the part read.
    pub fn extract(&self, text: &[u8]) -> Result<TextFeatures, EvalError> {
        let (s, truncated) = read(text)?;
        let n = Normalized::of(self.version, s);
        let mut counts = vec![0u32; self.model.features()];
        // One bit for each feature counted, to go through them in order without a look at the rest.
        let mut counted = vec![0u64; counts.len().div_ceil(64)];
        let mut count = |feature: Option<usize>| {
            let Some(i) = feature else { return };
            if let (Some(c), Some(bits)) = (counts.get_mut(i), counted.get_mut(i / 64)) {
                *c = c.saturating_add(1);
                *bits |= 1 << (i % 64);
            }
        };
        for_each_token(&n, |kind, body| count(self.index.term(&self.model, kind, body)));
        let text = Padded::new(&n.chars);
        for_each_ngram(&n, |start, end| count(self.index.ngram(&self.model, &text, start, end)));

        let idf = self.model.idf().unwrap_or_default();
        let mut weighted: Vec<(usize, f64)> = Vec::new();
        for (word, bits) in counted.iter().enumerate() {
            let mut bits = *bits;
            while bits != 0 {
                let i = word.saturating_mul(64).saturating_add(bits.trailing_zeros() as usize);
                bits &= bits.wrapping_sub(1);
                let tf = counts.get(i).copied().unwrap_or_default();
                let weight = usize::try_from(tf).ok().and_then(|tf| self.tf_weights.get(tf).copied()).unwrap_or_else(|| tf_weight(tf));
                weighted.push((i, weight * idf.get(i).copied().unwrap_or(0.0)));
            }
        }
        let mut squares = 0.0;
        for (_, x) in &weighted {
            squares += x * x;
        }
        let norm = squares.sqrt();
        let mut values = vec![0.0; self.model.features()];
        for (i, x) in &weighted {
            if let Some(v) = values.get_mut(*i) {
                *v = x / norm;
            }
        }
        Ok(TextFeatures { values, matched: weighted.len(), truncated })
    }

    /// The decision for `text`, with its explanation: each term's contribution, named by the term
    /// ([`Decision::drivers`] ranks them). Refuses a text with no vocabulary term.
    pub fn evaluate(&self, text: &[u8]) -> Result<Decision, EvalError> {
        let x = self.extract(text)?;
        if x.matched == 0 {
            return Err(EvalError::NoKnownTerms);
        }
        self.model.evaluate(x.values())
    }
}

/// A text model takes the text's bytes.
impl Model for TextModel {
    type Input = [u8];

    fn decide(&self, text: &[u8]) -> Result<Decision, EvalError> {
        self.evaluate(text)
    }
}

#[cfg(test)]
mod bit_exact;
#[cfg(test)]
mod props;
#[cfg(test)]
mod tests;
