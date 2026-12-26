//! Features of a candidate string and its context, for the secret classifier (docs/features.md, #10).
//!
//! [`extract`] reads a candidate value (any bytes, valid UTF-8 or not) and its [`Context`] (the key
//! or variable name, the text just before the value, the file path and the surrounding text) and
//! returns [`Features`]: one `f64` per name in [`NAMES`], in that order. [`fits`] checks that a
//! [`LoadedModel`] reads this feature set and wraps it in a [`StringModel`], which scores only
//! [`extract`]'s output: the safe path. A bare [`LoadedModel`] scores any `&[f64]` of the right
//! length, whatever it was trained on.
//!
//! The rules:
//!
//! - **Fixed and versioned.** [`NAMES`] and what each value means are version [`VERSION`]; a model
//!   records [`TAG`] in its `meta` under [`META_KEY`]. Any change to a name, the order, a list, a
//!   cap, an alphabet, a threshold or a computation is a new version. A test pins the hash of a
//!   description of every name, list, cap, alphabet and threshold below, and the golden feature
//!   bits pin the computations on the inputs they cover; the branches they cannot reach are pinned
//!   by unit tests (`features::tests`).
//! - **Deterministic.** Counts are integers; every other value is a ratio of counts or an entropy
//!   computed with [`math::ln`](crate::math::ln), tot's own logarithm, summed in one fixed order. The
//!   same input gives the same bits on every platform (the `bit_exact` test pins a few).
//! - **Bounded.** Each input is cut to its cap ([`MAX_VALUE`] and the others) before it is read, so
//!   the work is linear in at most about 10 KiB whatever the caller passes, plus one 8 KiB table
//!   and, for a value shaped like a JWT, its header decoded once. The value is read once for every
//!   count (`Counts`), and a word is looked up once for every word list (`words`).
//! - **Total.** It never panics, and every value is finite.

use crate::math::ln;
use crate::{Decision, EvalError, LoadedModel, Model};

mod letters;
mod value;
mod words;

use words::Words;

/// The version of the feature set: [`NAMES`] and the meaning of each value.
pub const VERSION: u32 = 4;

/// What a model trained on these features records in its `meta`, under [`META_KEY`].
pub const TAG: &str = "tot-string-features-v4";

/// The versions a model may read, newest first: its tag, and how many of [`NAMES`] it has. Each is the
/// start of the next one's vector, value for value, so its models still load.
const TAGS: &[(&str, usize)] = &[(TAG, NAMES.len()), ("tot-string-features-v3", 60), ("tot-string-features-v2", 54)];

/// The `meta` key of a model file that names its feature set.
pub const META_KEY: &str = "features";

/// The most bytes of the value that are read; the rest is ignored and `len_truncated` is 1.
pub const MAX_VALUE: usize = 4096;
/// The most bytes of the key or variable name that are read (the first ones).
pub const MAX_NAME: usize = 256;
/// The most bytes of the prefix that are read (the last ones, next to the value).
pub const MAX_PREFIX: usize = 256;
/// The most bytes of the file path that are read (the last ones, where the file name is).
pub const MAX_PATH: usize = 1024;
/// The most bytes of the surrounding text that are read (the first ones).
pub const MAX_SURROUNDING: usize = 4096;

/// The feature names of version [`VERSION`], in vector order. docs/features.md says what each is.
pub const NAMES: &[&str] = &[
    // Length.
    "len_bytes",
    "len_truncated",
    // Character classes: counts, then shares of the length.
    "count_upper",
    "count_lower",
    "count_digit",
    "count_symbol",
    "count_space",
    "count_control",
    "count_non_ascii",
    "ratio_upper",
    "ratio_lower",
    "ratio_digit",
    "ratio_symbol",
    "ratio_space",
    "ratio_control",
    "ratio_non_ascii",
    "class_kinds",
    "utf8_valid",
    // Shannon entropy in bits per symbol, and its share of the most the length and charset allow.
    "entropy_bytes",
    "entropy_bytes_share",
    "entropy_hex",
    "entropy_hex_share",
    "entropy_base64",
    "entropy_base64_share",
    // Bigrams and letters.
    "bigram_distinct_ratio",
    "bigram_repeat_ratio",
    "bigram_sequential_ratio",
    "bigram_class_change_ratio",
    "vowel_ratio",
    // The key or variable name.
    "name_present",
    "name_secret_word",
    "name_key_word",
    "name_benign_word",
    // The text just before the value.
    "prefix_secret_word",
    "prefix_assignment",
    "prefix_auth_scheme",
    "prefix_quote",
    // The surrounding text.
    "surrounding_secret_word",
    // The file.
    "path_present",
    "file_env",
    "file_lock",
    "file_key",
    "file_config",
    "file_code",
    "file_doc",
    "file_test_path",
    // A known provider's key prefix.
    "provider_prefix",
    // Formats.
    "format_hex",
    "format_base64",
    "format_base64url",
    "format_jwt",
    "format_uuid",
    "format_pem",
    "format_pem_private",
    // The value's words, parts and name (version 3).
    "value_word_ratio",
    "value_word_longest",
    "value_part_longest_ratio",
    "value_separator_ratio",
    "value_named_digest",
    "value_url_password",
    // How few tokens its letters make (version 4).
    "value_letters_per_token",
];

/// Where the candidate was found. Every field is optional (empty) and read up to its cap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Context<'a> {
    /// The key or variable name the value is assigned to (`api_key`, `AWS_SECRET_ACCESS_KEY`,
    /// `"password"` in JSON). Read up to [`MAX_NAME`] bytes.
    pub name: &'a [u8],
    /// The text on the same line just before the value (`Authorization: Bearer `,
    /// `password = "`). Its last [`MAX_PREFIX`] bytes are read.
    pub prefix: &'a [u8],
    /// The file's path, with `/` or `\` separators. Its last [`MAX_PATH`] bytes are read.
    pub path: &'a [u8],
    /// The text around the value (a few lines either side). Read up to [`MAX_SURROUNDING`] bytes.
    pub surrounding: &'a [u8],
}

impl<'a> Context<'a> {
    /// No context: every field empty.
    pub const fn new() -> Context<'a> {
        Context { name: &[], prefix: &[], path: &[], surrounding: &[] }
    }

    #[must_use]
    pub const fn name(mut self, name: &'a [u8]) -> Context<'a> {
        self.name = name;
        self
    }

    #[must_use]
    pub const fn prefix(mut self, prefix: &'a [u8]) -> Context<'a> {
        self.prefix = prefix;
        self
    }

    #[must_use]
    pub const fn path(mut self, path: &'a [u8]) -> Context<'a> {
        self.path = path;
        self
    }

    #[must_use]
    pub const fn surrounding(mut self, surrounding: &'a [u8]) -> Context<'a> {
        self.surrounding = surrounding;
        self
    }
}

/// A feature vector: one finite value per name in [`NAMES`], in that order.
#[derive(Clone, Debug, PartialEq)]
pub struct Features {
    values: Vec<f64>,
}

impl Features {
    /// The values, in [`NAMES`] order: the input of a [`LoadedModel`] that [`fits`].
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The names, the same as [`NAMES`].
    pub fn names(&self) -> &'static [&'static str] {
        NAMES
    }

    /// The value of the feature called `name`, if there is one.
    pub fn get(&self, name: &str) -> Option<f64> {
        index(name).and_then(|i| self.values.get(i).copied())
    }

    /// Each name with its value, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, f64)> + '_ {
        NAMES.iter().copied().zip(self.values.iter().copied())
    }
}

/// The position of the feature called `name` in [`NAMES`].
pub fn index(name: &str) -> Option<usize> {
    NAMES.iter().position(|n| *n == name)
}

/// The feature names of the version called `tag`, if a model may still read it: [`NAMES`] for
/// [`TAG`], and the first of them for an older version.
pub fn names_of(tag: &str) -> Option<&'static [&'static str]> {
    TAGS.iter().find(|(t, _)| *t == tag).and_then(|(_, count)| NAMES.get(..*count))
}

/// Why a model does not read this feature set ([`fits`]).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Unfit {
    /// The model takes another number of features.
    #[error("the model takes {got} features; this feature set has {expected}")]
    Count { expected: usize, got: usize },
    /// A feature of the model has another name, or none.
    #[error("feature {index} of the model is {got:?}, not {expected:?}")]
    Name { index: usize, expected: &'static str, got: Option<String> },
    /// The model's `meta` names another feature set under [`META_KEY`], or none.
    #[error("the model's meta names the feature set {got:?}, not {expected:?}")]
    Tag { expected: &'static str, got: Option<String> },
}

/// Checks that `model` reads this feature set, and wraps it: its `meta` has a tag under [`META_KEY`]
/// that [`names_of`] knows ([`TAG`] or an older version's), and its `feature_names` are that
/// version's, in order. A model that fails this would read the vector wrongly, so it gets no
/// [`StringModel`].
pub fn fits(model: LoadedModel) -> Result<StringModel, Unfit> {
    let known = model.meta().get(META_KEY).and_then(|tag| names_of(tag));
    let names = known.unwrap_or(NAMES);
    if model.features() != names.len() {
        return Err(Unfit::Count { expected: names.len(), got: model.features() });
    }
    for (index, expected) in names.iter().copied().enumerate() {
        let got = model.feature_name(index);
        if got != Some(expected) {
            return Err(Unfit::Name { index, expected, got: got.map(str::to_owned) });
        }
    }
    if known.is_none() {
        return Err(Unfit::Tag { expected: TAG, got: model.meta().get(META_KEY).cloned() });
    }
    Ok(StringModel { model })
}

/// A model that reads this feature set: [`fits`] made it, and it scores only [`Features`], which
/// only [`extract`] makes. This is the safe way to score a string; [`LoadedModel`]'s own
/// `&[f64]` methods check only the length.
#[derive(Clone, Debug, PartialEq)]
pub struct StringModel {
    model: LoadedModel,
}

impl StringModel {
    /// The model inside.
    pub fn model(&self) -> &LoadedModel {
        &self.model
    }

    /// The model inside, unwrapped.
    pub fn into_model(self) -> LoadedModel {
        self.model
    }

    /// The raw margin for `x` ([`LoadedModel::margin`]).
    pub fn margin(&self, x: &Features) -> Result<f64, EvalError> {
        self.model.margin(self.read(x))
    }

    /// The decision for `x`, with its explanation ([`LoadedModel::evaluate`]).
    pub fn evaluate(&self, x: &Features) -> Result<Decision, EvalError> {
        self.model.evaluate(self.read(x))
    }

    /// The values that the model's version has: the first ones.
    fn read<'x>(&self, x: &'x Features) -> &'x [f64] {
        x.values().get(..self.model.features()).unwrap_or(x.values())
    }
}

/// A string model takes the value and its context, and extracts the features itself.
impl Model for StringModel {
    type Input = Candidate;

    fn decide(&self, input: &Candidate) -> Result<Decision, EvalError> {
        self.evaluate(&input.features())
    }
}

/// A value and its context, owned, as [`StringModel`]'s [`Model::Input`]. Each is copied only up
/// to its cap (the value one byte past it, so `len_truncated` still sees the cut), so a candidate
/// holds at most about 10 KiB and gives the same [`Features`] as the input it was made from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Candidate {
    value: Vec<u8>,
    name: Vec<u8>,
    prefix: Vec<u8>,
    path: Vec<u8>,
    surrounding: Vec<u8>,
}

impl Candidate {
    /// The read part of `value` and of each field of `context`.
    pub fn new(value: &[u8], context: &Context<'_>) -> Candidate {
        Candidate {
            value: head(value, MAX_VALUE.saturating_add(1)).to_vec(),
            name: head(context.name, MAX_NAME).to_vec(),
            prefix: tail(context.prefix, MAX_PREFIX).to_vec(),
            path: tail(context.path, MAX_PATH).to_vec(),
            surrounding: head(context.surrounding, MAX_SURROUNDING).to_vec(),
        }
    }

    /// The context, as kept.
    pub fn context(&self) -> Context<'_> {
        Context::new().name(&self.name).prefix(&self.prefix).path(&self.path).surrounding(&self.surrounding)
    }

    /// The features: [`extract`] of the value and context it was made from.
    pub fn features(&self) -> Features {
        extract(&self.value, &self.context())
    }
}

/// The features of `value` found in `context`. Never panics; every value is finite.
pub fn extract(value: &[u8], context: &Context<'_>) -> Features {
    let truncated = value.len() > MAX_VALUE;
    let v = head(value, MAX_VALUE);
    let name = head(context.name, MAX_NAME);
    let prefix = tail(context.prefix, MAX_PREFIX);
    let path = tail(context.path, MAX_PATH);
    let surrounding = head(context.surrounding, MAX_SURROUNDING);

    let mut out = Out { values: Vec::with_capacity(NAMES.len()) };
    let n = v.len() as f64;
    out.push("len_bytes", n);
    out.push("len_truncated", flag(truncated));

    let read = Counts::of(v);
    let counts = read.classes;
    for (name, c) in ["count_upper", "count_lower", "count_digit", "count_symbol", "count_space", "count_control", "count_non_ascii"]
        .into_iter()
        .zip(counts)
    {
        out.push(name, c as f64);
    }
    for (name, c) in ["ratio_upper", "ratio_lower", "ratio_digit", "ratio_symbol", "ratio_space", "ratio_control", "ratio_non_ascii"]
        .into_iter()
        .zip(counts)
    {
        out.push(name, ratio(c, v.len()));
    }
    out.push("class_kinds", counts[..4].iter().filter(|c| **c > 0).count() as f64);
    out.push("utf8_valid", flag(counts[Class::NonAscii as usize] == 0 || utf8_valid(v, truncated)));

    let (h, share) = entropy(read.each(|_| true), v.len(), BYTE_SYMBOLS);
    out.push("entropy_bytes", h);
    out.push("entropy_bytes_share", share);
    let hex = read.sum(|b| b.is_ascii_hexdigit());
    let (h, share) = entropy(read.each_hex_digit(), hex, HEX_SYMBOLS);
    out.push("entropy_hex", h);
    out.push("entropy_hex_share", share);
    let (h, share) = entropy(read.each(is_base64_any), read.sum(is_base64_any), BASE64_SYMBOLS);
    out.push("entropy_base64", h);
    out.push("entropy_base64_share", share);

    let bigrams = &read.bigrams;
    out.push("bigram_distinct_ratio", ratio(bigrams.distinct, bigrams.pairs));
    out.push("bigram_repeat_ratio", ratio(bigrams.repeat, bigrams.pairs));
    out.push("bigram_sequential_ratio", ratio(bigrams.sequential, bigrams.pairs));
    out.push("bigram_class_change_ratio", ratio(bigrams.class_change, bigrams.pairs));
    let letters = counts[0] + counts[1];
    out.push("vowel_ratio", ratio(read.sum(|b| VOWELS.contains(&b)), letters));

    let name_words = Words::of(name);
    out.push("name_present", flag(!name.is_empty()));
    out.push("name_secret_word", flag(name_words.secret));
    out.push("name_key_word", flag(name_words.key));
    out.push("name_benign_word", flag(name_words.benign));

    let prefix_words = Words::of(prefix);
    out.push("prefix_secret_word", flag(prefix_words.secret));
    out.push("prefix_assignment", flag(assignment(prefix)));
    out.push("prefix_auth_scheme", flag(auth_scheme(prefix, &prefix_words)));
    out.push("prefix_quote", flag(prefix.last().is_some_and(|b| QUOTES.contains(b))));

    out.push("surrounding_secret_word", flag(words::any_secret(surrounding)));

    let kind = file_kind(path);
    out.push("path_present", flag(!path.is_empty()));
    for (name, k) in [
        ("file_env", FileKind::Env),
        ("file_lock", FileKind::Lock),
        ("file_key", FileKind::Key),
        ("file_config", FileKind::Config),
        ("file_code", FileKind::Code),
        ("file_doc", FileKind::Doc),
    ] {
        out.push(name, flag(kind == Some(k)));
    }
    out.push("file_test_path", flag(words::any_test(path)));

    out.push("provider_prefix", flag(provider_prefix(v)));

    out.push("format_hex", flag(!v.is_empty() && hex == v.len()));
    out.push("format_base64", flag(base64_shape(v, &read, BASE64_EXTRA)));
    out.push("format_base64url", flag(base64_shape(v, &read, BASE64URL_EXTRA)));
    out.push("format_jwt", flag(jwt_shape(v)));
    out.push("format_uuid", flag(uuid_shape(v)));
    // A header has the dashes of its start and of its end, so most values need no search for one.
    let pem = if read.of_byte(b'-') < 2 * PEM_END.len() { None } else { pem_label(v) };
    out.push("format_pem", flag(pem.is_some()));
    out.push("format_pem_private", flag(pem.is_some_and(|label| find(label, PEM_PRIVATE).is_some())));

    let bare = value::unmarked(v);
    let shape = value::Shape::of(bare);
    out.push("value_word_ratio", ratio(shape.word_bytes, bare.len()));
    out.push("value_word_longest", shape.longest_word as f64);
    out.push("value_part_longest_ratio", ratio(shape.longest_part, bare.len()));
    out.push("value_separator_ratio", ratio(shape.separators, bare.len()));
    out.push("value_named_digest", flag(value::named_digest(bare, prefix)));
    out.push("value_url_password", flag(value::url_password(bare, prefix)));
    let (letters, tokens) = letters::letters_and_tokens(bare);
    out.push("value_letters_per_token", ratio(letters, tokens));

    debug_assert_eq!(out.values.len(), NAMES.len(), "every name has a value");
    Features { values: out.values }
}

/// The vector being built. `push` names each value so the order can be checked against [`NAMES`].
struct Out {
    values: Vec<f64>,
}

impl Out {
    fn push(&mut self, name: &'static str, value: f64) {
        debug_assert_eq!(NAMES.get(self.values.len()), Some(&name), "features pushed out of NAMES order");
        debug_assert!(value.is_finite(), "{name} is not finite");
        self.values.push(value);
    }
}

fn head(b: &[u8], cap: usize) -> &[u8] {
    &b[..b.len().min(cap)]
}

fn tail(b: &[u8], cap: usize) -> &[u8] {
    &b[b.len().saturating_sub(cap)..]
}

fn flag(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

/// `count / of`, or 0 when `of` is 0. Both are at most a few thousand, exact as `f64`.
fn ratio(count: usize, of: usize) -> f64 {
    if of == 0 { 0.0 } else { count as f64 / of as f64 }
}

/// Valid UTF-8, where a value cut at [`MAX_VALUE`] may end in the start of a character.
fn utf8_valid(v: &[u8], truncated: bool) -> bool {
    match std::str::from_utf8(v) {
        Ok(_) => true,
        Err(e) => truncated && e.error_len().is_none(),
    }
}

/// A byte's character class. The first four are the ones `class_kinds` counts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Upper,
    Lower,
    Digit,
    Symbol,
    Space,
    Control,
    NonAscii,
}

impl Class {
    fn is_alphanumeric(self) -> bool {
        matches!(self, Class::Upper | Class::Lower | Class::Digit)
    }
}

const fn class(b: u8) -> Class {
    match b {
        b'A'..=b'Z' => Class::Upper,
        b'a'..=b'z' => Class::Lower,
        b'0'..=b'9' => Class::Digit,
        b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c => Class::Space,
        0x21..=0x7e => Class::Symbol,
        0x80..=0xff => Class::NonAscii,
        _ => Class::Control,
    }
}

/// The [`class`] of every byte.
static CLASSES: [Class; 256] = {
    let mut classes = [Class::Control; 256];
    let mut b = 0u8;
    loop {
        classes[b as usize] = class(b);
        if b == u8::MAX {
            break classes;
        }
        b += 1;
    }
};

/// What one pass over the value counts.
struct Counts {
    /// How often each byte occurs.
    bytes: [u32; 256],
    /// One bit for each byte that occurs, so that a short value's 256 counts aren't all read.
    present: [u64; 4],
    /// How many bytes of each class, in [`Class`] order.
    classes: [usize; 7],
    bigrams: Bigrams,
}

/// Counts over adjacent byte pairs.
#[derive(Default)]
struct Bigrams {
    pairs: usize,
    distinct: usize,
    repeat: usize,
    sequential: usize,
    class_change: usize,
}

impl Counts {
    fn of(v: &[u8]) -> Counts {
        let mut c = Counts { bytes: [0; 256], present: [0; 4], classes: [0; 7], bigrams: Bigrams::default() };
        // One bit per possible pair: 65 536 bits, 8 KiB.
        let mut seen = [0u64; 1024];
        let mut before = None;
        for &y in v {
            let y_class = CLASSES[usize::from(y)];
            c.bytes[usize::from(y)] += 1;
            c.present[usize::from(y >> 6)] |= 1 << (y & 63);
            if let Some((x, x_class)) = before.replace((y, y_class)) {
                let pair = usize::from(x) << 8 | usize::from(y);
                let (word, bit) = (pair >> 6, 1u64 << (pair & 63));
                c.bigrams.distinct += usize::from(seen[word] & bit == 0);
                seen[word] |= bit;
                c.bigrams.repeat += usize::from(x == y);
                c.bigrams.sequential += usize::from(x_class.is_alphanumeric() && y_class.is_alphanumeric() && x.abs_diff(y) == 1);
                c.bigrams.class_change += usize::from(x_class != y_class);
            }
        }
        c.bigrams.pairs = v.len().saturating_sub(1);
        for b in c.symbols() {
            c.classes[CLASSES[usize::from(b)] as usize] += c.of_byte(b);
        }
        c
    }

    /// The bytes that occur, in order.
    fn symbols(&self) -> impl Iterator<Item = u8> + use<> {
        let mut present = self.present;
        std::iter::from_fn(move || {
            let word = present.iter().position(|bits| *bits != 0)?;
            let bit = present[word].trailing_zeros() as usize;
            present[word] &= present[word] - 1;
            u8::try_from(word * 64 + bit).ok()
        })
    }

    fn of_byte(&self, b: u8) -> usize {
        self.bytes[usize::from(b)] as usize
    }

    /// How often each byte that `of` says yes to occurs, in byte order, without those that don't.
    fn each(&self, of: impl Fn(u8) -> bool) -> impl Iterator<Item = usize> {
        self.symbols().filter(move |b| of(*b)).map(|b| self.of_byte(b))
    }

    /// How many bytes `of` says yes to.
    fn sum(&self, of: impl Fn(u8) -> bool) -> usize {
        self.each(of).sum()
    }

    /// How often each hex digit occurs, in either case, without those that don't.
    fn each_hex_digit(&self) -> impl Iterator<Item = usize> {
        let digits = (b'0'..=b'9').map(|b| self.of_byte(b));
        let letters = (b'a'..=b'f').map(|b| self.of_byte(b) + self.of_byte(b.to_ascii_uppercase()));
        digits.chain(letters).filter(|c| *c > 0)
    }
}

/// How many symbols each entropy's alphabet has: every byte, the hex digits, base64's.
const BYTE_SYMBOLS: usize = 256;
const HEX_SYMBOLS: usize = 16;
const BASE64_SYMBOLS: usize = 64;

/// The two characters base64 adds to `A-Za-z0-9`, and base64url's.
const BASE64_EXTRA: &[u8] = b"+/";
const BASE64URL_EXTRA: &[u8] = b"-_";

/// The letters `vowel_ratio` counts.
const VOWELS: &[u8] = b"aeiouAEIOU";

/// The base64 and base64url alphabets together: `A-Za-z0-9+/-_`.
fn is_base64_any(b: u8) -> bool {
    b.is_ascii_alphanumeric() || BASE64_EXTRA.contains(&b) || BASE64URL_EXTRA.contains(&b)
}

/// Shannon entropy of `n` symbols, in bits per symbol, from how often each that occurs does, and its
/// share of the most `n` symbols over an alphabet of `size` can have, `log2(min(n, size))` (0 when
/// that is 0; at most 1).
///
/// `H = -sum(p ln p) / ln 2` in the order of `counts`, the symbols' order, with `p = count / n` and
/// tot's own `ln`: the same bits everywhere. One symbol gives exactly 0, since `ln 1` is exactly 0.
fn entropy(counts: impl Iterator<Item = usize>, n: usize, size: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let total = n as f64;
    let mut nats = 0.0;
    // Most symbols of a short value occur as often as the one before, which gives the same term.
    let (mut last, mut term) = (0, 0.0);
    for c in counts {
        if c != last {
            let p = c as f64 / total;
            (last, term) = (c, p * ln(p));
        }
        nats -= term;
    }
    // Each term is at least 0 (`ln p <= 0`); `max` keeps a lone `-0.0` out.
    let nats = nats.max(0.0);
    let most = ln(n.min(size) as f64);
    let share = if most > 0.0 { (nats / most).min(1.0) } else { 0.0 };
    (nats / std::f64::consts::LN_2, share)
}

/// Words in a name or text that call the value a secret. Sorted.
const SECRET_WORDS: &[&str] = &[
    "auth",
    "authorization",
    "bearer",
    "credential",
    "credentials",
    "creds",
    "jwt",
    "pass",
    "passphrase",
    "passwd",
    "password",
    "pwd",
    "secret",
    "secrets",
    "token",
    "tokens",
];

/// The marks of a diff's line, one of which may come before the value: the `value_*` features skip it.
const DIFF_MARKS: &[u8] = b"+-";

/// The fewest letters of a run that reads as a word.
const WORD_MIN: usize = 3;

/// The vowels of a run that reads as a word, which has one.
const WORD_VOWELS: &[u8] = b"aeiouyAEIOUY";

/// The most letters in a row that are no [`WORD_VOWELS`] in a run that reads as a word.
const WORD_MAX_CONSONANTS: usize = 4;

/// The bytes that join the parts of a path, a name or a version.
const SEPARATORS: &[u8] = b"-_./:";

/// The bytes that end a part: [`SEPARATORS`], and those of a query, a pin or a list.
const PART_ENDS: &[u8] = b"-_./:@+=,";

/// The most bytes of the value that are cut into tokens (the first ones), and the most letters of a run that
/// are cut together: a longer run is read as runs of this length. Cutting a run takes time quadratic in it.
const MAX_TOKENIZED: usize = 256;
const MAX_LETTER_RUN: usize = 32;

/// The digests that name themselves, in any case, and their size in bytes. `h1` is go.sum's SHA-256.
/// Sorted.
const DIGESTS: &[(&str, usize)] = &[
    ("h1", 32),
    ("md5", 16),
    ("sha-1", 20),
    ("sha-256", 32),
    ("sha-384", 48),
    ("sha-512", 64),
    ("sha1", 20),
    ("sha224", 28),
    ("sha256", 32),
    ("sha384", 48),
    ("sha512", 64),
];

/// What joins a digest's name to it inside the value (`sha512-…`, `h1:…`).
const DIGEST_JOINTS: &[u8] = b"-:=";

/// What may be between a digest's name at the end of the prefix and the value (`"sha512": "`).
const DIGEST_GAP: &[u8] = b"-:= \t\"'>,";

/// What comes before the user, password and host of a URL.
const URL_START: &[u8] = b"://";

/// The bytes that end the user, password and host of a URL.
const URL_ENDS: &[u8] = b"/?#";

/// Words that make a following secret or key word a secret (`api` `key`, `private` `key`,
/// `access` `token`), as do the secret words themselves (`secret` `key`). Sorted.
const SECRET_QUALIFIERS: &[&str] = &["access", "api", "client", "encryption", "master", "priv", "private", "session", "signing"];

/// Words that call the value a key, which may or may not be secret (`primary_key`). Sorted.
const KEY_WORDS: &[&str] = &["key", "keys"];

/// Words that call the value something not secret: a digest, an id, an example. Sorted.
const BENIGN_WORDS: &[&str] = &[
    "checksum",
    "commit",
    "digest",
    "dummy",
    "etag",
    "example",
    "fake",
    "guid",
    "hash",
    "id",
    "ids",
    "integrity",
    "md5",
    "mock",
    "placeholder",
    "sample",
    "sha",
    "sha1",
    "sha256",
    "sha512",
    "test",
    "uuid",
    "version",
];

/// A secret word right after one of these is a setting, not a secret (`max_tokens`). Sorted.
const NOT_SECRET_BEFORE: &[&str] = &["max"];

/// A secret word right before one of these is a setting, not a secret (`TOKEN_TTL`,
/// `token_count`, `token_limit`). Sorted.
const NOT_SECRET_AFTER: &[&str] = &["count", "limit", "ttl"];

/// The longest word, or two adjacent words joined, that is looked up; a longer one matches nothing
/// (the longest match, a qualifier and a secret word run together, is 21 bytes).
const MAX_WORD: usize = 32;

/// Authorization schemes that precede a credential (`Bearer <token>`). Sorted.
const AUTH_SCHEMES: &[&str] = &["basic", "bearer", "token"];

/// What an assignment in the prefix ends in, before blanks and quotes. Sorted.
const ASSIGNMENTS: &[&str] = &[":", "=", "=>"];

/// The blanks between a prefix's last word and the value.
const BLANKS: &[u8] = b" \t";

/// The quotes that open a value.
const QUOTES: &[u8] = b"\"'`";

/// The prefix ends in an assignment ([`ASSIGNMENTS`]), then optional blanks and quotes.
fn assignment(prefix: &[u8]) -> bool {
    let t = trim_end(prefix, |b| BLANKS.contains(&b) || QUOTES.contains(&b));
    ASSIGNMENTS.iter().any(|a| t.ends_with(a.as_bytes()))
}

/// The prefix ends in an authorization scheme and a blank: `Authorization: Bearer `.
fn auth_scheme(prefix: &[u8], words: &Words<'_>) -> bool {
    let ends_blank = prefix.last().is_some_and(|b| BLANKS.contains(b));
    let last_is_word = trim_end(prefix, |b| BLANKS.contains(&b)).ends_with(words.last) && !words.last.is_empty();
    ends_blank && last_is_word && AUTH_SCHEMES.iter().any(|s| words.last.eq_ignore_ascii_case(s.as_bytes()))
}

/// `word` without trailing digits (`Key2` is `Key`); a word of only digits is itself.
fn bare_word(word: &[u8]) -> &[u8] {
    let bare = trim_end(word, |b| b.is_ascii_digit());
    if bare.is_empty() { word } else { bare }
}

/// `b` without the bytes at its end that `drop` says to drop.
fn trim_end(b: &[u8], drop: impl Fn(u8) -> bool) -> &[u8] {
    let end = b.iter().rposition(|c| !drop(*c)).map_or(0, |i| i + 1);
    &b[..end]
}

/// What a file holds, by its name: the first that applies, in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileKind {
    Env,
    Lock,
    Key,
    Config,
    Code,
    Doc,
}

/// Files that hold secrets by design, env files and credential stores, by whole name (lower case).
/// Sorted.
const ENV_NAMES: &[&str] = &[".env", ".envrc", ".git-credentials", ".netrc", ".npmrc", ".pgpass", ".pypirc", "_netrc"];

/// The same, by the start of their name. Sorted.
const ENV_NAME_STARTS: &[&str] = &[".env."];

/// The same, by extension (Terraform state holds its resources' secrets in plain text). Sorted.
const ENV_EXTENSIONS: &[&str] = &["env", "tfstate"];

/// The same, by the end of their name, after a stem (`terraform.tfstate.backup`). Sorted.
const ENV_NAME_ENDS: &[&str] = &[".tfstate.backup"];

/// The same, by the end of their path. Sorted.
const ENV_PATHS: &[&str] = &[".aws/credentials", ".kube/config"];

/// Lock and checksum files, by whole name (lower case). Sorted.
const LOCK_NAMES: &[&str] = &[
    "cargo.lock",
    "composer.lock",
    "flake.lock",
    "gemfile.lock",
    "go.sum",
    "package-lock.json",
    "pipfile.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "yarn.lock",
];

/// The same, by extension. Sorted.
const LOCK_EXTENSIONS: &[&str] = &["lock"];

/// Key and certificate files, by extension. Sorted.
const KEY_EXTENSIONS: &[&str] = &["asc", "cer", "crt", "der", "gpg", "jks", "key", "keystore", "p12", "pem", "pfx"];

/// SSH private key files, by the start of their name. Sorted.
const KEY_NAME_STARTS: &[&str] = &["id_dsa", "id_ecdsa", "id_ed25519", "id_rsa"];

/// Public key files, by extension: never a key file, whatever their name starts with
/// (`id_rsa.pub`). Sorted.
const PUBLIC_KEY_EXTENSIONS: &[&str] = &["pub"];

/// Configuration files, by extension. Sorted.
const CONFIG_EXTENSIONS: &[&str] =
    &["cfg", "conf", "config", "hcl", "ini", "json", "plist", "properties", "tf", "tfvars", "toml", "xml", "yaml", "yml"];

/// Source code, by extension. Sorted.
const CODE_EXTENSIONS: &[&str] = &[
    "bash", "c", "cc", "cpp", "cs", "dart", "ex", "exs", "go", "gradle", "h", "hpp", "java", "js", "jsx", "kt", "kts", "lua", "m", "mjs",
    "php", "pl", "ps1", "py", "r", "rb", "rs", "scala", "sh", "sql", "swift", "ts", "tsx", "zsh",
];

/// Documents and logs, by extension. Sorted.
const DOC_EXTENSIONS: &[&str] = &["adoc", "htm", "html", "log", "md", "mdx", "rst", "txt"];

/// Path words that mark test or example data (split like names, so `__tests__` is `tests` and
/// `FooTest.java` is `Foo` `Test` `java`). Sorted.
const TEST_WORDS: &[&str] =
    &["example", "examples", "fixture", "fixtures", "mock", "mocks", "sample", "samples", "spec", "specs", "test", "testdata", "tests"];

/// ASCII case-insensitive comparison, for the binary search in [`in_list`].
fn cmp_no_case(a: &[u8], b: &[u8]) -> std::cmp::Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        match x.to_ascii_lowercase().cmp(&y.to_ascii_lowercase()) {
            std::cmp::Ordering::Equal => {}
            other => return other,
        }
    }
    a.len().cmp(&b.len())
}

/// Whether `b` is in `list`, ignoring ASCII case. The lists are sorted lower-case words, so the
/// case-insensitive order is their byte order and a binary search finds them.
fn in_list(list: &[&str], b: &[u8]) -> bool {
    list.binary_search_by(|e| cmp_no_case(e.as_bytes(), b)).is_ok()
}

/// The file's name: the path after its last `/` or `\`.
fn file_name(path: &[u8]) -> &[u8] {
    path.iter().rposition(|b| matches!(b, b'/' | b'\\')).map_or(path, |i| &path[i + 1..])
}

/// The path is `want` or ends in a separator and `want`, ignoring ASCII case, `\` the same as `/`.
fn ends_with_path(path: &[u8], want: &[u8]) -> bool {
    let Some(start) = path.len().checked_sub(want.len()) else {
        return false;
    };
    let norm = |b: u8| if b == b'\\' { b'/' } else { b.to_ascii_lowercase() };
    let at_separator = start.checked_sub(1).is_none_or(|i| matches!(path[i], b'/' | b'\\'));
    at_separator && path[start..].iter().zip(want).all(|(a, b)| norm(*a) == norm(*b))
}

fn file_kind(path: &[u8]) -> Option<FileKind> {
    let name = file_name(path);
    if name.is_empty() {
        return None;
    }
    // The extension: after the last `.`, unless that is the first byte (`.env` has none).
    let ext = name.iter().rposition(|b| *b == b'.').filter(|i| *i > 0).map_or(&[][..], |i| &name[i + 1..]);
    let starts = |list: &[&str]| list.iter().any(|p| name.len() >= p.len() && name[..p.len()].eq_ignore_ascii_case(p.as_bytes()));
    let ends = |list: &[&str]| list.iter().any(|s| name.len() > s.len() && name[name.len() - s.len()..].eq_ignore_ascii_case(s.as_bytes()));
    if in_list(ENV_NAMES, name)
        || starts(ENV_NAME_STARTS)
        || ends(ENV_NAME_ENDS)
        || in_list(ENV_EXTENSIONS, ext)
        || ENV_PATHS.iter().any(|p| ends_with_path(path, p.as_bytes()))
    {
        Some(FileKind::Env)
    } else if in_list(LOCK_NAMES, name) || in_list(LOCK_EXTENSIONS, ext) {
        Some(FileKind::Lock)
    } else if in_list(KEY_EXTENSIONS, ext) || (starts(KEY_NAME_STARTS) && !in_list(PUBLIC_KEY_EXTENSIONS, ext)) {
        Some(FileKind::Key)
    } else if in_list(CONFIG_EXTENSIONS, ext) {
        Some(FileKind::Config)
    } else if in_list(CODE_EXTENSIONS, ext) {
        Some(FileKind::Code)
    } else if in_list(DOC_EXTENSIONS, ext) {
        Some(FileKind::Doc)
    } else {
        None
    }
}

/// Known providers' key prefixes, matched case-sensitively at the start of a value longer than the
/// prefix. Public formats, each documented by its provider. Sorted by bytes.
const PROVIDER_PREFIXES: &[&str] = &[
    "AGE-SECRET-KEY-1",
    "AIza",
    "AKIA",
    "ASIA",
    "SG.",
    "dop_v1_",
    "gho_",
    "ghp_",
    "ghr_",
    "ghs_",
    "ghu_",
    "github_pat_",
    "glpat-",
    "hf_",
    "npm_",
    "pypi-",
    "rk_live_",
    "rk_test_",
    "shpat_",
    "sk-",
    "sk_live_",
    "sk_test_",
    "xapp-",
    "xoxa-",
    "xoxb-",
    "xoxe-",
    "xoxp-",
    "xoxs-",
    "ya29.",
];

/// Prefixes that also start ordinary words (`sk-learn`), with the fewest bytes that must follow:
/// all of base64url's alphabet, a digit, an upper-case and a lower-case letter (a slug like
/// `sk-scikit-learn-2024-04-01-release-notes` has no upper-case letter), and no hyphen runs.
/// Sorted.
const SHAPED_PREFIXES: &[(&str, usize)] = &[("sk-", 32)];

/// The value starts with a provider's prefix and goes on past it: by a byte, or for a
/// [`SHAPED_PREFIXES`] entry, by a key-shaped body.
fn provider_prefix(v: &[u8]) -> bool {
    PROVIDER_PREFIXES.iter().any(|p| {
        let Some(body) = v.strip_prefix(p.as_bytes()) else {
            return false;
        };
        match SHAPED_PREFIXES.iter().find(|(s, _)| s == p) {
            None => !body.is_empty(),
            Some((_, least)) => {
                body.len() >= *least
                    && body.iter().all(|b| b.is_ascii_alphanumeric() || BASE64URL_EXTRA.contains(b))
                    && body.iter().any(u8::is_ascii_digit)
                    && body.iter().any(u8::is_ascii_uppercase)
                    && body.iter().any(u8::is_ascii_lowercase)
                    && body.first().is_none_or(|b| *b != b'-')
                    && body.last().is_none_or(|b| *b != b'-')
                    && !body.windows(2).any(|w| w == b"--")
            }
        }
    })
}

/// Base64 with the given two extra characters: a non-empty body over `A-Za-z0-9` and those two,
/// then up to [`BASE64_MAX_PAD`] `=`. Padded, the length is a multiple of 4; unpadded, the body's
/// length is not 1 more than one (no base64 string has that length). `read` is what `v` counts.
fn base64_shape(v: &[u8], read: &Counts, extra: &[u8]) -> bool {
    let pad = v.len() - trim_end(v, |b| b == b'=').len();
    // `=` is outside the alphabet, so the padding is all of `v` that may be.
    let within = read.sum(|b| b.is_ascii_alphanumeric() || extra.contains(&b));
    if within == 0 || pad > BASE64_MAX_PAD || within + pad != v.len() {
        return false;
    }
    if pad > 0 { v.len().is_multiple_of(4) } else { v.len() % 4 != 1 }
}

/// The most `=` base64 ends in.
const BASE64_MAX_PAD: usize = 2;

/// What a JWT's header starts with: base64url of `{"`.
const JWT_HEADER_START: &[u8] = b"eyJ";

/// The fewest bytes of a JWT's payload: `e30`, base64url of `{}`.
const JWT_MIN_PAYLOAD: usize = 3;

/// A JWT's shape: three unpadded base64url parts joined by `.`, each of a length base64 can have;
/// the header starts with `eyJ` and decodes to a JSON object; the payload has at least
/// [`JWT_MIN_PAYLOAD`] bytes. The signature may be empty (`alg` `none`).
fn jwt_shape(v: &[u8]) -> bool {
    if !v.starts_with(JWT_HEADER_START) {
        return false;
    }
    let mut parts = v.split(|b| *b == b'.');
    let (Some(header), Some(payload), Some(signature), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let b64url = |p: &[u8]| p.len() % 4 != 1 && p.iter().all(|b| b.is_ascii_alphanumeric() || BASE64URL_EXTRA.contains(b));
    payload.len() >= JWT_MIN_PAYLOAD && b64url(header) && b64url(payload) && b64url(signature) && json_object(header)
}

/// `part`, unpadded base64url, decodes to a JSON object. Its length is at most [`MAX_VALUE`].
fn json_object(part: &[u8]) -> bool {
    let mut bytes = Vec::with_capacity(part.len());
    let (mut acc, mut bits) = (0u32, 0u32);
    for b in part {
        let digit = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            _ => return false,
        };
        acc = (acc << 6 | u32::from(digit)) & 0xfff;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.extend((acc >> bits).to_le_bytes().first());
        }
    }
    serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(&bytes).is_ok()
}

/// A UUID: 8-4-4-4-12 hex digits.
fn uuid_shape(v: &[u8]) -> bool {
    v.len() == 36 && v.iter().enumerate().all(|(i, b)| if matches!(i, 8 | 13 | 18 | 23) { *b == b'-' } else { b.is_ascii_hexdigit() })
}

/// What starts and ends a PEM header (`-----BEGIN <label>-----`), and what marks a private key's label.
const PEM_BEGIN: &[u8] = b"-----BEGIN ";
const PEM_END: &[u8] = b"-----";
const PEM_PRIVATE: &[u8] = b"PRIVATE";

/// The label of the first PEM header in the value whose label is not empty or blank.
fn pem_label(v: &[u8]) -> Option<&[u8]> {
    let mut rest = v;
    loop {
        let start = find(rest, PEM_BEGIN)? + PEM_BEGIN.len();
        rest = &rest[start..];
        let label = &rest[..find(rest, PEM_END)?];
        if label.iter().any(|b| !b.is_ascii_whitespace()) {
            return Some(label);
        }
    }
}

/// The first position of `needle` in `hay`. Linear in `hay` times the needle's length (at most 11).
fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod bit_exact;
#[cfg(test)]
mod plain;
#[cfg(test)]
mod props;
#[cfg(test)]
mod tests;
