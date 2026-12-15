//! Features of a candidate string and its context, for the secret classifier (docs/features.md, #10).
//!
//! [`extract`] reads a candidate value (any bytes, valid UTF-8 or not) and its [`Context`] (the key
//! or variable name, the text just before the value, the file path and the surrounding text) and
//! returns [`Features`]: one `f64` per name in [`NAMES`], in that order, ready for a
//! [`LoadedModel`] whose `feature_names` are [`NAMES`] ([`fits`]).
//!
//! The rules:
//!
//! - **Fixed and versioned.** [`NAMES`] and what each value means are version [`VERSION`]; a model
//!   records [`TAG`] in its `meta` under [`META_KEY`]. Any change to a name, the order or a
//!   computation is a new version, and a test pins the names.
//! - **Deterministic.** Counts are integers; every other value is a ratio of counts or an entropy
//!   computed with [`math::ln`](crate::math::ln), tot's own logarithm, summed in one fixed order. The
//!   same input gives the same bits on every platform (the `bit_exact` test pins a few).
//! - **Bounded.** Each input is cut to its cap ([`MAX_VALUE`] and the others) before it is read, so
//!   the work is linear in at most about 10 KiB whatever the caller passes, plus one 8 KiB table.
//! - **Total.** It never panics, and every value is finite.

use crate::LoadedModel;
use crate::math::ln;

/// The version of the feature set: [`NAMES`] and the meaning of each value.
pub const VERSION: u32 = 1;

/// What a model trained on these features records in its `meta`, under [`META_KEY`].
pub const TAG: &str = "tot-string-features-v1";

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

/// Whether `model` reads this feature set: its `feature_names` are [`NAMES`], in order, and its
/// `meta` says [`TAG`] under [`META_KEY`]. A model that fails this would read the vector wrongly.
pub fn fits(model: &LoadedModel) -> bool {
    model.features() == NAMES.len()
        && NAMES.iter().enumerate().all(|(i, n)| model.feature_name(i) == Some(*n))
        && model.meta().get(META_KEY).map(String::as_str) == Some(TAG)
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

    let classes = Classes::of(v);
    let counts = classes.counts();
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
    out.push("utf8_valid", flag(utf8_valid(v, truncated)));

    let (h, share) = entropy(v.iter().map(|b| usize::from(*b)), 256);
    out.push("entropy_bytes", h);
    out.push("entropy_bytes_share", share);
    let (h, share) = entropy(v.iter().filter(|b| b.is_ascii_hexdigit()).map(|b| usize::from(b.to_ascii_lowercase())), 16);
    out.push("entropy_hex", h);
    out.push("entropy_hex_share", share);
    let (h, share) = entropy(v.iter().filter(|b| is_base64_any(**b)).map(|b| usize::from(*b)), 64);
    out.push("entropy_base64", h);
    out.push("entropy_base64_share", share);

    let bigrams = Bigrams::of(v);
    out.push("bigram_distinct_ratio", ratio(bigrams.distinct, bigrams.pairs));
    out.push("bigram_repeat_ratio", ratio(bigrams.repeat, bigrams.pairs));
    out.push("bigram_sequential_ratio", ratio(bigrams.sequential, bigrams.pairs));
    out.push("bigram_class_change_ratio", ratio(bigrams.class_change, bigrams.pairs));
    let letters = counts[0] + counts[1];
    out.push("vowel_ratio", ratio(v.iter().filter(|b| b"aeiouAEIOU".contains(b)).count(), letters));

    let name_words = Words::of(name);
    out.push("name_present", flag(!name.is_empty()));
    out.push("name_secret_word", flag(name_words.secret));
    out.push("name_key_word", flag(name_words.key));
    out.push("name_benign_word", flag(name_words.benign));

    let prefix_words = Words::of(prefix);
    out.push("prefix_secret_word", flag(prefix_words.secret));
    out.push("prefix_assignment", flag(assignment(prefix)));
    out.push("prefix_auth_scheme", flag(auth_scheme(prefix, &prefix_words)));
    out.push("prefix_quote", flag(matches!(prefix.last(), Some(b'"' | b'\'' | b'`'))));

    out.push("surrounding_secret_word", flag(Words::of(surrounding).secret));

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
    out.push("file_test_path", flag(test_path(path)));

    out.push("provider_prefix", flag(PROVIDER_PREFIXES.iter().any(|p| v.len() > p.len() && v.starts_with(p.as_bytes()))));

    out.push("format_hex", flag(!v.is_empty() && v.iter().all(u8::is_ascii_hexdigit)));
    out.push("format_base64", flag(base64_shape(v, b'+', b'/')));
    out.push("format_base64url", flag(base64_shape(v, b'-', b'_')));
    out.push("format_jwt", flag(jwt_shape(v)));
    out.push("format_uuid", flag(uuid_shape(v)));
    let pem = pem_label(v);
    out.push("format_pem", flag(pem.is_some()));
    out.push("format_pem_private", flag(pem.is_some_and(|label| find(label, b"PRIVATE").is_some())));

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

fn class(b: u8) -> Class {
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

/// How many bytes of each class, in [`Class`] order.
struct Classes([usize; 7]);

impl Classes {
    fn of(v: &[u8]) -> Classes {
        let mut c = [0usize; 7];
        for b in v {
            c[class(*b) as usize] += 1;
        }
        Classes(c)
    }

    fn counts(&self) -> [usize; 7] {
        self.0
    }
}

/// The base64 and base64url alphabets together: `A-Za-z0-9+/-_`.
fn is_base64_any(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'-' | b'_')
}

/// Shannon entropy of the symbols (each below 256), in bits per symbol, and its share of the most
/// `n` symbols over an alphabet of `size` can have, `log2(min(n, size))` (0 when that is 0; at most 1).
///
/// `H = -sum(p ln p) / ln 2` over the symbols that occur, in symbol order, with `p = count / n` and
/// tot's own `ln`: the same bits everywhere. One symbol gives exactly 0, since `ln 1` is exactly 0.
fn entropy(symbols: impl Iterator<Item = usize>, size: usize) -> (f64, f64) {
    let mut counts = [0usize; 256];
    let mut n = 0usize;
    for s in symbols {
        counts[s & 0xff] += 1;
        n += 1;
    }
    if n == 0 {
        return (0.0, 0.0);
    }
    let total = n as f64;
    let mut nats = 0.0;
    for &c in counts.iter().filter(|c| **c > 0) {
        let p = c as f64 / total;
        nats -= p * ln(p);
    }
    // Each term is at least 0 (`ln p <= 0`); `max` keeps a lone `-0.0` out.
    let nats = nats.max(0.0);
    let most = ln(n.min(size) as f64);
    let share = if most > 0.0 { (nats / most).min(1.0) } else { 0.0 };
    (nats / std::f64::consts::LN_2, share)
}

/// Counts over adjacent byte pairs.
struct Bigrams {
    pairs: usize,
    distinct: usize,
    repeat: usize,
    sequential: usize,
    class_change: usize,
}

impl Bigrams {
    fn of(v: &[u8]) -> Bigrams {
        // One bit per possible pair: 65 536 bits, 8 KiB.
        let mut seen = vec![0u64; 1024];
        let mut b = Bigrams { pairs: 0, distinct: 0, repeat: 0, sequential: 0, class_change: 0 };
        for w in v.windows(2) {
            let (x, y) = (w[0], w[1]);
            b.pairs += 1;
            let pair = usize::from(x) << 8 | usize::from(y);
            let (word, bit) = (pair >> 6, 1u64 << (pair & 63));
            if seen[word] & bit == 0 {
                seen[word] |= bit;
                b.distinct += 1;
            }
            if x == y {
                b.repeat += 1;
            }
            if x.is_ascii_alphanumeric() && y.is_ascii_alphanumeric() && x.abs_diff(y) == 1 {
                b.sequential += 1;
            }
            if class(x) != class(y) {
                b.class_change += 1;
            }
        }
        b
    }
}

/// Words in a name or text that call the value a secret (one word, or two adjacent words joined:
/// `api` `key`, `private` `key`). Sorted.
const SECRET_WORDS: &[&str] = &[
    "accesskey",
    "apikey",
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
    "privatekey",
    "pwd",
    "secret",
    "secrets",
    "token",
    "tokens",
];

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

/// Authorization schemes that precede a credential (`Bearer <token>`). Sorted.
const AUTH_SCHEMES: &[&str] = &["basic", "bearer", "token"];

/// What the words of a name or text say, and the last word.
struct Words<'a> {
    secret: bool,
    key: bool,
    benign: bool,
    last: &'a [u8],
}

impl<'a> Words<'a> {
    /// Splits `text` into words at every byte that is not an ASCII letter or digit and at case
    /// changes (`apiKey` is `api` `Key`; `APIKey` is `API` `Key`), and looks each word, and each
    /// pair of adjacent words joined, up case-insensitively.
    fn of(text: &'a [u8]) -> Words<'a> {
        let mut w = Words { secret: false, key: false, benign: false, last: &[] };
        let mut prev: &[u8] = &[];
        let mut start = None;
        for i in 0..=text.len() {
            let boundary = match text.get(i) {
                None => true,
                Some(b) if !b.is_ascii_alphanumeric() => true,
                Some(b) => start.is_some() && camel_boundary(text, i, *b),
            };
            if boundary && let Some(s) = start.take() {
                let word = &text[s..i];
                w.look(prev, word);
                prev = word;
            }
            if text.get(i).is_some_and(u8::is_ascii_alphanumeric) && start.is_none() {
                start = Some(i);
            }
        }
        w.last = prev;
        w
    }

    fn look(&mut self, prev: &[u8], word: &[u8]) {
        let one = |list: &[&str]| list.iter().any(|e| word.eq_ignore_ascii_case(e.as_bytes()));
        let two = |list: &[&str]| !prev.is_empty() && list.iter().any(|e| joined_eq(prev, word, e.as_bytes()));
        self.secret |= one(SECRET_WORDS) || two(SECRET_WORDS);
        self.key |= one(KEY_WORDS);
        self.benign |= one(BENIGN_WORDS);
    }
}

/// A new word starts at `i` (an upper-case letter) after a lower-case letter or a digit, or after an
/// upper-case letter when a lower-case one follows (`APIKey`: `Key` starts at `K`).
fn camel_boundary(text: &[u8], i: usize, b: u8) -> bool {
    if !b.is_ascii_uppercase() {
        return false;
    }
    let before = i.checked_sub(1).and_then(|j| text.get(j)).copied().unwrap_or(0);
    let after = text.get(i + 1).copied().unwrap_or(0);
    before.is_ascii_lowercase() || before.is_ascii_digit() || (before.is_ascii_uppercase() && after.is_ascii_lowercase())
}

/// `a` followed by `b` equals `want`, ignoring ASCII case.
fn joined_eq(a: &[u8], b: &[u8], want: &[u8]) -> bool {
    a.len() + b.len() == want.len() && want[..a.len()].eq_ignore_ascii_case(a) && want[a.len()..].eq_ignore_ascii_case(b)
}

/// The prefix ends in an assignment: `=`, `:` or `=>`, then optional blanks and an opening quote.
fn assignment(prefix: &[u8]) -> bool {
    let t = trim_end(prefix, b" \t\"'`");
    matches!(t.last(), Some(b'=' | b':')) || t.ends_with(b"=>")
}

/// The prefix ends in an authorization scheme and a blank: `Authorization: Bearer `.
fn auth_scheme(prefix: &[u8], words: &Words<'_>) -> bool {
    let ends_blank = matches!(prefix.last(), Some(b' ' | b'\t'));
    let last_is_word = trim_end(prefix, b" \t").ends_with(words.last) && !words.last.is_empty();
    ends_blank && last_is_word && AUTH_SCHEMES.iter().any(|s| words.last.eq_ignore_ascii_case(s.as_bytes()))
}

fn trim_end<'a>(b: &'a [u8], drop: &[u8]) -> &'a [u8] {
    let end = b.iter().rposition(|c| !drop.contains(c)).map_or(0, |i| i + 1);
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

/// Key and certificate files, by extension. Sorted.
const KEY_EXTENSIONS: &[&str] = &["asc", "cer", "crt", "der", "gpg", "jks", "key", "keystore", "p12", "pem", "pfx"];

/// SSH private key files, by the start of their name. Sorted.
const KEY_NAME_STARTS: &[&str] = &["id_dsa", "id_ecdsa", "id_ed25519", "id_rsa"];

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

/// Path words that mark test or example data (split like names, so `__tests__` is `tests`). Sorted.
const TEST_WORDS: &[&str] =
    &["example", "examples", "fixture", "fixtures", "mock", "mocks", "sample", "samples", "spec", "specs", "test", "testdata", "tests"];

fn in_list(list: &[&str], b: &[u8]) -> bool {
    list.iter().any(|e| b.eq_ignore_ascii_case(e.as_bytes()))
}

/// The file's name: the path after its last `/` or `\`.
fn file_name(path: &[u8]) -> &[u8] {
    path.iter().rposition(|b| matches!(b, b'/' | b'\\')).map_or(path, |i| &path[i + 1..])
}

fn file_kind(path: &[u8]) -> Option<FileKind> {
    let name = file_name(path);
    if name.is_empty() {
        return None;
    }
    // The extension: after the last `.`, unless that is the first byte (`.env` has none).
    let ext = name.iter().rposition(|b| *b == b'.').filter(|i| *i > 0).map_or(&[][..], |i| &name[i + 1..]);
    let starts = |p: &[u8]| name.len() >= p.len() && name[..p.len()].eq_ignore_ascii_case(p);
    if name.eq_ignore_ascii_case(b".env") || name.eq_ignore_ascii_case(b".envrc") || starts(b".env.") || ext.eq_ignore_ascii_case(b"env") {
        Some(FileKind::Env)
    } else if in_list(LOCK_NAMES, name) || ext.eq_ignore_ascii_case(b"lock") {
        Some(FileKind::Lock)
    } else if in_list(KEY_EXTENSIONS, ext) || KEY_NAME_STARTS.iter().any(|p| starts(p.as_bytes())) {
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

/// Any word of the path (split at every non-alphanumeric byte, `.` `_` `-` `/` included) marks
/// test or example data.
fn test_path(path: &[u8]) -> bool {
    path.split(|b| !b.is_ascii_alphanumeric()).any(|w| in_list(TEST_WORDS, w))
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
    "shpat_",
    "sk-",
    "sk_live_",
    "sk_test_",
    "xapp-",
    "xoxa-",
    "xoxb-",
    "xoxe-",
    "xoxp-",
];

/// Base64 with the given two extra characters: a non-empty body over `A-Za-z0-9` and those two,
/// then up to two `=`. Padded, the length is a multiple of 4; unpadded, the body's length is not
/// 1 more than one (no base64 string has that length).
fn base64_shape(v: &[u8], c62: u8, c63: u8) -> bool {
    let body = trim_end(v, b"=");
    let pad = v.len() - body.len();
    if body.is_empty() || pad > 2 || !body.iter().all(|b| b.is_ascii_alphanumeric() || *b == c62 || *b == c63) {
        return false;
    }
    if pad > 0 { v.len().is_multiple_of(4) } else { body.len() % 4 != 1 }
}

/// A JWT's shape: three base64url parts joined by `.`, the first two non-empty, the header starting
/// with `eyJ` (base64 of `{"`). The signature may be empty (`alg` `none`).
fn jwt_shape(v: &[u8]) -> bool {
    let mut parts = v.split(|b| *b == b'.');
    let (Some(header), Some(payload), Some(signature), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let b64url = |p: &[u8]| p.iter().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
    header.starts_with(b"eyJ") && !payload.is_empty() && b64url(header) && b64url(payload) && b64url(signature)
}

/// A UUID: 8-4-4-4-12 hex digits.
fn uuid_shape(v: &[u8]) -> bool {
    v.len() == 36 && v.iter().enumerate().all(|(i, b)| if matches!(i, 8 | 13 | 18 | 23) { *b == b'-' } else { b.is_ascii_hexdigit() })
}

/// The label of the first PEM header in the value (`-----BEGIN <label>-----`), if it has one.
fn pem_label(v: &[u8]) -> Option<&[u8]> {
    const BEGIN: &[u8] = b"-----BEGIN ";
    let start = find(v, BEGIN)? + BEGIN.len();
    let rest = &v[start..];
    let end = find(rest, b"-----")?;
    Some(&rest[..end])
}

/// The first position of `needle` in `hay`. Linear in `hay` times the needle's length (at most 11).
fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
mod bit_exact;
#[cfg(test)]
mod props;
#[cfg(test)]
mod tests;
