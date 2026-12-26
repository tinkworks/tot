//! What a value looks like to a reader: words, parts, and a digest that is named as one.

use super::{
    BASE64_MAX_PAD, BLANKS, DIFF_MARKS, DIGEST_GAP, DIGEST_JOINTS, DIGESTS, PART_ENDS, SEPARATORS, URL_ENDS, URL_START,
    WORD_MAX_CONSONANTS, WORD_MIN, WORD_VOWELS, find, is_base64_any, trim_end,
};

/// `v` without the mark of a diff's line, if it starts with one.
pub(super) fn unmarked(v: &[u8]) -> &[u8] {
    match v {
        [mark, rest @ ..] if DIFF_MARKS.contains(mark) => rest,
        _ => v,
    }
}

const UPPER: u8 = 1;
const LOWER: u8 = 2;
const VOWEL: u8 = 4;
const SEPARATOR: u8 = 8;
const PART_END: u8 = 16;

/// What each byte is to [`Shape::of`]: an or of the bits above.
static KINDS: [u8; 256] = {
    let mut kinds = [0; 256];
    let mut b = 0u8;
    loop {
        kinds[b as usize] = if b.is_ascii_uppercase() { UPPER } else { 0 }
            | if b.is_ascii_lowercase() { LOWER } else { 0 }
            | if has(WORD_VOWELS, b) { VOWEL } else { 0 }
            | if has(SEPARATORS, b) { SEPARATOR } else { 0 }
            | if has(PART_ENDS, b) { PART_END } else { 0 };
        if b == u8::MAX {
            break kinds;
        }
        b += 1;
    }
};

const fn has(bytes: &[u8], b: u8) -> bool {
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b {
            return true;
        }
        i += 1;
    }
    false
}

/// The words and parts of a value, counted in one pass.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Shape {
    /// The bytes in runs of letters that read as words, and the longest such run. A run ends at any
    /// other byte and at a case change, as a word of a name does.
    pub(super) word_bytes: usize,
    pub(super) longest_word: usize,
    /// The longest part between [`PART_ENDS`].
    pub(super) longest_part: usize,
    /// How many bytes are [`SEPARATORS`].
    pub(super) separators: usize,
}

impl Shape {
    pub(super) fn of(v: &[u8]) -> Shape {
        let kind_at = |i: usize| v.get(i).map_or(PART_END, |b| KINDS[usize::from(*b)]);
        let mut out = Shape::default();
        let mut part = 0;
        // The run so far: its length, whether it has a vowel, its last consonants and the most in a row.
        let (mut run, mut vowel, mut consonants, mut most) = (0, false, 0, 0);
        let (mut before, mut kind) = (0, kind_at(0));
        // One step past the end, to end the last run.
        for i in 0..=v.len() {
            let next = kind_at(i + 1);
            out.separators += usize::from(kind & SEPARATOR != 0);
            part = if kind & PART_END != 0 { 0 } else { part + 1 };
            out.longest_part = out.longest_part.max(part);

            let letter = kind & (UPPER | LOWER) != 0;
            let starts = (kind & UPPER != 0) && ((before & UPPER == 0) || (next & LOWER != 0));
            let goes_on = letter && !starts;
            let word = !goes_on && vowel && run >= WORD_MIN && most <= WORD_MAX_CONSONANTS;
            let len = if word { run } else { 0 };
            out.word_bytes += len;
            out.longest_word = out.longest_word.max(len);

            let is_vowel = kind & VOWEL != 0;
            run = if goes_on { run + 1 } else { usize::from(letter) };
            vowel = (vowel && goes_on) || is_vowel;
            consonants = if is_vowel || !letter {
                0
            } else if goes_on {
                consonants + 1
            } else {
                1
            };
            most = if goes_on { most.max(consonants) } else { consonants };
            (before, kind) = (kind, next);
        }
        out
    }
}

/// `v` is a digest that is named as one of [`DIGESTS`], at its own start or at the end of `prefix`,
/// and has that digest's length. A name alone is not enough: a token after `sha256:` stays a token.
pub(super) fn named_digest(v: &[u8], prefix: &[u8]) -> bool {
    let before = trim_end(prefix, |b| DIGEST_GAP.contains(&b));
    DIGESTS.iter().any(|(name, size)| {
        let name = name.as_bytes();
        let inside = v.split_at_checked(name.len()).filter(|(start, _)| start.eq_ignore_ascii_case(name));
        if let Some((_, [joint, digest @ ..])) = inside
            && DIGEST_JOINTS.contains(joint)
            && is_digest(digest, *size)
        {
            return true;
        }
        before.len() < prefix.len() && ends_with_word(before, name) && is_digest(v, *size)
    })
}

/// `v` holds a URL with a password that is not empty (`postgres://user:password@host/db`), or is
/// where a URL at the end of `prefix` has one (`postgres://user:`). A port is not a password.
pub(super) fn url_password(v: &[u8], prefix: &[u8]) -> bool {
    if let Some(start) = find(v, URL_START) {
        let authority = until_url_end(v.get(start + URL_START.len()..).unwrap_or_default());
        // The host starts after the last `@`, and the password after the first `:`.
        let user = authority.iter().rposition(|b| *b == b'@').map_or(&[][..], |at| &authority[..at]);
        return user.iter().position(|b| *b == b':').is_some_and(|colon| colon + 1 < user.len());
    }
    let Some(start) = prefix.windows(URL_START.len()).rposition(|w| w == URL_START) else {
        return false;
    };
    let user = &prefix[start + URL_START.len()..];
    let open = user.contains(&b':') && !user.iter().any(|b| URL_ENDS.contains(b) || BLANKS.contains(b) || *b == b'@');
    open && !until_url_end(v).iter().all(u8::is_ascii_digit)
}

/// The start of `text` up to the end of a URL's user, password and host.
fn until_url_end(text: &[u8]) -> &[u8] {
    text.split(|b| URL_ENDS.contains(b)).next().unwrap_or_default()
}

/// `text` ends with `word`, in any case, and with no letter or digit right before it.
fn ends_with_word(text: &[u8], word: &[u8]) -> bool {
    text.len().checked_sub(word.len()).is_some_and(|at| {
        let (rest, end) = text.split_at(at);
        end.eq_ignore_ascii_case(word) && !rest.last().is_some_and(u8::is_ascii_alphanumeric)
    })
}

/// `v` is `size` bytes in hex or in base64 of either alphabet, padded or not.
fn is_digest(v: &[u8], size: usize) -> bool {
    if v.len() == 2 * size && v.iter().all(u8::is_ascii_hexdigit) {
        return true;
    }
    let body = trim_end(v, |b| b == b'=');
    let pad = v.len() - body.len();
    body.len() == (4 * size).div_ceil(3)
        && (pad == 0 || (pad <= BASE64_MAX_PAD && v.len().is_multiple_of(4)))
        && body.iter().all(|b| is_base64_any(*b))
}
