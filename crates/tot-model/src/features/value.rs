//! What a value looks like to a reader: words, parts, and a digest that is named as one.

use super::{
    BASE64_MAX_PAD, BLANKS, DIFF_MARKS, DIGEST_GAP, DIGEST_JOINTS, DIGESTS, PART_ENDS, URL_ENDS, URL_START, WORD_MAX_CONSONANTS, WORD_MIN,
    WORD_VOWELS, find, is_base64_any, trim_end, words,
};

/// `v` without the mark of a diff's line, if it starts with one.
pub(super) fn unmarked(v: &[u8]) -> &[u8] {
    match v {
        [mark, rest @ ..] if DIFF_MARKS.contains(mark) => rest,
        _ => v,
    }
}

/// The bytes of `v` in runs of letters that read as words, and the longest such run.
pub(super) fn words(v: &[u8]) -> (usize, usize) {
    words::letters(v).filter(|run| is_wordlike(run)).fold((0, 0), |(all, longest), run| (all + run.len(), longest.max(run.len())))
}

/// Long enough, with a vowel, and with no long run of consonants.
fn is_wordlike(run: &[u8]) -> bool {
    if run.len() < WORD_MIN {
        return false;
    }
    let (mut vowel, mut consonants) = (false, 0);
    for b in run {
        if WORD_VOWELS.contains(b) {
            (vowel, consonants) = (true, 0);
        } else if consonants == WORD_MAX_CONSONANTS {
            return false;
        } else {
            consonants += 1;
        }
    }
    vowel
}

/// The length of the longest part of `v` between [`PART_ENDS`].
pub(super) fn longest_part(v: &[u8]) -> usize {
    v.split(|b| PART_ENDS.contains(b)).map(<[u8]>::len).max().unwrap_or(0)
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
