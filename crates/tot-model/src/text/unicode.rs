//! Version 2's Unicode step: NFKC (UAX #15), then full case folding (`CaseFolding.txt`, statuses C
//! and F), then NFKC again, since folding can leave a letter and a mark that compose.
//!
//! The tables are those of Unicode 16.0: both crates are pinned to a release that has them
//! (`Cargo.toml`), and the version is in [`TAG_V2`](super::TAG_V2). A code point that Unicode 16.0
//! does not assign has no mapping in its tables, so it stays as it is; a later Unicode version that
//! maps it is another tag.

use caseless::Caseless as _;
use unicode_normalization::UnicodeNormalization as _;

/// `line` in NFKC, case-folded, in NFKC.
pub(super) fn fold(line: &str) -> String {
    line.nfkc().default_case_fold().nfkc().collect()
}

/// Whether [`fold`] leaves `s` as it is, as it does every part of a text it made. Not the same as "no
/// code point folds": `ǰ` folds to `j` and a caron, which NFKC then composes again.
pub(super) fn is_folded(s: &str) -> bool {
    s.is_ascii() && !s.bytes().any(|b| b.is_ascii_uppercase()) || fold(s) == s
}

#[cfg(test)]
mod tests {
    use super::super::normalize;
    use super::*;

    /// A dependency bump that moves the Unicode version changes terms: it needs a new tag.
    #[test]
    fn both_tables_are_those_of_the_unicode_version_in_the_tag() {
        let (major, minor, _) = unicode_normalization::UNICODE_VERSION;
        assert_eq!(super::super::TAG_V2, format!("tot-text-features-v2+unicode-{major}.{minor}"));
        let (major, minor, _) = caseless::UNICODE_VERSION;
        assert_eq!(super::super::TAG_V2, format!("tot-text-features-v2+unicode-{major}.{minor}"));
    }

    /// For every code point: what is folded stays as it is when folded again, and the rules before it
    /// (removed code points, spaces, controls) have nothing left to do after it.
    #[test]
    fn every_code_point_folds_to_what_stays() {
        for c in ('\0'..=char::MAX).filter_map(normalize) {
            let mut bytes = [0; 4];
            let folded = fold(c.encode_utf8(&mut bytes));
            assert!(is_folded(&folded), "{c:?} gives {folded:?}");
            assert!(folded.chars().all(|f| normalize(f) == Some(f)), "{c:?} gives {folded:?}");
        }
    }

    #[test]
    fn unassigned_code_points_stay() {
        // U+0378 and U+E0080 are unassigned in Unicode 16.0; U+A7CE is a capital letter only from 17.0.
        for c in ["\u{378}", "\u{e0080}", "\u{a7ce}"] {
            assert_eq!(fold(c), c);
            assert!(is_folded(c));
        }
    }
}
