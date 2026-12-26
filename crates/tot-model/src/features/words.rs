//! The words of a name, a text or a path, and which word lists each is in.
//!
//! A word is looked up once, in a table made at compile time from the lists, which says every list
//! it is in.

use super::{
    BENIGN_WORDS, CLASSES, Class, KEY_WORDS, MAX_WORD, NOT_SECRET_AFTER, NOT_SECRET_BEFORE, SECRET_QUALIFIERS, SECRET_WORDS, TEST_WORDS,
    bare_word,
};

/// The lists a word is in: an or of the bits below.
type Lists = u8;

const SECRET: Lists = 1;
const QUALIFIER: Lists = 2;
const KEY: Lists = 4;
const BENIGN: Lists = 8;
const BEFORE: Lists = 16;
const AFTER: Lists = 32;
const TEST: Lists = 64;

const LISTS: &[(&[&str], Lists)] = &[
    (SECRET_WORDS, SECRET),
    (SECRET_QUALIFIERS, QUALIFIER),
    (KEY_WORDS, KEY),
    (BENIGN_WORDS, BENIGN),
    (NOT_SECRET_BEFORE, BEFORE),
    (NOT_SECRET_AFTER, AFTER),
    (TEST_WORDS, TEST),
];

/// A word of up to 16 letters and digits as a number, the same in either case. No such byte gives a
/// zero, so words of different lengths differ too.
const fn pack(word: &[u8]) -> u128 {
    let mut packed = 0;
    let mut i = 0;
    while i < word.len() {
        packed = packed << 8 | (word[i] | 0x20) as u128;
        i += 1;
    }
    packed
}

/// The longest word [`pack`] tells from every other.
const MAX_PACKED: usize = 16;

/// The bit of a letter, the same in either case. A digit shares its bit with a letter.
const fn letter(b: u8) -> u32 {
    1 << (b & 31)
}

const SLOTS: usize = 256;

#[derive(Clone, Copy)]
struct Slot {
    word: u128,
    /// 0 in an empty slot.
    lists: Lists,
}

struct Table {
    slots: [Slot; SLOTS],
    /// The first letters of the words that start a secret, and the last letters of those that end one.
    starts: u32,
    ends: u32,
}

static TABLE: Table = Table::new();

impl Table {
    const fn new() -> Table {
        let mut table = Table { slots: [Slot { word: 0, lists: 0 }; SLOTS], starts: 0, ends: 0 };
        let mut l = 0;
        while l < LISTS.len() {
            let (list, bit) = LISTS[l];
            let mut i = 0;
            while i < list.len() {
                let text = list[i].as_bytes();
                assert!(!text.is_empty() && text.len() <= MAX_PACKED, "a word that `pack` tells from every other");
                let word = pack(text);
                let mut at = slot_of(word);
                while table.slots[at].lists != 0 && table.slots[at].word != word {
                    at = (at + 1) % SLOTS;
                }
                table.slots[at] = Slot { word, lists: table.slots[at].lists | bit };
                if bit & (SECRET | QUALIFIER) != 0 {
                    table.starts |= letter(text[0]);
                }
                if bit & (SECRET | KEY) != 0 {
                    table.ends |= letter(text[text.len() - 1]);
                }
                i += 1;
            }
            l += 1;
        }
        table
    }

    /// The lists that `word`, of letters and digits, is in, ignoring case.
    fn lists(&self, word: &[u8]) -> Lists {
        debug_assert!(word.iter().all(u8::is_ascii_alphanumeric), "a word of letters and digits");
        if word.is_empty() || word.len() > MAX_PACKED {
            return 0;
        }
        let packed = pack(word);
        let mut at = slot_of(packed);
        // Most slots are empty, so this ends.
        while self.slots[at].lists != 0 {
            if self.slots[at].word == packed {
                return self.slots[at].lists;
            }
            at = (at + 1) % SLOTS;
        }
        0
    }

    /// False if a word that starts with `first` and ends with `last` can't be a secret word, alone
    /// or run together.
    fn may_be_secret(&self, first: Option<&u8>, last: Option<&u8>) -> bool {
        first.is_some_and(|b| self.starts & letter(*b) != 0) && last.is_some_and(|b| self.ends & letter(*b) != 0)
    }

    /// The lists that `word` is in, alone or run together: a qualifier or a secret word and then a
    /// secret or a key word is a secret (`accesstoken`), and with a key word also a key (`privkey`).
    fn lists_run_together(&self, word: &[u8]) -> Lists {
        let mut lists = self.lists(word);
        if !self.may_be_secret(word.first(), word.last()) {
            return lists;
        }
        // A split outside the lists' longest words can't match.
        let least = word.len().saturating_sub(RUN_SECOND).max(1);
        let most = word.len().saturating_sub(1).min(RUN_FIRST);
        for (first, second) in (least..=most).map(|i| word.split_at(i)) {
            let second = self.lists(second) & (SECRET | KEY);
            if second != 0 && self.lists(first) & (SECRET | QUALIFIER) != 0 {
                lists |= SECRET | second;
            }
        }
        lists
    }
}

/// The slot to start looking for a packed word at.
const fn slot_of(word: u128) -> usize {
    // The top byte of the product depends on every byte of the word.
    (word.wrapping_mul(0x9E37_79B9_7F4A_7C15_D6E8_FEB8_6659_FD93) >> 120) as usize % SLOTS
}

/// The longest entry of a word list.
const fn longest(list: &[&str]) -> usize {
    let mut n = 0;
    let mut i = 0;
    while i < list.len() {
        if list[i].len() > n {
            n = list[i].len();
        }
        i += 1;
    }
    n
}

const fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

/// The longest start of words run together: a qualifier or a secret word.
const RUN_FIRST: usize = max(longest(SECRET_QUALIFIERS), longest(SECRET_WORDS));

/// The longest rest: a secret or a key word.
const RUN_SECOND: usize = max(longest(SECRET_WORDS), longest(KEY_WORDS));

/// What the words of a name or text say, and the last word.
#[derive(Default)]
pub(super) struct Words<'a> {
    pub(super) secret: bool,
    pub(super) key: bool,
    pub(super) benign: bool,
    pub(super) last: &'a [u8],
}

/// Whether any word of `text` is a secret word, by the rules of [`Words::of`].
pub(super) fn any_secret(text: &[u8]) -> bool {
    Words::until(text, |w| w.secret).secret
}

/// Whether any word of `path` marks test or example data.
pub(super) fn any_test(path: &[u8]) -> bool {
    each(path).any(|word| TABLE.lists(word) & TEST != 0)
}

impl<'a> Words<'a> {
    /// Looks each word of `text` ([`each`]), and each pair of adjacent words joined, up
    /// case-insensitively.
    pub(super) fn of(text: &'a [u8]) -> Words<'a> {
        Words::until(text, |_| false)
    }

    /// As [`Words::of`], up to the word after which `done` says what was asked is known.
    fn until(text: &'a [u8], done: impl Fn(&Words<'a>) -> bool) -> Words<'a> {
        let mut w = Words::default();
        let mut words = each(text);
        let mut next = words.next();
        while let Some(word) = next {
            // A word is looked up with the one after it, which can excuse it (`token_ttl`).
            next = words.next();
            w.look(w.last, word, next.unwrap_or_default());
            w.last = word;
            if done(&w) {
                break;
            }
        }
        w
    }

    /// A word is looked up as it is and without trailing digits (`Key2` is `Key`). It is a secret
    /// word if it is one, or a qualifier or a secret word run together with a secret or key word
    /// (`SECRETKEY`, `accesstoken`, `privkey`), and so is a pair of adjacent words joined
    /// (`api` `Key2` is `apikey`) — unless it is a setting: right after [`NOT_SECRET_BEFORE`]
    /// (`max_tokens`) or right before [`NOT_SECRET_AFTER`] (`token_ttl`), in which case it does
    /// not count as a secret, but still as a key or a benign word. The exclusion compares the bare
    /// neighbors, so `max2_tokens` is excused too.
    fn look(&mut self, prev: &[u8], word: &[u8], next: &[u8]) {
        if word.len() > MAX_WORD {
            return;
        }
        let bare = bare_word(word);
        let mut lists = TABLE.lists_run_together(word);
        if bare.len() != word.len() {
            lists |= TABLE.lists_run_together(bare);
        }
        self.key |= lists & KEY != 0;
        self.benign |= lists & BENIGN != 0;
        if !self.secret && (lists & SECRET != 0 || joined_is_secret(prev, bare)) {
            self.secret = TABLE.lists(bare_word(prev)) & BEFORE == 0 && TABLE.lists(bare_word(next)) & AFTER == 0;
        }
    }
}

/// `a` and `b` joined are a secret word.
fn joined_is_secret(a: &[u8], b: &[u8]) -> bool {
    let len = a.len().saturating_add(b.len());
    if len > MAX_WORD || !TABLE.may_be_secret(a.first(), b.last()) {
        return false;
    }
    let mut joined = [0u8; MAX_WORD];
    joined[..a.len()].copy_from_slice(a);
    joined[a.len()..len].copy_from_slice(b);
    TABLE.lists_run_together(&joined[..len]) & SECRET != 0
}

/// Each word of `text`, cut at every byte that is not an ASCII letter or digit and at case changes
/// (`apiKey` is `api` `Key`; `APIKey` is `API` `Key`; `FooTest` is `Foo` `Test`).
fn each(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    runs(text, Class::is_alphanumeric)
}

/// Each run of letters in `text`, cut as [`each`] cuts words, and at digits too.
pub(super) fn letters(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    runs(text, |c| matches!(c, Class::Upper | Class::Lower))
}

fn runs(text: &[u8], of: impl Fn(Class) -> bool) -> impl Iterator<Item = &[u8]> {
    let class_at = move |i: usize| text.get(i).map(|b| CLASSES[usize::from(*b)]).filter(|c| of(*c));
    let mut at = 0;
    std::iter::from_fn(move || {
        while at < text.len() && class_at(at).is_none() {
            at += 1;
        }
        let start = at;
        let mut before = class_at(at)?;
        at += 1;
        while let Some(class) = class_at(at) {
            // An upper-case letter starts a word after a lower-case letter or a digit, or before a
            // lower-case letter (`APIKey`: `Key` starts at `K`).
            if class == Class::Upper && (before != Class::Upper || class_at(at + 1) == Some(Class::Lower)) {
                break;
            }
            before = class;
            at += 1;
        }
        Some(&text[start..at])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table says what a plain look through every list does, in any case.
    #[test]
    fn the_table_agrees_with_the_lists() {
        let mut probes: Vec<String> =
            ["", "a", "zzzz", "tokenn", "toke", "key1", "sha25", "authorizationauth", "0", "abcdefghijklmnopq"].map(str::to_owned).to_vec();
        for word in LISTS.iter().flat_map(|(list, _)| *list) {
            probes.extend([(*word).to_owned(), word.to_ascii_uppercase(), format!("{word}s"), word[1..].to_owned()]);
        }
        for probe in &probes {
            let want =
                LISTS.iter().filter(|(list, _)| list.iter().any(|e| e.eq_ignore_ascii_case(probe))).fold(0, |all, (_, bit)| all | bit);
            assert_eq!(TABLE.lists(probe.as_bytes()), want, "{probe:?}");
        }
    }

    #[test]
    fn text_is_cut_into_words() {
        for (text, want) in [
            ("", &[][..]),
            ("--", &[]),
            ("apiKey", &["api", "Key"]),
            ("APIKey", &["API", "Key"]),
            ("a1B2c", &["a1", "B2c"]),
            ("HTTP2Server", &["HTTP2", "Server"]),
            ("ABC", &["ABC"]),
            ("AB c", &["AB", "c"]),
            (" x_YZ\u{e9}w", &["x", "YZ", "w"]),
        ] {
            assert!(each(text.as_bytes()).eq(want.iter().map(|w| w.as_bytes())), "{text:?}");
        }
    }
}
