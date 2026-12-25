//! Which feature of a text model a term is: the lookup made for each of a text's thousands of terms.
//!
//! A term is looked up by a key, a number of 16 bytes. The key of a term of up to [`SHORT`] bytes,
//! which nearly every n-gram and word is, holds the whole term, so equal keys are equal terms. The
//! key of a longer one holds a hash, and its name is compared as well.
//!
//! Neither a text nor a model file can be made for slow lookups: which list a key is in depends on a
//! random multiplier, made for each index. For any two keys the chance that they share a list is at
//! most 2 in the number of lists (Dietzfelbinger and others, "A reliable randomized algorithm for the
//! closest-pair problem", 1997), and there are at least two lists a term, so on average over the
//! random numbers a lookup meets at most about one other term, whatever the vocabulary. The hash of a
//! longer term is the standard library's, randomly keyed too. The random numbers decide only where a
//! term is kept, never which feature it is.

use std::hash::{BuildHasher, RandomState};

use super::{HOST, MARK, NGRAM, WORD};
use crate::LoadedModel;

/// The bytes of a key.
const KEY: usize = 16;

/// The longest term, without its prefix, that a key holds whole; the key's last byte says the kind
/// and the length.
const SHORT: usize = KEY - 1;

/// The kind of a term: which prefix it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Word = 1,
    Ngram,
    Host,
    Mark,
}

impl Kind {
    const ALL: &[Kind] = &[Kind::Word, Kind::Ngram, Kind::Host, Kind::Mark];

    pub(super) const fn prefix(self) -> &'static str {
        match self {
            Kind::Word => WORD,
            Kind::Ngram => NGRAM,
            Kind::Host => HOST,
            Kind::Mark => MARK,
        }
    }

    /// The last byte of a key that holds a term of `len` bytes whole.
    fn tag(self, len: usize) -> u8 {
        (self as u8) << 4 | u8::try_from(len).unwrap_or(u8::MAX) & 0xf
    }

    /// The last byte of a key that is a hash.
    fn hash_tag(self) -> u8 {
        0xf0 | self as u8
    }
}

/// The key `low` holds in its first [`SHORT`] bytes, with `tag` as its last.
fn tagged(low: u128, tag: u8) -> u128 {
    low & (u128::MAX >> 8) | u128::from(tag) << 120
}

/// The key of a term of more than [`SHORT`] bytes.
#[cold]
fn long_key(random: &RandomState, kind: Kind, body: &[u8]) -> u128 {
    tagged(u128::from(random.hash_one(body)), kind.hash_tag())
}

fn key_of(random: &RandomState, kind: Kind, body: &[u8]) -> u128 {
    if body.len() > SHORT {
        return long_key(random, kind, body);
    }
    let mut bytes = [0; KEY];
    for (to, from) in bytes.iter_mut().zip(body) {
        *to = *from;
    }
    tagged(u128::from_le_bytes(bytes), kind.tag(body.len()))
}

/// A text whose n-grams are looked up: its bytes, and zeros to read a whole key past its end.
pub(super) struct Padded(Vec<u8>);

impl Padded {
    pub(super) fn new(text: &str) -> Padded {
        let mut bytes = Vec::with_capacity(text.len().saturating_add(KEY));
        bytes.extend_from_slice(text.as_bytes());
        bytes.extend_from_slice(&[0; KEY]);
        Padded(bytes)
    }

    /// The key of the n-gram from `start` to `end`, as [`key_of`] gives.
    fn ngram(&self, random: &RandomState, start: usize, end: usize) -> u128 {
        let len = end.saturating_sub(start);
        let read = self.0.get(start..).and_then(|rest| rest.first_chunk::<KEY>());
        match read {
            Some(bytes) if len <= SHORT => {
                let past = u128::MAX.checked_shl(u32::try_from(len.saturating_mul(8)).unwrap_or(u32::MAX)).unwrap_or(0);
                tagged(u128::from_le_bytes(*bytes) & !past, Kind::Ngram.tag(len))
            }
            _ => key_of(random, Kind::Ngram, self.0.get(start..end).unwrap_or_default()),
        }
    }
}

/// The feature of each term of a model's vocabulary.
#[derive(Clone, Debug)]
pub(super) struct Index {
    /// Where each list starts in `keys` and `features`, and the end of the last one. A power of two
    /// of lists, at least twice the features.
    starts: Vec<u32>,
    /// The terms' keys, list after list, and the feature of each.
    keys: Vec<u128>,
    features: Vec<u32>,
    multiplier: Multiplier,
    random: RandomState,
}

/// Which list a key is in: the top bits of the key times an odd number, random but in tests.
#[derive(Clone, Copy, Debug)]
struct Multiplier {
    odd: u128,
    /// How far down those bits are.
    shift: u32,
}

impl Multiplier {
    /// For `lists` lists, a power of two from 2.
    fn new(number: u128, lists: usize) -> Multiplier {
        Multiplier { odd: number | 1, shift: u128::BITS.saturating_sub(lists.trailing_zeros()) }
    }

    fn list(self, key: u128) -> usize {
        (key.wrapping_mul(self.odd) >> self.shift) as usize
    }
}

impl Index {
    /// The index of the terms that `model` names, each with a prefix of a [`Kind`].
    pub(super) fn new(model: &LoadedModel) -> Index {
        let random = RandomState::new();
        let number = u128::from(random.hash_one(0_u8)) << 64 | u128::from(random.hash_one(1_u8));
        let terms = (0..model.features()).map(|i| {
            let name = model.feature_name(i).unwrap_or_default();
            let term = Kind::ALL.iter().find_map(|kind| Some((*kind, name.strip_prefix(kind.prefix())?)));
            // No term has the key 0, so a name of no kind is never found.
            term.map_or(0, |(kind, body)| key_of(&random, kind, body.as_bytes()))
        });
        let terms = terms.collect();
        Index::of(terms, number, random)
    }

    /// The index of features whose terms have `terms` as keys.
    fn of(terms: Vec<u128>, number: u128, random: RandomState) -> Index {
        let lists = terms.len().saturating_mul(2).max(2).next_power_of_two();
        let multiplier = Multiplier::new(number, lists);
        let mut sorted: Vec<(usize, u128, u32)> = (0..).zip(terms).map(|(i, key)| (multiplier.list(key), key, i)).collect();
        sorted.sort_unstable();
        let mut starts = Vec::with_capacity(lists.saturating_add(1));
        let mut start = 0_usize;
        for list in 0..=lists {
            start = start.saturating_add(sorted.get(start..).unwrap_or_default().iter().take_while(|(l, ..)| *l < list).count());
            starts.push(u32::try_from(start).unwrap_or(u32::MAX));
        }
        let keys = sorted.iter().map(|(_, key, _)| *key).collect();
        let features = sorted.iter().map(|(.., feature)| *feature).collect();
        Index { starts, keys, features, multiplier, random }
    }

    #[inline]
    fn find(&self, key: u128, is_term: impl Fn(usize) -> bool) -> Option<usize> {
        let list = self.multiplier.list(key);
        let [start, end] = *self.starts.get(list..)?.first_chunk::<2>()?;
        for at in start as usize..end as usize {
            if self.keys.get(at) == Some(&key) {
                let feature = *self.features.get(at)? as usize;
                if is_term(feature) {
                    return Some(feature);
                }
            }
        }
        None
    }

    /// The feature of `model`, which this is the index of, for the term `body` of `kind`.
    pub(super) fn term(&self, model: &LoadedModel, kind: Kind, body: &str) -> Option<usize> {
        self.find(key_of(&self.random, kind, body.as_bytes()), |feature| {
            body.len() <= SHORT || model.feature_name(feature).and_then(|name| name.strip_prefix(kind.prefix())) == Some(body)
        })
    }

    /// The feature for the n-gram of `text` from `start` to `end`, as [`Index::term`].
    pub(super) fn ngram(&self, model: &LoadedModel, text: &Padded, start: usize, end: usize) -> Option<usize> {
        self.find(text.ngram(&self.random, start, end), |feature| {
            end.saturating_sub(start) <= SHORT
                || model.feature_name(feature).and_then(|name| name.strip_prefix(NGRAM)).map(str::as_bytes) == text.0.get(start..end)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::model;
    use super::*;

    /// A term is found as its own feature, by either way in, and nothing near it is.
    #[test]
    fn a_term_is_found_only_as_itself() {
        let holder = model(&["w:a", "c:abc"], &[1.0, 1.0], &[0.0, 0.0]).into_model();
        let index = Index::new(&holder);
        assert_eq!(index.term(&holder, Kind::Word, "a"), Some(0));
        assert_eq!(index.term(&holder, Kind::Ngram, "abc"), Some(1));
        assert_eq!(index.ngram(&holder, &Padded::new("xabc"), 1, 4), Some(1));
        for (kind, body) in
            [(Kind::Word, "abc"), (Kind::Word, ""), (Kind::Ngram, "a"), (Kind::Ngram, "ab"), (Kind::Ngram, "abcd"), (Kind::Mark, "a")]
        {
            assert_eq!(index.term(&holder, kind, body), None, "{kind:?} {body:?}");
        }
    }

    /// Terms of different kinds, lengths or bytes have different keys, up to the longest held whole
    /// and past it.
    #[test]
    fn different_terms_have_different_keys() {
        let bodies = ["a", "A", "ab", "url", "caf\u{e9}", "fifteen-bytes-x", "fifteen-bytes-y", "sixteen-bytes-xy", "sixteen-bytes-xz"];
        let random = RandomState::new();
        let mut keys: Vec<u128> = Kind::ALL.iter().flat_map(|kind| bodies.iter().map(|b| key_of(&random, *kind, b.as_bytes()))).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), Kind::ALL.len().saturating_mul(bodies.len()));
    }

    /// A key read from the text is the key of the n-gram on its own, at every place and length.
    #[test]
    fn a_key_read_in_place_is_the_key_of_the_ngram() {
        let text = "ab \u{e9}t\u{e9} \u{20ac}\u{20ac}\u{1f600}\u{1f600}\u{1f600}\u{1f600}\u{1f600} end";
        let padded = Padded::new(text);
        let random = RandomState::new();
        for start in 0..text.len() {
            for end in start.saturating_add(1)..=text.len() {
                assert_eq!(padded.ngram(&random, start, end), key_of(&random, Kind::Ngram, &text.as_bytes()[start..end]), "{start} {end}");
            }
        }
    }

    /// Two long terms with one key, as a hash may give, are told apart by name.
    #[test]
    fn equal_hashes_are_told_apart() {
        let names = ["w:awordlongerthanakey", "w:anotherwordlongerthanakey"];
        let holder = model(&names, &[1.0, 1.0], &[0.0, 0.0]).into_model();
        for (feature, name) in names.iter().enumerate() {
            let body = name.strip_prefix(WORD).expect("a word");
            let random = RandomState::new();
            let key = key_of(&random, Kind::Word, body.as_bytes());
            let index = Index::of(vec![key, key], 1, random);
            assert_eq!(index.term(&holder, Kind::Word, body), Some(feature), "{name}");
        }
    }

    /// The same for n-grams, which are looked up where they are in the text.
    #[test]
    fn equal_hashes_of_ngrams_are_told_apart() {
        let names = ["c:\u{1f600}\u{1f600}\u{1f600}\u{1f600}\u{1f600}", "c:\u{1f601}\u{1f601}\u{1f601}\u{1f601}\u{1f601}"];
        let holder = model(&names, &[1.0, 1.0], &[0.0, 0.0]).into_model();
        for (feature, name) in names.iter().enumerate() {
            let body = name.strip_prefix(NGRAM).expect("an n-gram");
            let random = RandomState::new();
            let key = key_of(&random, Kind::Ngram, body.as_bytes());
            let index = Index::of(vec![key, key], 1, random);
            assert_eq!(index.ngram(&holder, &Padded::new(body), 0, body.len()), Some(feature), "{name}");
        }
    }

    /// Two indexes of one model keep its terms by different random numbers, for short terms and long
    /// ones, so a model file cannot be made for them.
    #[test]
    fn each_index_has_its_own_random_numbers() {
        let holder = model(&["w:a"], &[1.0], &[0.0]).into_model();
        let (a, b) = (Index::new(&holder), Index::new(&holder));
        assert_ne!(a.multiplier.odd, b.multiplier.odd);
        let long = b"awordlongerthanakey";
        assert_ne!(key_of(&a.random, Kind::Word, long), key_of(&b.random, Kind::Word, long));
    }

    /// Words that differ only in their last bytes, or only in their first, are spread over the lists,
    /// and each is found. The multipliers are fixed here, so that the test cannot fail by chance.
    #[test]
    fn like_words_are_spread_over_the_lists() {
        let last: Vec<String> = (0..4096).map(|i| format!("w:aaaaaaaaaa{i:05}")).collect();
        let first: Vec<String> = (0..4096).map(|i| format!("w:{i:05}aaaaaaaaaa")).collect();
        for names in [last, first] {
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            let ones = vec![1.0; names.len()];
            let holder = model(&names, &ones, &ones).into_model();
            for number in [0x9E37_79B9_7F4A_7C15_D6E8_FEB8_6659_FD93, 0x2545_F491_4F6C_DD1D_BF58_476D_1CE4_E5B9] {
                let random = RandomState::new();
                let bodies: Vec<&str> = names.iter().map(|n| n.strip_prefix(WORD).expect("a word")).collect();
                let keys = bodies.iter().map(|b| key_of(&random, Kind::Word, b.as_bytes())).collect();
                let index = Index::of(keys, number, random);
                let longest = index.starts.windows(2).map(|w| w[1].saturating_sub(w[0])).max();
                assert!(longest.is_some_and(|n| n <= 16), "{number:x}: {longest:?}");
                for (i, body) in bodies.iter().enumerate() {
                    assert_eq!(index.term(&holder, Kind::Word, body), Some(i));
                }
            }
        }
    }
}
