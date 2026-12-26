//! How few tokens the letters of a value make: words and names are made of the pieces that text is
//! made of, random letters aren't.
//!
//! The pieces are the byte pair merges in `letter_tokens.txt`, learned from Rust's own source and
//! books by `tools/features/gen_letter_tokens.py`. A run of letters starts as one token a letter; the
//! two neighbors that together are the earliest token of the list become one, until no two do.

use super::{MAX_LETTER_RUN, MAX_TOKENIZED};

/// The tokens, one a line, the first merge first.
pub(super) static LIST: &str = include_str!("letter_tokens.txt");

/// How many tokens [`LIST`] has, and the most letters of one.
pub(super) const TOKENS: usize = 2000;
pub(super) const MAX_TOKEN: usize = 10;

/// The place in the list of what is no token: after every token.
const NONE: u16 = u16::MAX;

/// Six bits that tell a letter from every other, in either case, and are never all zero. So up to
/// [`MAX_TOKEN`] letters are a number that no other letters give.
const fn letter(b: u8) -> u64 {
    (b & 0x3f) as u64
}

const LETTER_BITS: u32 = 6;

/// Twice as many as the tokens and some, so that a search ends after a slot or two.
const SLOTS: usize = 1 << SLOT_BITS;
const SLOT_BITS: u32 = 12;

/// The list as a hash table, made at compile time.
struct Table {
    /// The letters of a token, or 0 in an empty slot.
    letters: [u64; SLOTS],
    places: [u16; SLOTS],
}

static TABLE: Table = Table::new();

const fn slot_of(letters: u64) -> usize {
    (letters.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (u64::BITS - SLOT_BITS)) as usize
}

impl Table {
    #[expect(clippy::large_stack_arrays, reason = "runs at compile time, into a static")]
    const fn new() -> Table {
        let mut table = Table { letters: [0; SLOTS], places: [NONE; SLOTS] };
        let text = LIST.as_bytes();
        let (mut i, mut token, mut len, mut place) = (0, 0, 0, 0);
        while i < text.len() {
            if text[i] == b'\n' {
                assert!(len >= 2 && len <= MAX_TOKEN, "a token of a length that fits");
                let mut at = slot_of(token);
                while table.letters[at] != 0 {
                    assert!(table.letters[at] != token, "each token once");
                    at = (at + 1) % SLOTS;
                }
                table.letters[at] = token;
                table.places[at] = place;
                (token, len, place) = (0, 0, place + 1);
            } else {
                assert!(text[i].is_ascii_alphabetic(), "tokens of letters");
                token = token << LETTER_BITS | letter(text[i]);
                len += 1;
            }
            i += 1;
        }
        assert!(len == 0 && place as usize == TOKENS, "a list of `TOKENS` whole lines");
        table
    }

    /// The place in the list of the two tokens as one, or [`NONE`].
    fn place(&self, first: Token, second: Token) -> u16 {
        if first.len + second.len > MAX_TOKEN {
            return NONE;
        }
        let letters = first.then(second).letters;
        let mut at = slot_of(letters);
        // Over half of the slots are empty, so this ends.
        while self.letters[at] != 0 {
            if self.letters[at] == letters {
                return self.places[at];
            }
            at = (at + 1) % SLOTS;
        }
        NONE
    }
}

#[derive(Clone, Copy, Default)]
struct Token {
    letters: u64,
    len: usize,
}

impl Token {
    fn then(self, next: Token) -> Token {
        let bits = LETTER_BITS * u32::try_from(next.len).unwrap_or(0);
        Token { letters: self.letters << bits | next.letters, len: self.len + next.len }
    }
}

/// How many letters are in the part of `v` that is read, its first [`MAX_TOKENIZED`] bytes, and how
/// many tokens they make. A run longer than [`MAX_LETTER_RUN`] is read as runs of that length.
pub(super) fn letters_and_tokens(v: &[u8]) -> (usize, usize) {
    let read = &v[..v.len().min(MAX_TOKENIZED)];
    let runs = read.split(|b| !b.is_ascii_alphabetic()).flat_map(|run| run.chunks(MAX_LETTER_RUN));
    runs.fold((0, 0), |(letters, tokens), run| (letters + run.len(), tokens + tokens_of(run)))
}

/// How many tokens a run of at most [`MAX_LETTER_RUN`] letters makes.
fn tokens_of(run: &[u8]) -> usize {
    let mut tokens = [Token::default(); MAX_LETTER_RUN];
    // The place in the list of each token and the next as one.
    let mut joins = [NONE; MAX_LETTER_RUN];
    let mut count = run.len().min(MAX_LETTER_RUN);
    for (token, b) in tokens.iter_mut().zip(run) {
        *token = Token { letters: letter(*b), len: 1 };
    }
    for i in 1..count {
        joins[i - 1] = TABLE.place(tokens[i - 1], tokens[i]);
    }
    while count > 1 {
        let (at, place) = joins[..count - 1].iter().enumerate().fold((0, NONE), |least, (i, p)| if *p < least.1 { (i, *p) } else { least });
        if place == NONE {
            break;
        }
        tokens[at] = tokens[at].then(tokens[at + 1]);
        tokens.copy_within(at + 2..count, at + 1);
        joins.copy_within(at + 1..count, at);
        count -= 1;
        joins[count - 1] = NONE;
        if at > 0 {
            joins[at - 1] = TABLE.place(tokens[at - 1], tokens[at]);
        }
        if at + 1 < count {
            joins[at] = TABLE.place(tokens[at], tokens[at + 1]);
        }
    }
    count
}
