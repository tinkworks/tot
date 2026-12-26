//! What [`extract`] must give, worked out the plain way: each feature reads the value on its own, and
//! each word is looked for in each list. [`extract`] reads the value once and looks a word up once;
//! the properties here say that it gives the same bits.

use tear_pbt::prelude::*;
use tear_pbt::property;

use super::*;

/// Every feature that [`extract`] reads from its shared counts or the word table.
fn plain(value: &[u8], ctx: &Context<'_>) -> Vec<(&'static str, f64)> {
    let v = head(value, MAX_VALUE);
    let count = |of: &dyn Fn(u8) -> bool| v.iter().filter(|b| of(**b)).count();
    let mut out = Vec::new();
    for (counted, share, of) in [
        ("count_upper", "ratio_upper", Class::Upper),
        ("count_lower", "ratio_lower", Class::Lower),
        ("count_digit", "ratio_digit", Class::Digit),
        ("count_symbol", "ratio_symbol", Class::Symbol),
        ("count_space", "ratio_space", Class::Space),
        ("count_control", "ratio_control", Class::Control),
        ("count_non_ascii", "ratio_non_ascii", Class::NonAscii),
    ] {
        let n = count(&|b| class(b) == of);
        out.extend([(counted, n as f64), (share, ratio(n, v.len()))]);
    }
    out.push(("utf8_valid", flag(utf8_valid(v, value.len() > MAX_VALUE))));
    out.push(("vowel_ratio", ratio(count(&|b| VOWELS.contains(&b)), count(&|b| b.is_ascii_alphabetic()))));

    let bytes: Vec<u8> = v.to_vec();
    let hex: Vec<u8> = v.iter().filter(|b| b.is_ascii_hexdigit()).map(u8::to_ascii_lowercase).collect();
    let base64: Vec<u8> = v.iter().copied().filter(|b| is_base64_any(*b)).collect();
    for (name, share, symbols, size) in [
        ("entropy_bytes", "entropy_bytes_share", bytes, BYTE_SYMBOLS),
        ("entropy_hex", "entropy_hex_share", hex, HEX_SYMBOLS),
        ("entropy_base64", "entropy_base64_share", base64, BASE64_SYMBOLS),
    ] {
        let (h, of_most) = plain_entropy(&symbols, size);
        out.extend([(name, h), (share, of_most)]);
    }

    let pairs: Vec<&[u8]> = v.windows(2).collect();
    let share = |of: &dyn Fn(u8, u8) -> bool| ratio(pairs.iter().filter(|w| of(w[0], w[1])).count(), pairs.len());
    out.push(("bigram_distinct_ratio", ratio(pairs.iter().collect::<std::collections::BTreeSet<_>>().len(), pairs.len())));
    out.push(("bigram_repeat_ratio", share(&|x, y| x == y)));
    let next_to = |x: u8, y: u8| x.is_ascii_alphanumeric() && y.is_ascii_alphanumeric() && x.abs_diff(y) == 1;
    out.push(("bigram_sequential_ratio", share(&next_to)));
    out.push(("bigram_class_change_ratio", share(&|x, y| class(x) != class(y))));

    let (secret, key, benign) = say(head(ctx.name, MAX_NAME));
    out.extend([("name_secret_word", flag(secret)), ("name_key_word", flag(key)), ("name_benign_word", flag(benign))]);
    out.push(("prefix_secret_word", flag(say(tail(ctx.prefix, MAX_PREFIX)).0)));
    out.push(("surrounding_secret_word", flag(say(head(ctx.surrounding, MAX_SURROUNDING)).0)));
    out.push(("file_test_path", flag(words_of(tail(ctx.path, MAX_PATH)).iter().any(|w| in_list(TEST_WORDS, w)))));

    out.push(("format_hex", flag(!v.is_empty() && v.iter().all(u8::is_ascii_hexdigit))));
    out.push(("format_base64", flag(plain_base64(v, BASE64_EXTRA))));
    out.push(("format_base64url", flag(plain_base64(v, BASE64URL_EXTRA))));
    let pem = pem_label(v);
    out.push(("format_pem", flag(pem.is_some())));
    out.push(("format_pem_private", flag(pem.is_some_and(|label| find(label, PEM_PRIVATE).is_some()))));

    let bare = v.strip_prefix(b"+").or_else(|| v.strip_prefix(b"-")).unwrap_or(v);
    let wordlike: Vec<usize> = letters_of(bare).into_iter().filter(|w| reads_as_word(w)).map(<[u8]>::len).collect();
    let part = bare.split(|b| b"-_./:@+=,".contains(b)).map(<[u8]>::len).max().unwrap_or(0);
    out.push(("value_word_ratio", ratio(wordlike.iter().sum(), bare.len())));
    out.push(("value_word_longest", wordlike.iter().max().copied().unwrap_or(0) as f64));
    out.push(("value_part_longest_ratio", ratio(part, bare.len())));
    let read = &bare[..bare.len().min(MAX_TOKENIZED)];
    let runs: Vec<&[u8]> = read.split(|b| !b.is_ascii_alphabetic()).flat_map(|r| r.chunks(MAX_LETTER_RUN)).collect();
    let tokens = runs.iter().map(|r| plain_tokens(r)).sum();
    out.push(("value_letters_per_token", ratio(runs.concat().len(), tokens)));
    out.push(("value_separator_ratio", ratio(bare.iter().filter(|b| b"-_./:".contains(b)).count(), bare.len())));
    out
}

/// The words of `text` with every digit a cut.
fn letters_of(text: &[u8]) -> Vec<&[u8]> {
    text.split(u8::is_ascii_digit).flat_map(words_of).collect()
}

fn reads_as_word(w: &[u8]) -> bool {
    let vowel = |b: &u8| b"aeiouy".contains(&b.to_ascii_lowercase());
    w.len() >= 3 && w.iter().any(vowel) && !w.windows(5).any(|five| !five.iter().any(vowel))
}

/// How many tokens `run` makes: for each token of the list in turn, every two neighbors that are it
/// become one. A token made later may be the end of an earlier one's text, so until nothing changes.
fn plain_tokens(run: &[u8]) -> usize {
    let mut tokens: Vec<Vec<u8>> = run.iter().map(|b| vec![*b]).collect();
    'again: loop {
        for token in letters::LIST.lines() {
            if let Some(i) = tokens.windows(2).position(|two| two.concat() == token.as_bytes()) {
                tokens.splice(i..i + 2, [token.as_bytes().to_vec()]);
                continue 'again;
            }
        }
        return tokens.len();
    }
}

fn plain_entropy(symbols: &[u8], size: usize) -> (f64, f64) {
    if symbols.is_empty() {
        return (0.0, 0.0);
    }
    let mut counts = [0usize; 256];
    for s in symbols {
        counts[usize::from(*s)] += 1;
    }
    let mut nats = 0.0;
    for c in counts.into_iter().filter(|c| *c > 0) {
        let p = c as f64 / symbols.len() as f64;
        nats -= p * ln(p);
    }
    let nats = nats.max(0.0);
    let most = ln(symbols.len().min(size) as f64);
    (nats / std::f64::consts::LN_2, if most > 0.0 { (nats / most).min(1.0) } else { 0.0 })
}

fn plain_base64(v: &[u8], extra: &[u8]) -> bool {
    let body = trim_end(v, |b| b == b'=');
    let pad = v.len() - body.len();
    !body.is_empty()
        && pad <= BASE64_MAX_PAD
        && body.iter().all(|b| b.is_ascii_alphanumeric() || extra.contains(b))
        && if pad > 0 { v.len().is_multiple_of(4) } else { body.len() % 4 != 1 }
}

/// The words of `text`: a cut at every byte that is no letter or digit, and at case changes.
fn words_of(text: &[u8]) -> Vec<&[u8]> {
    let mut words = Vec::new();
    let mut start = 0;
    for i in 0..=text.len() {
        let at = |j: usize| text.get(j).copied().unwrap_or(0);
        let before = i.checked_sub(1).map_or(0, at);
        let new_case = at(i).is_ascii_uppercase()
            && (!before.is_ascii_uppercase() || at(i + 1).is_ascii_lowercase())
            && before.is_ascii_alphanumeric();
        if !at(i).is_ascii_alphanumeric() || new_case {
            if i > start {
                words.push(&text[start..i]);
            }
            start = if new_case { i } else { i + 1 };
        }
    }
    words
}

/// Whether the words of `text` say secret, key and benign.
fn say(text: &[u8]) -> (bool, bool, bool) {
    let starts = |w: &[u8]| in_list(SECRET_QUALIFIERS, w) || in_list(SECRET_WORDS, w);
    let split = |w: &[u8], rest: &dyn Fn(&[u8]) -> bool| (1..w.len()).any(|i| starts(&w[..i]) && rest(&w[i..]));
    let is_secret = |w: &[u8]| in_list(SECRET_WORDS, w) || split(w, &|r| in_list(SECRET_WORDS, r) || in_list(KEY_WORDS, r));
    let is_key = |w: &[u8]| in_list(KEY_WORDS, w) || split(w, &|r| in_list(KEY_WORDS, r));

    let words = words_of(text);
    let (mut secret, mut key, mut benign) = (false, false, false);
    for (i, word) in words.iter().enumerate().filter(|(_, w)| w.len() <= MAX_WORD) {
        let prev = i.checked_sub(1).map_or(&[][..], |j| words[j]);
        let next = words.get(i + 1).copied().unwrap_or_default();
        let bare = bare_word(word);
        let joined = [prev, bare].concat();
        let setting = in_list(NOT_SECRET_BEFORE, bare_word(prev)) || in_list(NOT_SECRET_AFTER, bare_word(next));
        secret |= !setting && (is_secret(word) || is_secret(bare) || (joined.len() <= MAX_WORD && is_secret(&joined)));
        key |= is_key(word) || is_key(bare);
        benign |= in_list(BENIGN_WORDS, word) || in_list(BENIGN_WORDS, bare);
    }
    (secret, key, benign)
}

/// A text of words from the lists, whole or cut short, in some case, run together or apart.
fn text(picks: &[u64]) -> Vec<u8> {
    let lists = [SECRET_WORDS, SECRET_QUALIFIERS, KEY_WORDS, BENIGN_WORDS, NOT_SECRET_BEFORE, NOT_SECRET_AFTER, TEST_WORDS];
    let words: Vec<&str> = lists.concat();
    let between: [&[u8]; 8] = [b"", b"", b"", b"_", b" ", b"2", b"+/", b"\xc3\xa9"];
    let mut out = Vec::new();
    for pick in picks {
        let part = |shift: u32, of: usize| usize::try_from(pick >> shift & 0xffff).unwrap_or(0) % of;
        let word = words[part(0, words.len())];
        // One word in eight loses its last letter.
        let word = if part(16, 8) == 0 { &word[..word.len() - 1] } else { word };
        match part(24, 4) {
            0 => out.extend(word.to_ascii_uppercase().bytes()),
            1 => {
                out.extend(word.bytes().take(1).map(|b| b.to_ascii_uppercase()));
                out.extend(word.bytes().skip(1));
            }
            _ => out.extend(word.bytes()),
        }
        out.extend(between[part(32, between.len())]);
    }
    out
}

fn same(value: &[u8], ctx: &Context<'_>) -> Result<(), String> {
    let got = extract(value, ctx);
    for (name, want) in plain(value, ctx) {
        let got = got.get(name).ok_or(name)?;
        if got.to_bits() != want.to_bits() {
            return Err(format!("{name} is {got}, not {want}, for {:?} in {ctx:?}", value.escape_ascii().to_string()));
        }
    }
    Ok(())
}

#[test]
fn any_bytes_give_what_the_plain_way_does() {
    property((gens::bytes_len(0..=300), gens::bytes_len(0..=80)), |_cx, (value, around): (Vec<u8>, Vec<u8>)| {
        let ctx = Context::new().name(&around).prefix(&around).path(&around).surrounding(&around);
        prop_assert_eq!(same(&value, &ctx), Ok(()));
    })
    .check();
}

#[test]
fn words_of_the_lists_give_what_the_plain_way_does() {
    let picks = || gens::vec(gens::u64_range(0..=u64::MAX), 0..=6);
    property((picks(), picks()), |cx, (value, around): (Vec<u64>, Vec<u64>)| {
        let around = text(&around);
        let ctx = Context::new().name(&around).prefix(&around).path(&around).surrounding(&around);
        prop_assert_eq!(same(&text(&value), &ctx), Ok(()));
        let (secret, key, benign) = say(&around);
        for (said, label) in [(secret, "secret"), (key, "key"), (benign, "benign")] {
            if said {
                cx.collect(label);
            }
        }
    })
    .check();
}

/// Values made of one alphabet, with the padding and the dashes that the formats look for.
#[test]
fn shaped_values_give_what_the_plain_way_does() {
    let pieces: &[&[u8]] = &[b"a", b"F", b"09", b"+/", b"-_", b"=", b"==", b"-----", b"-----BEGIN ", b"PRIVATE", b" ", b"\xe2\x82"];
    property(gens::vec(gens::u64_range(0..=u64::MAX), 0..=12), |_cx, picks: Vec<u64>| {
        let value: Vec<u8> = picks.iter().flat_map(|i| pieces[usize::try_from(*i % pieces.len() as u64).unwrap_or(0)]).copied().collect();
        prop_assert_eq!(same(&value, &Context::new()), Ok(()));
    })
    .check();
}

/// A value cut at the cap, where the counts are largest.
#[test]
fn a_long_value_gives_what_the_plain_way_does() {
    for piece in ["a", "0123456789abcdef", "Ab1-_+/ ", "h\u{e9}llo", "\u{20ac}"] {
        let value = piece.repeat(MAX_VALUE / piece.len() + 2);
        assert_eq!(same(value.as_bytes(), &Context::new()), Ok(()), "{piece}");
    }
}

/// Letters in the order that tokens have them, and any others.
#[test]
fn letters_give_the_tokens_that_the_plain_way_does() {
    let list: Vec<&str> = letters::LIST.lines().collect();
    assert_eq!(list.len(), letters::TOKENS);
    property(gens::vec(gens::u64_range(0..=u64::MAX), 0..=8), |cx, picks: Vec<u64>| {
        let mut value = Vec::new();
        for pick in picks {
            let token = list[usize::try_from(pick >> 8).unwrap_or(0) % list.len()].as_bytes();
            match pick & 7 {
                0 => value.extend(token.iter().rev()),
                1 => value.push(b'_'),
                2 => value.extend(token.to_ascii_uppercase()),
                _ => value.extend(token),
            }
        }
        prop_assert_eq!(same(&value, &Context::new()), Ok(()));
        if value.split(|b| *b == b'_').any(|run| run.len() > MAX_LETTER_RUN) {
            cx.collect("a run that is cut");
        }
    })
    .check();
}
