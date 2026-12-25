//! Property tests (tear-pbt) of the tokenizer and the vector: on arbitrary bytes and on texts
//! assembled from pieces that reach every rule, [`terms`] never panics and refuses only text that is
//! not UTF-8, every term it gives is one [`fits`] accepts in a vocabulary, and the vector is finite,
//! non-negative, of norm 1 or all zeros, the bits that the counted terms give, and the same twice. A failure prints a
//! `PBT_REPLAY=tpbt2_...` line that replays it.

#![expect(clippy::arithmetic_side_effects, reason = "test arithmetic on small constants")]

use tear_pbt::prelude::*;
use tear_pbt::property;

use super::tests::model_of;
use super::{MAX_TEXT, Terms, TextModel, Version, bad_term, terms, terms_of};
use crate::EvalError;
use crate::math::ln;

/// Pieces that reach the normalization, word, URL, host, fence and n-gram rules.
const PIECES: &[&str] = &[
    "Free",
    "money",
    " ",
    "\n",
    "\r\n",
    "\t",
    "\u{a0}",
    "\u{3000}",
    "\u{200b}",
    "\u{ad}",
    "\u{0}",
    "\u{85}",
    "https://",
    "http://",
    "www.",
    "User@",
    "Example.COM",
    ":8080",
    "/path?q=1#f",
    ".",
    "[link](",
    ")",
    "<",
    "`",
    "```",
    "~~~",
    "   ",
    "été",
    "ＦＲＥＥ",
    "€",
    "_",
    "-",
    "'",
    "@",
    "1234",
    "alongerwordthanakey",
    "\u{1f600}\u{1f600}\u{1f600}\u{1f600}\u{1f600}",
];

/// Pieces that version 2's Unicode step changes, alone or with those beside them.
const UNICODE_PIECES: &[&str] = &[
    "E",
    "\u{301}",
    "\u{308}",
    "\u{345}",
    "\u{323}",
    "É",
    "ᾳ",
    "ΰ",
    "Σς",
    "İı",
    "ß",
    "ŉ",
    "ﬁ",
    "ﷺ",
    "\u{a8}",
    "．",
    "／",
    "ｈｔｔｐ：",
    "ガ",
    "\u{ff76}\u{ff9e}",
    "\u{1100}",
    "\u{1161}",
    "\u{11a8}",
    "Ꭰꭰ",
    "\u{378}",
];

fn pick(pieces: &[&str], picks: &[u64]) -> String {
    picks.iter().map(|i| pieces[usize::try_from(*i).unwrap_or(0) % pieces.len()]).collect()
}

fn assemble(picks: &[u64]) -> String {
    pick(PIECES, picks)
}

/// A model whose vocabulary is every term of all the pieces together, so assembled texts match it.
fn piece_model() -> TextModel {
    model_over(Version::V1, PIECES)
}

fn model_over(version: Version, pieces: &[&str]) -> TextModel {
    let all: String = pieces.concat();
    let all = format!("{all} {}", pieces.join(" "));
    let found = terms_of(version, all.as_bytes()).expect("utf-8");
    let names: Vec<&str> = found.counts().keys().map(String::as_str).collect();
    let idf: Vec<f64> = (0..names.len()).map(|i| 1.0 + f64::from(u32::try_from(i % 7).unwrap_or(0)) / 3.0).collect();
    let weights: Vec<f64> = (0..names.len()).map(|i| f64::from(u32::try_from(i % 5).unwrap_or(0)) - 2.0).collect();
    model_of(version, &names, &idf, &weights)
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The vector worked out from the counted terms, each looked for by its name: what
/// [`TextModel::extract`], which never spells a term out, must give.
fn plain(m: &TextModel, found: &Terms) -> Vec<f64> {
    let idf = m.model().idf().expect("a text model");
    let mut x: Vec<f64> = (0..m.model().features())
        .map(|i| found.counts().get(m.model().feature_name(i).expect("named")).map_or(0.0, |tf| (1.0 + ln(f64::from(*tf))) * idf[i]))
        .collect();
    let mut squares = 0.0;
    for v in x.iter().filter(|v| **v > 0.0) {
        squares += v * v;
    }
    let norm = f64::sqrt(squares);
    for v in x.iter_mut().filter(|v| **v > 0.0) {
        *v /= norm;
    }
    x
}

/// Checks one text against the model: the vector's invariants and that every term is valid.
fn check(m: &TextModel, text: &[u8]) -> Result<bool, String> {
    let found = match terms_of(m.version(), text) {
        Ok(t) if text.len() <= MAX_TEXT && std::str::from_utf8(text).is_err() => {
            return Err(format!("read a text that is not UTF-8 as {:?}", t.counts().keys().take(3).collect::<Vec<_>>()));
        }
        Ok(t) => t,
        Err(EvalError::NotUtf8 { .. }) => {
            if text.len() <= MAX_TEXT && std::str::from_utf8(text).is_ok() {
                return Err("refused a text that is UTF-8".to_owned());
            }
            return Ok(false);
        }
        Err(e) => return Err(format!("unexpected error {e}")),
    };
    for (t, c) in found.counts() {
        if let Some(reason) = bad_term(m.version(), t) {
            return Err(format!("the tokenizer made {t:?}, which fits refuses: {reason}"));
        }
        if *c == 0 {
            return Err(format!("{t:?} counted 0 times"));
        }
    }
    let x = m.extract(text).map_err(|e| e.to_string())?;
    let mut squares = 0.0;
    for v in x.values() {
        if !(v.is_finite() && *v >= 0.0 && *v <= 1.0) {
            return Err(format!("value {v}"));
        }
        squares += v * v;
    }
    if x.matched() == 0 {
        if squares != 0.0 {
            return Err("no match but a nonzero vector".to_owned());
        }
    } else if (squares - 1.0).abs() > 1e-12 {
        return Err(format!("norm squared {squares}"));
    }
    if bits(&plain(m, &found)) != bits(x.values()) {
        return Err("not what the counted terms give".to_owned());
    }
    if bits(m.extract(text).map_err(|e| e.to_string())?.values()) != bits(x.values()) {
        return Err("not the same bits twice".to_owned());
    }
    Ok(x.matched() > 0)
}

#[test]
fn any_bytes_are_read_or_refused_and_give_valid_terms() {
    let m = piece_model();
    property(gens::bytes_len(0..=256), |cx, text: Vec<u8>| {
        let matched = check(&m, &text);
        prop_assert!(matched.is_ok(), "{:?}", matched);
        if std::str::from_utf8(&text).is_ok() {
            cx.collect("utf-8");
        }
    })
    .check();
}

#[test]
fn assembled_texts_give_valid_terms_and_unit_vectors() {
    let m = piece_model();
    property(gens::vec(gens::u64_range(0..=u64::MAX), 0..=40), |cx, picks: Vec<u64>| {
        let text = assemble(&picks);
        let matched = check(&m, text.as_bytes());
        prop_assert!(matched.is_ok(), "{text:?}: {:?}", matched);
        if matched == Ok(true) {
            cx.collect("matched");
        }
        let t = terms(text.as_bytes()).expect("utf-8");
        for kind in ["h:", "m:url", "m:code_fence"] {
            if t.counts().keys().any(|k| k.starts_with(kind)) {
                cx.collect(kind);
            }
        }
    })
    .check();
}

/// The same for version 2, on pieces that compose, reorder, expand and fold across their edges.
#[test]
fn unicode_texts_give_valid_version_2_terms_and_unit_vectors() {
    let pieces = [PIECES, UNICODE_PIECES].concat();
    let m = model_over(Version::V2, &pieces);
    property(gens::vec(gens::u64_range(0..=u64::MAX), 0..=40), |cx, picks: Vec<u64>| {
        // Half the picks from the Unicode pieces, so that marks meet letters often.
        let text: String = picks.iter().map(|i| pick(if i % 2 == 0 { UNICODE_PIECES } else { &pieces }, &[i / 2])).collect();
        let matched = check(&m, text.as_bytes());
        prop_assert!(matched.is_ok(), "{text:?}: {:?}", matched);
        if matched == Ok(true) {
            cx.collect("matched");
        }
    })
    .check();
}

/// Bytes past the cap change nothing but `truncated`, whatever they are. The cap falls anywhere in
/// an assembled text, inside a character too. Zero-width spaces fill the bytes before it: they count
/// toward the cap and give no term, so a case costs its text's terms and not 16 KB of them.
#[test]
fn bytes_past_the_cap_are_not_read() {
    const FILLER: &str = "\u{200b}";
    let m = piece_model();
    let input = (gens::vec(gens::u64_range(0..=u64::MAX), 0..=40), gens::usize_range(0..=4096), gens::bytes_len(1..=16));
    property(input, |cx, (picks, at, more): (Vec<u64>, usize, Vec<u8>)| {
        let tail = assemble(&picks);
        let at = at % (tail.len() + 1);
        let fill = MAX_TEXT - at;
        let mut text = " ".repeat(fill % FILLER.len());
        text.push_str(&FILLER.repeat(fill / FILLER.len()));
        text.push_str(&tail);
        let cut = (0..=MAX_TEXT).rev().find(|i| text.is_char_boundary(*i)).unwrap_or(0);
        cx.collect(if cut < MAX_TEXT { "cut inside a character" } else { "cut between characters" });
        let head = text.as_bytes()[..cut].to_vec();
        let mut longer = text.as_bytes()[..MAX_TEXT].to_vec();
        longer.extend(&more);
        let (a, b) = (terms(&head).expect("utf-8"), terms(&longer).expect("the part read is utf-8"));
        prop_assert!(b.truncated());
        prop_assert_eq!(a.counts(), b.counts());
        prop_assert_eq!(bits(m.extract(&head).expect("utf-8").values()), bits(m.extract(&longer).expect("utf-8").values()));
    })
    .check();
}
