//! Property tests (tear-pbt): on arbitrary bytes in every field, [`extract`] never panics, gives
//! one finite value per name, and gives the same bits twice. A failure prints a
//! `PBT_REPLAY=tpbt2_...` line that replays it.

use tear_pbt::prelude::*;
use tear_pbt::property;

use super::{Candidate, Context, MAX_NAME, MAX_PATH, MAX_PREFIX, MAX_SURROUNDING, MAX_VALUE, NAMES, extract};

/// The value and the four context fields.
type Five<T> = (T, T, T, T, T);

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Arbitrary bytes, often past the caps, in the value and every context field.
#[test]
fn any_bytes_give_finite_named_values_the_same_twice() {
    let field = |cap: usize| gens::bytes_len(0..=cap + 64);
    property(
        (field(MAX_VALUE), field(MAX_NAME), field(MAX_PREFIX), field(MAX_PATH), field(MAX_SURROUNDING)),
        |cx, (value, name, prefix, path, surrounding): Five<Vec<u8>>| {
            let ctx = Context::new().name(&name).prefix(&prefix).path(&path).surrounding(&surrounding);
            let x = extract(&value, &ctx);
            prop_assert_eq!(x.values().len(), NAMES.len());
            prop_assert_eq!(x.names().len(), x.values().len());
            for (n, v) in x.iter() {
                prop_assert!(v.is_finite(), "{n} = {v}");
                prop_assert!(v >= 0.0, "{n} = {v}: every feature is a count, a ratio, an entropy or a flag");
            }
            for n in NAMES.iter().filter(|n| n.contains("ratio") || n.ends_with("share")) {
                let v = x.get(n).unwrap_or(f64::NAN);
                prop_assert!(v <= 1.0, "{n} = {v}");
            }
            prop_assert_eq!(bits(extract(&value, &ctx).values()), bits(x.values()));
            prop_assert_eq!(bits(Candidate::new(&value, &ctx).features().values()), bits(x.values()), "a candidate reads the same");
            if value.len() > MAX_VALUE {
                cx.collect("cut at the cap");
            }
            if std::str::from_utf8(&value).is_err() {
                cx.collect("invalid UTF-8");
            }
        },
    )
    .check();
}

/// Pieces that reach the word, file, prefix and format rules, which random bytes almost never do.
const PIECES: &[&[u8]] = &[
    b"password",
    b"api",
    b"Key",
    b"_",
    b"-",
    b".",
    b"/",
    b"\\",
    b"=",
    b"=>",
    b":",
    b" ",
    b"\"",
    b"'",
    b"Bearer ",
    b"eyJ",
    b"-----BEGIN ",
    b"PRIVATE",
    b"-----",
    b"AKIA",
    b"ghp_",
    b".env",
    b"tests",
    b".lock",
    b"id_rsa",
    b".pub",
    b".npmrc",
    b".aws",
    b"credentials",
    b"Test",
    b"SECRET",
    b"token",
    b"priv",
    b"2",
    b"sk-",
    b"e30",
    b"0123",
    b"abcdef",
    b"XYZ",
    b"\xff",
    b"\xc3",
    b"\x00",
    b"\t\n",
    b"\xe2\x82",
];

fn assemble(picks: &[u64]) -> Vec<u8> {
    picks.iter().flat_map(|i| PIECES[usize::try_from(*i).unwrap_or(0) % PIECES.len()].iter().copied()).collect()
}

#[test]
fn assembled_pieces_give_finite_values_the_same_twice() {
    let field = || gens::vec(gens::u64_range(0..=u64::MAX), 0..=24);
    property((field(), field(), field(), field(), field()), |cx, (v, n, p, f, s): Five<Vec<u64>>| {
        let (value, name, prefix, path, surrounding) = (assemble(&v), assemble(&n), assemble(&p), assemble(&f), assemble(&s));
        let ctx = Context::new().name(&name).prefix(&prefix).path(&path).surrounding(&surrounding);
        let x = extract(&value, &ctx);
        prop_assert_eq!(x.values().len(), NAMES.len());
        for (n, v) in x.iter() {
            prop_assert!(v.is_finite() && v >= 0.0, "{n} = {v}");
        }
        prop_assert_eq!(bits(extract(&value, &ctx).values()), bits(x.values()));
        for flag in ["name_secret_word", "prefix_assignment", "format_pem", "format_jwt", "file_env", "file_test_path", "provider_prefix"] {
            if x.get(flag) == Some(1.0) {
                cx.collect(flag);
            }
        }
    })
    .check();
}

/// Bytes past the cap change nothing but `len_truncated` and `utf8_valid` (a cut may now fall inside
/// a character).
#[test]
fn bytes_past_the_cap_are_not_read() {
    property((gens::bytes_len(MAX_VALUE..=MAX_VALUE), gens::bytes_len(1..=64)), |_cx, (value, more): (Vec<u8>, Vec<u8>)| {
        let mut longer = value.clone();
        longer.extend(&more);
        let (a, b) = (extract(&value, &Context::new()), extract(&longer, &Context::new()));
        prop_assert_eq!(a.get("len_truncated"), Some(0.0));
        prop_assert_eq!(b.get("len_truncated"), Some(1.0));
        for ((n, x), (_, y)) in a.iter().zip(b.iter()) {
            if n != "len_truncated" && n != "utf8_valid" {
                prop_assert_eq!(x.to_bits(), y.to_bits(), "{n}");
            }
        }
    })
    .check();
}
