//! A model's id: the SHA-256 of its canonical form, as datasets are identified
//! (docs/datasets.md). Two files that differ only in whitespace, key order or how a number is
//! spelled have the same id; any change to a value changes it.

use std::fmt;

use ring::digest;

use crate::error::LoadError;
use crate::file::{Body, File, Node, Side};

/// Prefix of an id: `sha256:` and 64 lowercase hex digits.
pub const ID_PREFIX: &str = "sha256:";
/// Domain tag hashed before the canonical form, so a model id can't collide with a hash of the
/// same bytes made for another purpose (a dataset's is `tot-dataset-v1`).
pub const DOMAIN: &str = "tot-model-v1";

/// A model id, `sha256:<64 lowercase hex>`. Parsing checks the syntax, so a value is always well
/// formed; a recorded pin is one of these.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModelId(String);

impl ModelId {
    /// Parses a recorded id. Refuses anything but `sha256:` and 64 lowercase hex digits.
    pub fn parse(s: &str) -> Result<ModelId, LoadError> {
        let hex = s.strip_prefix(ID_PREFIX).filter(|h| h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
        match hex {
            Some(_) => Ok(ModelId(s.to_owned())),
            None => Err(LoadError::BadId(s.chars().take(80).collect())),
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// The canonical form of a parsed file (docs/model-format.md): compact JSON with no whitespace,
/// fields in the order of the specification, absent optional fields and an empty `meta` left out,
/// `meta` keys sorted, every number as [`number`] spells it, strings as [`string`] escapes them,
/// and a final `\n`. Written here rather than by `serde_json`, so a dependency update can't move
/// an id.
pub(crate) fn canonical(file: &File) -> Vec<u8> {
    let mut w = String::new();
    w.push_str("{\"format\":");
    w.push_str(&file.format.to_string());
    w.push_str(",\"features\":");
    w.push_str(&file.features.to_string());
    w.push_str(",\"input_precision\":");
    string(&mut w, file.input_precision.as_str());
    if let Some(names) = &file.feature_names {
        w.push_str(",\"feature_names\":[");
        for (i, name) in names.iter().enumerate() {
            if i > 0 {
                w.push(',');
            }
            string(&mut w, name);
        }
        w.push(']');
    }
    w.push_str(",\"margin_threshold\":");
    number(&mut w, file.margin_threshold);
    if !file.meta.is_empty() {
        w.push_str(",\"meta\":{");
        for (i, (key, value)) in file.meta.iter().enumerate() {
            if i > 0 {
                w.push(',');
            }
            string(&mut w, key);
            w.push(':');
            string(&mut w, value);
        }
        w.push('}');
    }
    if let Some(text) = &file.text {
        w.push_str(",\"text\":{\"idf\":[");
        for (i, idf) in text.idf.iter().enumerate() {
            if i > 0 {
                w.push(',');
            }
            number(&mut w, *idf);
        }
        w.push_str("]}");
    }
    w.push_str(",\"model\":");
    match &file.model {
        Body::Linear(linear) => {
            w.push_str("{\"linear\":{\"bias\":");
            number(&mut w, linear.bias);
            w.push_str(",\"weights\":[");
            for (i, weight) in linear.weights.iter().enumerate() {
                if i > 0 {
                    w.push(',');
                }
                number(&mut w, *weight);
            }
            w.push_str("]}}");
        }
        Body::Trees(trees) => {
            w.push_str("{\"trees\":{\"base_score\":");
            number(&mut w, trees.base_score);
            w.push_str(",\"trees\":[");
            for (t, tree) in trees.trees.iter().enumerate() {
                if t > 0 {
                    w.push(',');
                }
                w.push_str("{\"nodes\":[");
                for (i, node) in tree.nodes.iter().enumerate() {
                    if i > 0 {
                        w.push(',');
                    }
                    node_json(&mut w, node);
                }
                w.push_str("]}");
            }
            w.push_str("]}}");
        }
    }
    w.push_str("}\n");
    w.into_bytes()
}

fn node_json(w: &mut String, node: &Node) {
    match node {
        Node::Leaf(value) => {
            w.push_str("{\"leaf\":");
            number(w, *value);
            w.push('}');
        }
        Node::Split(s) => {
            w.push_str("{\"split\":{\"feature\":");
            w.push_str(&s.feature.to_string());
            w.push_str(",\"threshold\":");
            number(w, s.threshold);
            w.push_str(",\"left\":");
            w.push_str(&s.left.to_string());
            w.push_str(",\"right\":");
            w.push_str(&s.right.to_string());
            w.push_str(match s.missing {
                Side::Left => ",\"missing\":\"left\"}}",
                Side::Right => ",\"missing\":\"right\"}}",
            });
        }
    }
}

/// A number in the canonical form: its exact decimal value, which every `f64` has and no
/// rounding rule can change, in scientific notation with no trailing zeros. One nonzero digit,
/// then `.` and the rest if there are more, then `e` and the exponent with `-` only when negative:
/// `1e0`, `-2.5e-7`, `1.000000000000000055511151231257827021181583404541015625e-1` (0.1), `0e0`,
/// `-0e0`. The loader accepts only finite numbers, so there is no NaN or infinity to spell.
pub(crate) fn number(w: &mut String, v: f64) {
    let text = format!("{v:.prec$e}", prec = exact_precision(v));
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let mantissa = if mantissa.contains('.') { mantissa.trim_end_matches('0').trim_end_matches('.') } else { mantissa };
    w.push_str(mantissa);
    w.push('e');
    w.push_str(exponent);
}

/// Digits after the point that are enough to print `v` exactly (`{:.N$e}` then pads with zeros,
/// which [`number`] trims). `v` is `m * 2^e` with `m < 2^53`: for `e >= 0` it is an integer of at
/// most 16 + 0.302 e digits; for `e < 0` it is `m * 5^-e / 10^-e`, at most 16 + 0.699 (-e)
/// digits. One more digit of slack covers the rounding of those bounds.
fn exact_precision(v: f64) -> usize {
    let bits = v.to_bits();
    let biased = i64::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
    // Subnormals share the smallest exponent; normals carry the implicit bit (it can't change e).
    let e = if biased == 0 { -1074 } else { biased.saturating_sub(1075) };
    let digits = if e >= 0 { e.saturating_mul(30_103) / 100_000 } else { e.saturating_neg().saturating_mul(69_898) / 100_000 };
    usize::try_from(digits.saturating_add(17)).unwrap_or(800)
}

/// A string in the canonical form: `"` and `\` escaped with a backslash, U+0000 to U+001F as
/// `\u00xx` (lowercase hex), everything else as its UTF-8.
pub(crate) fn string(w: &mut String, s: &str) {
    w.push('"');
    for c in s.chars() {
        match c {
            '"' => w.push_str("\\\""),
            '\\' => w.push_str("\\\\"),
            c if u32::from(c) < 0x20 => w.push_str(&format!("\\u{:04x}", u32::from(c))),
            c => w.push(c),
        }
    }
    w.push('"');
}

/// The id of a canonical form: `sha256:` and the hex SHA-256 of [`DOMAIN`], `\n` and the
/// canonical form. The canonical form is one line, so where the tag ends is unambiguous.
pub(crate) fn of_canonical(canonical: &[u8]) -> ModelId {
    let mut ctx = digest::Context::new(&digest::SHA256);
    ctx.update(DOMAIN.as_bytes());
    ctx.update(b"\n");
    ctx.update(canonical);
    let mut id = String::with_capacity(ID_PREFIX.len().saturating_add(64));
    id.push_str(ID_PREFIX);
    for b in ctx.finish().as_ref() {
        id.push(char::from_digit(u32::from(b >> 4), 16).unwrap_or('0'));
        id.push(char::from_digit(u32::from(b & 15), 16).unwrap_or('0'));
    }
    ModelId(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_parse_strictly() {
        let good = format!("sha256:{}", "0123456789abcdef".repeat(4));
        assert_eq!(ModelId::parse(&good).map(|id| id.to_string()), Ok(good.clone()));
        for bad in [
            String::new(),
            "sha256:".to_owned(),
            good.to_uppercase(),
            good.replace("sha256:", "sha512:"),
            good.replace("sha256:", ""),
            format!("{good}0"),
            good[..good.len() - 1].to_owned(),
            good.replace('a', "g"),
            format!(" {good}"),
        ] {
            assert!(matches!(ModelId::parse(&bad), Err(LoadError::BadId(_))), "{bad:?}");
        }
    }

    /// The tag is hashed: the same bytes without it are another digest, and one id is pinned so
    /// the scheme can't change unnoticed.
    #[test]
    fn the_hash_is_domain_separated_and_pinned() {
        let bare = digest::digest(&digest::SHA256, b"x\n");
        let bare: String = bare.as_ref().iter().map(|b| format!("{b:02x}")).collect();
        let tagged = of_canonical(b"x\n");
        assert_ne!(tagged.as_str().strip_prefix(ID_PREFIX), Some(bare.as_str()));
        // printf 'tot-model-v1\nx\n' | shasum -a 256
        assert_eq!(tagged.as_str(), "sha256:c9a7bde900eccc297a1f2a65ee6e79e4ab11c33e25f6aef3bfc17bf4fd7900bf");
    }

    /// How the canonical form spells numbers and strings (docs/model-format.md). Each number
    /// reads back to the same bits; tests/golden/convert.py spells them the same way (the golden
    /// tests check it on thousands of values).
    #[test]
    fn numbers_and_strings_are_spelled_as_documented() {
        let cases: [(f64, &str); 12] = [
            (0.0, "0e0"),
            (-0.0, "-0e0"),
            (1.0, "1e0"),
            (0.5, "5e-1"),
            (0.1, "1.000000000000000055511151231257827021181583404541015625e-1"),
            (12345.75, "1.234575e4"),
            (1e15, "1e15"),
            (1e16, "1e16"),
            (-2.5, "-2.5e0"),
            (1e23, "9.9999999999999991611392e22"),
            // Exactly between two 17-digit spellings: shortest-digit printers break the tie
            // differently (Rust's `{:e}` writes ...563, Python's repr ...562). The exact value has
            // no tie.
            (1.014_808_654_785_156_2, "1.01480865478515625e0"),
            (-f64::from_bits(0x3fe3_3333_3333_3334), "-6.00000000000000088817841970012523233890533447265625e-1"),
        ];
        for (v, want) in cases {
            let mut w = String::new();
            number(&mut w, v);
            assert_eq!(w, want, "{v:?}");
            let back: f64 = serde_json::from_str(want).expect("reads back");
            assert_eq!(back.to_bits(), v.to_bits(), "{want}");
        }
        // The longest spellings: the smallest subnormal has 751 significant digits, f64::MAX 309.
        for (v, digits, exponent) in
            [(f64::from_bits(1), 751, "e-324"), (f64::MAX, 309, "e308"), (f64::from(f32::MIN_POSITIVE), 89, "e-38")]
        {
            let mut w = String::new();
            number(&mut w, v);
            assert!(w.ends_with(exponent), "{w}");
            assert_eq!(w.bytes().filter(u8::is_ascii_digit).count(), digits + exponent.trim_start_matches(['e', '-']).len(), "{w}");
            assert_eq!(serde_json::from_str::<f64>(&w).map(f64::to_bits).ok(), Some(v.to_bits()));
        }
        let mut w = String::new();
        string(&mut w, "a\"b\\c\n\u{1f}\u{7f}é");
        assert_eq!(w, "\"a\\\"b\\\\c\\u000a\\u001f\u{7f}é\"");
        assert_eq!(serde_json::from_str::<String>(&w).ok().as_deref(), Some("a\"b\\c\n\u{1f}\u{7f}é"));
    }
}
