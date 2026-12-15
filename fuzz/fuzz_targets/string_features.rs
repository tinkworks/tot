//! String features: no input panics, valid UTF-8 or not, and every input gives one finite,
//! non-negative value per name, the same bits twice.
#![no_main]

use libfuzzer_sys::fuzz_target;
use tot_model::features::{Candidate, Context, MAX_NAME, MAX_PATH, MAX_PREFIX, MAX_SURROUNDING, NAMES, extract};

/// Cuts the next field off `rest`: its length is the next two bytes of `lens` (little-endian), up
/// to twice the field's cap, so each field reaches past its cap and the value past its own.
fn field<'a>(lens: &mut impl Iterator<Item = u8>, cap: usize, rest: &mut &'a [u8]) -> &'a [u8] {
    let n = usize::from(u16::from_le_bytes([lens.next().unwrap_or(0), lens.next().unwrap_or(0)]));
    let n = (n % (2 * cap + 1)).min(rest.len());
    let (head, tail) = rest.split_at(n);
    *rest = tail;
    head
}

fuzz_target!(|input: &[u8]| {
    // The first eight bytes size the name, prefix, path and surrounding text; the rest is the value.
    let (lens, mut rest) = input.split_at(input.len().min(8));
    let mut lens = lens.iter().copied();
    let name = field(&mut lens, MAX_NAME, &mut rest);
    let prefix = field(&mut lens, MAX_PREFIX, &mut rest);
    let path = field(&mut lens, MAX_PATH, &mut rest);
    let surrounding = field(&mut lens, MAX_SURROUNDING, &mut rest);
    let ctx = Context::new().name(name).prefix(prefix).path(path).surrounding(surrounding);
    let x = extract(rest, &ctx);
    assert_eq!(x.values().len(), NAMES.len());
    for (n, v) in x.iter() {
        assert!(v.is_finite() && v >= 0.0, "{n} = {v}");
    }
    let again = extract(rest, &ctx);
    assert!(x.values().iter().zip(again.values()).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert_eq!(Candidate::new(rest, &ctx).features(), x, "a candidate gives the features of its input");
});
