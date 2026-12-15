//! String features: no input panics, valid UTF-8 or not, and every input gives one finite,
//! non-negative value per name, the same bits twice.
#![no_main]

use libfuzzer_sys::fuzz_target;
use tot_model::features::{Context, NAMES, extract};

/// Cuts the next field off `rest`: its length is the next byte of `lens`, times 8.
fn field<'a>(lens: &mut impl Iterator<Item = u8>, rest: &mut &'a [u8]) -> &'a [u8] {
    let n = (usize::from(lens.next().unwrap_or(0)) * 8).min(rest.len());
    let (head, tail) = rest.split_at(n);
    *rest = tail;
    head
}

fuzz_target!(|input: &[u8]| {
    // The first four bytes size the name, prefix, path and surrounding text; the rest is the value.
    let (lens, mut rest) = input.split_at(input.len().min(4));
    let mut lens = lens.iter().copied();
    let name = field(&mut lens, &mut rest);
    let prefix = field(&mut lens, &mut rest);
    let path = field(&mut lens, &mut rest);
    let surrounding = field(&mut lens, &mut rest);
    let ctx = Context::new().name(name).prefix(prefix).path(path).surrounding(surrounding);
    let x = extract(rest, &ctx);
    assert_eq!(x.values().len(), NAMES.len());
    for (n, v) in x.iter() {
        assert!(v.is_finite() && v >= 0.0, "{n} = {v}");
    }
    let again = extract(rest, &ctx);
    assert!(x.values().iter().zip(again.values()).all(|(a, b)| a.to_bits() == b.to_bits()));
});
