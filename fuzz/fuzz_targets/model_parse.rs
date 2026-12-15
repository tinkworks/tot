//! Model file loading: no input panics, and a file whose pin `id_of` computes loads with that
//! pin and scores a zero input of its own width, finitely and deterministically. Deriving the
//! pin from the input reaches the load and evaluate paths, not only the parser's refusals.
#![no_main]

use libfuzzer_sys::fuzz_target;
use tot_model::{Limits, id_of, load};

fuzz_target!(|input: &[u8]| {
    let limits = Limits::default();
    if let Ok(pin) = id_of(input, &limits) {
        let model = load(input, &pin, &limits).expect("the pin id_of returned loads");
        let zeros = vec![0.0; model.features()];
        let margin = model.margin(&zeros).expect("a zero input of the model's width scores");
        assert!(margin.is_finite());
        assert_eq!(model.margin(&zeros).expect("scores again").to_bits(), margin.to_bits());
    }
});
