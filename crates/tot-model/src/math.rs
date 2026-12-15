//! tot's own `exp`, `ln` and the logistic function, built from basic operations only (docs/evals.md,
//! "Probabilities"; docs/features.md, "Entropy").
//!
//! `f64::exp` calls the platform's math library, and libraries differ in the last bit, so the
//! format computes no probability (docs/model-format.md). Metrics that need one (the Brier score
//! and the reliability table) read the margin as log-odds and convert it here. [`exp`] is the
//! fdlibm algorithm (`e_exp.c`, as musl ships it): a Cody–Waite reduction by `ln 2`, a degree-5
//! rational approximation and a scaling by `2^k` built from the exponent bits. The constants are
//! fdlibm's, written as their bits. It uses only `+`,
//! `-`, `*`, `/`, comparisons and a truncating cast, each of which IEEE 754 rounds exactly one way,
//! and Rust never fuses a multiply and an add, so the result is the same bits on every platform.
//! Its error is under 1 ulp. [`ln`] is fdlibm's `e_log.c` the same way, for the entropy features
//! ([`crate::features`]).

/// `ln 2`, high part: its low 32 bits are zero, so `k * LN2_HI` is exact for `|k| < 2^20`.
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
/// `ln 2 - LN2_HI`.
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
const HALF_LN2: f64 = 0.5 * std::f64::consts::LN_2;
const THREE_HALVES_LN2: f64 = 1.5 * std::f64::consts::LN_2;
/// Above this, `exp` overflows to infinity.
const OVERFLOW: f64 = f64::from_bits(0x4086_2e42_fefa_39ef);
/// Below this, `exp` underflows to zero.
const UNDERFLOW: f64 = f64::from_bits(0xc087_4910_d52d_3051);
const P1: f64 = f64::from_bits(0x3fc5_5555_5555_553e);
const P2: f64 = f64::from_bits(0xbf66_c16c_16be_bd93);
const P3: f64 = f64::from_bits(0x3f11_566a_af25_de2c);
const P4: f64 = f64::from_bits(0xbebb_bd41_c5d2_6bf1);
const P5: f64 = f64::from_bits(0x3e66_3769_72be_a4d0);

/// `e^x`, the same bits on every platform, within 1 ulp of the exact value. NaN gives NaN,
/// `+inf` gives `+inf` and `-inf` gives `0`.
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > OVERFLOW {
        return f64::INFINITY;
    }
    if x < UNDERFLOW {
        return 0.0;
    }
    let (hi, lo, k) = if x.abs() > HALF_LN2 {
        let k: i32 = if x.abs() >= THREE_HALVES_LN2 {
            // `|x| <= 746`, so `|k| <= 1077`: the cast truncates toward zero and never saturates.
            #[expect(clippy::cast_possible_truncation, reason = "a truncating cast is the rounding step of the reduction")]
            let k = (INV_LN2 * x + if x < 0.0 { -0.5 } else { 0.5 }) as i32;
            k
        } else if x < 0.0 {
            -1
        } else {
            1
        };
        let kf = f64::from(k);
        (x - kf * LN2_HI, kf * LN2_LO, k)
    } else if x.abs() > f64::from_bits(0x3e30_0000_0000_0000) {
        // 2^-28 < |x| <= ln 2 / 2: no reduction.
        (x, 0.0, 0)
    } else {
        // `1 + x` is `e^x` correctly rounded this close to zero.
        return 1.0 + x;
    };
    let r = hi - lo;
    let rr = r * r;
    let c = r - rr * (P1 + rr * (P2 + rr * (P3 + rr * (P4 + rr * P5))));
    let y = 1.0 + (r * c / (2.0 - c) - lo + hi);
    if k == 0 { y } else { scale(y, k) }
}

/// `y * 2^n` (musl's `scalbn`), with powers of two built from their bits.
fn scale(mut y: f64, mut n: i32) -> f64 {
    let pow2 = |e: i32| f64::from_bits(u64::from(e.clamp(-1022, 1023).wrapping_add(1023).unsigned_abs()) << 52);
    if n > 1023 {
        y *= pow2(1023);
        n -= 1023;
        if n > 1023 {
            y *= pow2(1023);
            n = (n - 1023).min(1023);
        }
    } else if n < -1022 {
        // Two steps, the first keeping 53 bits, so a subnormal result is rounded once.
        y *= pow2(-1022) * pow2(53);
        n += 1022 - 53;
        if n < -1022 {
            y *= pow2(-1022) * pow2(53);
            n = (n + 1022 - 53).max(-1022);
        }
    }
    y * pow2(n)
}

/// `ln x`, high part of `ln 2` and the rest, for [`ln`] (fdlibm `e_log.c`).
const LN_LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN_LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const LG1: f64 = f64::from_bits(0x3fe5_5555_5555_5593);
const LG2: f64 = f64::from_bits(0x3fd9_9999_9997_fa04);
const LG3: f64 = f64::from_bits(0x3fd2_4924_9422_9359);
const LG4: f64 = f64::from_bits(0x3fcc_71c5_1d8e_78af);
const LG5: f64 = f64::from_bits(0x3fc7_4664_96cb_03de);
const LG6: f64 = f64::from_bits(0x3fc3_9a09_d078_c69f);
const LG7: f64 = f64::from_bits(0x3fc2_f112_df3e_5244);

/// The natural logarithm, the same bits on every platform, within 1 ulp of the exact value.
///
/// fdlibm's `e_log.c` (as musl shipped it): `x = 2^k * m` with `m` in `[sqrt(2)/2, sqrt(2)]`, read
/// from the exponent bits; `ln m` from `s = (m - 1) / (m + 1)` and a degree-14 polynomial in `s`
/// (evaluated as two degree-7 halves); and `k * ln 2` added in two parts. Only `+`, `-`, `*`, `/`
/// and bit operations. `ln(0)` is `-inf`, `ln` of a negative number or NaN is NaN, `ln(+inf)` is
/// `+inf`, and `ln(1)` is exactly `0`.
pub fn ln(x: f64) -> f64 {
    let mut bits = x.to_bits();
    let mut hx = (bits >> 32) as u32;
    let mut k: i32 = 0;
    if hx < 0x0010_0000 || hx >> 31 != 0 {
        if bits << 1 == 0 {
            return f64::NEG_INFINITY;
        }
        if hx >> 31 != 0 {
            return f64::NAN;
        }
        // Subnormal: scale up by 2^54 (exact) so the exponent bits hold the whole magnitude.
        k -= 54;
        bits = (x * f64::from_bits(0x4350_0000_0000_0000)).to_bits();
        hx = (bits >> 32) as u32;
    } else if hx >= 0x7ff0_0000 {
        return x;
    } else if hx == 0x3ff0_0000 && bits << 32 == 0 {
        return 0.0;
    }
    // Reduce into [sqrt(2)/2, sqrt(2)]: move the mantissa's high word so `m` lands there, and
    // count the powers of two moved into `k`.
    hx = hx.wrapping_add(0x3ff0_0000 - 0x3fe6_a09e);
    #[expect(clippy::cast_possible_wrap, reason = "an 11-bit exponent fits an i32")]
    let e = (hx >> 20) as i32;
    k += e - 0x3ff;
    hx = (hx & 0x000f_ffff) + 0x3fe6_a09e;
    let m = f64::from_bits(u64::from(hx) << 32 | (bits & 0xffff_ffff));
    let f = m - 1.0;
    let hfsq = 0.5 * f * f;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * (LG2 + w * (LG4 + w * LG6));
    let t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
    let r = t2 + t1;
    let dk = f64::from(k);
    s * (hfsq + r) + dk * LN_LN2_LO - hfsq + f + dk * LN_LN2_HI
}

/// The logistic function `1 / (1 + e^-m)`: a margin read as log-odds, as a probability in
/// `[0, 1]`. One formula serves every margin the exponential can take, so it is monotone: a larger
/// margin never gives a smaller probability (`e^m / (1 + e^m)` is not, below zero, by 1 ulp in
/// places). Where `e^-m` would overflow (`m < -709.78`) `1 / (1 + e^-m)` would be `0`, so the
/// result there is `e^m`, which is the same number to within rounding and stays non-zero down to
/// the smallest subnormal. `logistic(0)` is exactly `0.5`.
pub fn logistic(m: f64) -> f64 {
    if m < -OVERFLOW { exp(m) } else { 1.0 / (1.0 + exp(-m)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Units in the last place between two finite values of the same sign.
    fn ulps(a: f64, b: f64) -> u64 {
        a.to_bits().abs_diff(b.to_bits())
    }

    /// `exp(x)` correctly rounded, computed with Python's `decimal` at 60 digits
    /// (`float(Decimal(x).exp())` with `getcontext().prec = 60`), for `x` given as its bits so the
    /// input is exact.
    const KNOWN: &[(f64, u64)] = &[
        (0.0, 0x3ff0_0000_0000_0000),
        (1.0, 0x4005_bf0a_8b14_5769),
        (-1.0, 0x3fd7_8b56_362c_ef38),
        (0.5, 0x3ffa_6129_8e1e_069c),
        (-0.5, 0x3fe3_68b2_fc6f_960a),
        (2.0, 0x401d_8e64_b8d4_ddae),
        (10.0, 0x40d5_829d_cf95_0560),
        (-10.0, 0x3f07_cd79_b564_7c9b),
        (100.0, 0x48f3_494a_9b17_1bf5),
        (-100.0, 0x36ea_8c1f_14e2_af5d),
        (700.0, 0x7f0d_945d_f4f8_ec8e),
        (-700.0, 0x00d1_4f2b_0fb9_307f),
        (-740.0, 0x0000_0000_0000_0055),
        (std::f64::consts::LN_2, 0x4000_0000_0000_0000),
        (1e-10, 0x3ff0_0000_0006_df38),
    ];

    #[test]
    fn exp_is_within_one_ulp_of_known_values() {
        for &(x, want) in KNOWN {
            let got = exp(x);
            assert!(ulps(got, f64::from_bits(want)) <= 1, "exp({x}) = {got:e} ({:016x}), want {want:016x}", got.to_bits());
        }
    }

    #[test]
    fn exp_handles_the_edges() {
        assert!(exp(f64::NAN).is_nan());
        assert_eq!(exp(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp(f64::NEG_INFINITY).to_bits(), 0);
        assert_eq!(exp(710.0), f64::INFINITY);
        assert_eq!(exp(-746.0).to_bits(), 0);
        assert_eq!(exp(-0.0), 1.0);
        assert_eq!(exp(1e-300), 1.0);
        assert!(exp(OVERFLOW).is_finite());
        assert!(exp(UNDERFLOW) > 0.0, "the smallest subnormal, not zero");
    }

    /// The platform's `exp` is a second opinion: glibc's and Apple's are within 1 ulp too, so the
    /// two may differ by at most 2 anywhere in range.
    #[test]
    fn exp_agrees_with_the_platform_to_two_ulps() {
        let mut x = -745.0;
        while x < 709.7 {
            let (ours, theirs) = (exp(x), x.exp());
            assert!(ulps(ours, theirs) <= 2, "exp({x}): ours {ours:e}, platform {theirs:e}");
            x += 0.137;
        }
    }

    /// `ln(x)` correctly rounded, from Python's `decimal` at 60 digits (`float(Decimal(x).ln())`).
    const KNOWN_LN: &[(f64, u64)] = &[
        (2.0, 0x3fe6_2e42_fefa_39ef),
        (10.0, 0x4002_6bb1_bbb5_5516),
        (0.5, 0xbfe6_2e42_fefa_39ef),
        (3.0, 0x3ff1_93ea_7aad_030b),
        (256.0, 0x4016_2e42_fefa_39ef),
    ];

    #[test]
    fn ln_is_within_one_ulp_of_known_values() {
        for &(x, want) in KNOWN_LN {
            let got = ln(x);
            assert!(ulps(got, f64::from_bits(want)) <= 1, "ln({x}) = {got:e} ({:016x}), want {want:016x}", got.to_bits());
        }
        assert_eq!(ln(1.0).to_bits(), 0);
        assert!(ulps(ln(std::f64::consts::E), 1.0) <= 1);
    }

    #[test]
    fn ln_handles_the_edges() {
        assert_eq!(ln(0.0), f64::NEG_INFINITY);
        assert_eq!(ln(-0.0), f64::NEG_INFINITY);
        assert!(ln(-1.0).is_nan());
        assert!(ln(f64::NAN).is_nan());
        assert!(ln(f64::NEG_INFINITY).is_nan());
        assert_eq!(ln(f64::INFINITY), f64::INFINITY);
        assert!(ulps(ln(f64::MAX), 709.782_712_893_384) <= 1);
        // The smallest subnormal, 2^-1074.
        assert!(ulps(ln(f64::from_bits(1)), -744.440_071_921_381_2) <= 1);
        assert!(ulps(ln(f64::MIN_POSITIVE), -708.396_418_532_264_1) <= 1);
    }

    /// The platform's `ln` is a second opinion, within 1 ulp too: the two may differ by at most 2.
    #[test]
    fn ln_agrees_with_the_platform_to_two_ulps() {
        // Every integer a feature takes the log of (counts up to the 4096-byte cap), then a sweep.
        for n in 1..=5000u32 {
            let x = f64::from(n);
            assert!(ulps(ln(x), x.ln()) <= 2, "ln({x}): ours {:e}, platform {:e}", ln(x), x.ln());
        }
        let mut x = 1e-300;
        while x < 1e300 {
            assert!(ulps(ln(x), x.ln()) <= 2, "ln({x:e}): ours {:e}, platform {:e}", ln(x), x.ln());
            x *= 1.37;
        }
        let mut x = 0.5;
        while x < 2.0 {
            assert!(ulps(ln(x), x.ln()) <= 2, "ln({x}): ours {:e}, platform {:e}", ln(x), x.ln());
            x += 0.000_37;
        }
    }

    #[test]
    fn logistic_known_values() {
        assert_eq!(logistic(0.0), 0.5);
        assert_eq!(logistic(-0.0), 0.5);
        // ln 3: 1 / (1 + 1/3) = 3/4.
        assert!((logistic(3.0f64.ln()) - 0.75).abs() < 1e-15);
        assert!((logistic(-(3.0f64.ln())) - 0.25).abs() < 1e-15);
        assert_eq!(logistic(800.0), 1.0);
        assert_eq!(logistic(-800.0), 0.0);
        assert_eq!(logistic(40.0), 1.0, "1 / (1 + 4e-18) rounds to 1");
        assert!(logistic(-40.0) > 0.0);
    }

    /// Walks adjacent floats upward from `start` for `steps` steps and checks `logistic` never falls.
    fn walk(start: f64, steps: u32) {
        let mut x = start;
        let mut prev = logistic(x);
        for _ in 0..steps {
            let next = x.next_up();
            let p = logistic(next);
            assert!(p >= prev, "logistic({x:e}) = {prev:e} > logistic({next:e}) = {p:e}");
            x = next;
            prev = p;
        }
    }

    #[test]
    fn logistic_is_monotone_across_adjacent_floats() {
        // Near zero (both signs, and across it), ±1, ±36 (where `1 + e^-m` stops changing), the
        // switch-over to `exp(m)` and ±745 (the smallest subnormals).
        for center in [0.0, 1.0, -1.0, 36.0, -36.0, 36.7, -36.7, OVERFLOW, -OVERFLOW, 745.0, -745.0, -0.829_472_316_509_732_2] {
            let start = (0..50_000).fold(center, |x: f64, _| x.next_down());
            walk(start, 100_000);
        }
        walk(-1e-300, 100_000);
        walk(-f64::MIN_POSITIVE * 4.0, 100_000);
    }

    #[test]
    fn logistic_is_monotone_at_the_switch_over() {
        let edge = -OVERFLOW;
        let below = (0..1000).fold(edge, |x: f64, _| x.next_down());
        walk(below, 2000);
        assert!(logistic(edge.next_down()) > 0.0 && logistic(-745.0) > 0.0);
    }

    #[test]
    fn logistic_is_monotone_on_random_adjacent_pairs() {
        // splitmix64 with a fixed seed: the same 200 000 margins on every run.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut pairs = 0;
        while pairs < 200_000 {
            // Uniform in [-750, 750], so every region (the saturated ones too) is visited.
            #[expect(clippy::cast_precision_loss, reason = "53 bits fit exactly")]
            let m = ((next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 1500.0;
            let up = m.next_up();
            assert!(logistic(up) >= logistic(m), "logistic({m:e}) > logistic({up:e})");
            pairs += 1;
        }
    }

    #[test]
    fn logistic_is_symmetric() {
        let mut m = -50.0;
        while m <= 50.0 {
            assert!((logistic(m) + logistic(-m) - 1.0).abs() <= f64::EPSILON, "logistic({m}) + logistic(-{m}) != 1");
            m += 0.01;
        }
    }
}
