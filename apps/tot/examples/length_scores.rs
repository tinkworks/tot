//! Scores random tokens of growing length through the host API, as erk calls it (#108):
//!
//! ```bash
//! cargo run -q --release -p tot --example length_scores -- models/secret.json 200
//! ```
//!
//! For each length, `COUNT` (default 200) random base64url tokens and `COUNT` JWT-shaped tokens
//! (an `{"alg":"HS256","typ":"JWT"}` header, a payload of `example` claims with a random field,
//! a random 43-byte signature) are put in `token = "..."` and classified with the context
//! `Context::around` gives. Each row prints the mean score and how many erk's default policy
//! (`DecisionPolicy::DEFAULT`: keep at 0.10 or above, suppress a lower score at confidence 0.75
//! or more) would suppress. A second table does the same for short tokens, 16 to 64 bytes, in
//! quoted literals with no secret word in the name (#111): random alphanumeric tokens in
//! `const BODY: &str = "...";` and `"value": "...",`, and random lower-case hex in
//! `let token = "...";`. Every token is drawn from a fixed-seed splitmix64 stream: generated,
//! never a real secret, and the same on every run.

use tot_model::Limits;
use tot_model::classify::{CONTEXT_BYTES, Classifier, Context};

const LENGTHS: &[usize] = &[256, 640, 768, 896, 1024, 1280, 2048, 3072, 4096];
const BASE64URL: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
const ALNUM: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
const HEX: &[u8] = b"0123456789abcdef";
const SHORT_LENGTHS: &[usize] = &[16, 20, 24, 32, 40, 48, 64];
/// The short-token lines: text before the token, text after it, and the token's alphabet.
const SHORT_LINES: &[(&str, &str, &[u8])] =
    &[("    const BODY: &str = \"", "\";", ALNUM), ("  \"value\": \"", "\",", ALNUM), ("    let token = \"", "\";", HEX)];
/// The most tokens of one kind a row draws: a bound on the run's memory and time.
const MAX_COUNT: usize = 10_000;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn chars(&mut self, alphabet: &[u8], n: usize) -> String {
        (0..n).map(|_| char::from(alphabet[usize::try_from(self.next() % alphabet.len() as u64).unwrap_or(0)])).collect()
    }
}

fn b64url(raw: &[u8]) -> String {
    let mut out = String::with_capacity(raw.len().div_ceil(3) * 4);
    for chunk in raw.chunks(3) {
        let n = chunk.iter().enumerate().fold(0_u32, |acc, (i, b)| acc | (u32::from(*b) << (16 - 8 * i)));
        let keep = chunk.len() + 1;
        for i in 0..keep {
            out.push(char::from(BASE64URL[((n >> (18 - 6 * i)) & 63) as usize]));
        }
    }
    out
}

/// A JWT-shaped token of exactly `len` bytes (for `len` of 128 or more).
fn jwt(rng: &mut Rng, len: usize) -> String {
    let header = b64url(br#"{"alg":"HS256","typ":"JWT"}"#);
    let skeleton = br#"{"sub":"example-user","aud":"example","data":""}"#.len();
    // The largest payload that leaves a signature of 43 bytes or more, of a length base64 can have.
    let mut bytes = len * 3 / 4;
    let signature_len = loop {
        let payload_len = (bytes * 4).div_ceil(3);
        let rest = len.saturating_sub(header.len() + payload_len + 2);
        if bytes <= skeleton || (rest >= 43 && rest % 4 != 1) {
            break rest;
        }
        bytes -= 1;
    };
    let data = rng.chars(ALNUM, bytes.saturating_sub(skeleton));
    let payload = b64url(format!(r#"{{"sub":"example-user","aud":"example","data":"{data}"}}"#).as_bytes());
    format!("{header}.{payload}.{}", rng.chars(BASE64URL, signature_len))
}

fn score(classifier: &Classifier, token: &str) -> anyhow::Result<f64> {
    score_in(classifier, "token = \"", token, "\"")
}

/// The score of `token` on the line `before`, `token`, `after`, with the context erk passes.
fn score_in(classifier: &Classifier, before: &str, token: &str, after: &str) -> anyhow::Result<f64> {
    let input = format!("{before}{token}{after}");
    let start = before.len();
    let context = Context::around(input.as_bytes(), start..start + token.len(), "high-entropy", CONTEXT_BYTES);
    Ok(classifier.classify(token.as_bytes(), &context)?.score)
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "models/secret.json".to_owned());
    let count: usize = args.next().map_or(Ok(200), |n| n.parse())?;
    anyhow::ensure!((1..=MAX_COUNT).contains(&count), "COUNT takes 1 to {MAX_COUNT}");
    let bytes = std::fs::read(&path)?;
    let limits = Limits::default();
    let pin = tot_model::id_of(&bytes, &limits)?;
    let classifier = Classifier::load(&bytes, &pin, &limits)?;
    println!("model {pin}, {count} tokens per length and kind");
    println!("| Length | Random base64url: mean score | Suppressed by erk's default | JWT-shaped: mean score | Suppressed |");
    println!("| --: | --: | --: | --: | --: |");
    let mut rng = Rng(0x7072_2d31_3038);
    for &len in LENGTHS {
        let (mut random_sum, mut random_low, mut jwt_sum, mut jwt_low) = (0.0, 0, 0.0, 0);
        for _ in 0..count {
            let s = score(&classifier, &rng.chars(BASE64URL, len))?;
            random_sum += s;
            random_low += usize::from(s < 0.10);
            let token = jwt(&mut rng, len);
            anyhow::ensure!(token.len() == len, "jwt of {} bytes, wanted {len}", token.len());
            let s = score(&classifier, &token)?;
            jwt_sum += s;
            jwt_low += usize::from(s < 0.10);
        }
        let n = count as f64;
        println!("| {len} B | {:.3} | {random_low}/{count} | {:.3} | {jwt_low}/{count} |", random_sum / n, jwt_sum / n);
    }
    println!();
    println!(
        "| Length | `const BODY: &str = \"…\";` (alphanumeric) | Suppressed | `\"value\": \"…\",` (alphanumeric) | Suppressed | `let token = \"…\";` (hex) | Suppressed |"
    );
    println!("| --: | --: | --: | --: | --: | --: | --: |");
    for &len in SHORT_LENGTHS {
        let mut row = format!("| {len} B |");
        for &(before, after, alphabet) in SHORT_LINES {
            let (mut sum, mut low) = (0.0, 0);
            for _ in 0..count {
                let s = score_in(&classifier, before, &rng.chars(alphabet, len), after)?;
                sum += s;
                low += usize::from(s < 0.10);
            }
            row.push_str(&format!(" {:.3} | {low}/{count} |", sum / count as f64));
        }
        println!("{row}");
    }
    Ok(())
}
