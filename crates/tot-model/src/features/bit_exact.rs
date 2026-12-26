//! The feature vector, bit for bit, on every platform: each fixed input below is extracted and every
//! value compared by its bits with `tests/golden/feature-bits.txt`, whose SHA-256 is pinned, so an
//! edited expectation fails here instead of passing quietly. The test's path holds `bit_exact`, so
//! CI's `bit-exact` job (`cargo test -p tot-model bit_exact`) runs it on x86 and ARM Linux, `i686.yml`
//! on 32-bit x86 and `hosts.yml` on macOS arm64, beside the model margins (`crate::bit_exact`).
//!
//! The inputs are synthetic (AWS's documented example key id, a JWT of `{"alg":"none"}`). They reach
//! every entropy, with shares below and at 1, the ratios, invalid UTF-8, a value cut at the cap, and
//! the list rules: run-together names, a credential store, a shaped provider prefix, a public key,
//! a camel-case test path, an empty PEM label and a JWT whose header is not JSON. Three cases pin
//! branches the others cannot tell apart (#58): a PEM label of only tabs, a name word of exactly
//! [`MAX_WORD`](super::MAX_WORD) bytes that strips its trailing digits to a secret word, and a
//! camel-case test path with no `test` segment (the public-key case's path has one).
//!
//! To change the features on purpose (a new [`VERSION`](super::VERSION), see `the_spec_is_pinned`): print the new file with
//! `cargo test -p tot-model print_feature_bits -- --ignored --nocapture`, replace
//! `tests/golden/feature-bits.txt` with the lines between the markers, and update
//! `FEATURE_BITS_SHA256`.

use ring::digest;

use super::{Context, MAX_WORD, NAMES, extract};

/// A secret word (`token`) padded with trailing digits to exactly [`MAX_WORD`] bytes: looked up
/// (the cap is `>`, not `>=`), and its bare form is the secret word.
const AT_CAP_WORD: &[u8] = b"token111111111111111111111111111";

const FEATURE_BITS: &str = include_str!("../../tests/golden/feature-bits.txt");
/// The SHA-256 of `tests/golden/feature-bits.txt`.
const FEATURE_BITS_SHA256: &str = "0efd1bbb064416d0b915a366d3e8fab0b364d76a5fe4a8d4da85a3dc5d0011a3";

/// Each case's name, value and context, in one fixed order.
fn cases() -> Vec<(&'static str, Vec<u8>, Context<'static>)> {
    let mut long: Vec<u8> = (0..5000u32).map(|i| b"0123456789abcdefghijklmnopqrstuvwxyz"[(i * 7 % 36) as usize]).collect();
    long.extend("é".as_bytes());
    vec![
        ("empty", Vec::new(), Context::new()),
        ("aabb", b"aabb".to_vec(), Context::new()),
        (
            "aws_example",
            b"AKIAIOSFODNN7EXAMPLE".to_vec(),
            Context::new().name(b"AWS_ACCESS_KEY_ID").prefix(b"aws_access_key_id = \"").path(b"deploy/.env.production"),
        ),
        (
            "jwt_bearer",
            b"eyJhbGciOiJub25lIn0.eyJzdWIiOiJ4In0.".to_vec(),
            Context::new().prefix(b"Authorization: Bearer ").path(b"src/client.ts").surrounding(b"fetch(url, { headers })"),
        ),
        (
            "hex_digest",
            b"9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08".to_vec(),
            Context::new().name(b"sha256").path(b"Cargo.lock"),
        ),
        ("uuid", b"123e4567-e89b-12d3-a456-426614174000".to_vec(), Context::new().name(b"requestId").path(b"tests/fixtures/a.json")),
        ("mixed_password", b"Tr0ub4dor&3-x!Q".to_vec(), Context::new().name(b"db.password").prefix(b"password: ").path(b"config/app.yaml")),
        ("invalid_utf8", b"\xff\xfe\x00abc\xc3(\x80".to_vec(), Context::new().surrounding(b"\xff secret \xfe")),
        ("cut_at_cap", long, Context::new().name(b"blob")),
        (
            "npmrc_run_together",
            b"sk-9fK2xQ8mZp4Rt7Yw3Nb6Vc1Xa5Sd8Fg0Hj2".to_vec(),
            Context::new().name(b"SECRETKEY2").prefix(b"//registry.npmjs.org/:_authToken=").path(b"/home/u/.npmrc"),
        ),
        ("public_key_test", b"-----BEGIN -----".to_vec(), Context::new().name(b"sk-learn").path(b"src/test/java/FooTest.java")),
        ("short_jwt", b"eyJa.b.c".to_vec(), Context::new().name(b"accesstoken").path(b"/home/u/.ssh/id_rsa.pub")),
        ("pem_tabs_label", b"-----BEGIN \t-----".to_vec(), Context::new()),
        ("word_at_max_word", b"v".to_vec(), Context::new().name(AT_CAP_WORD)),
        ("camel_test_path", b"foo".to_vec(), Context::new().path(b"FooTest.java")),
        ("v3_named_digest", b"0f".repeat(32), Context::new().prefix(b"  \"sha256\": \"")),
        ("v3_url_password", b"postgres://user:pw@db.example.org/app".to_vec(), Context::new()),
        ("v3_url_prefix", b"p-w_1".to_vec(), Context::new().prefix(b"url: postgres://user:")),
        ("v3_words_and_parts", b"+github.com/fooBar/some-thing@v1.2.3".to_vec(), Context::new()),
        ("v4_letter_tokens", b"org.example.internal.ConfigLoader#getRequestTimeout".to_vec(), Context::new()),
    ]
}

/// The SHA-256 of `tests/golden/feature-bits.txt` when the version was 2.
const V2_FEATURE_BITS_SHA256: &str = "7ffc7f7737f7f609edbbc75bf0db571856862b04f8cd8afecfd4b4d8353fcab9";

/// The same when it was 3.
const V3_FEATURE_BITS_SHA256: &str = "aa3797572c16286fa4c114cc88ee95b0fa134a7cb6def9b024bc01a4dac5b1d8";

/// `<case> <feature> <16 hex digits>`, one line per value.
fn computed() -> String {
    let mut out = String::new();
    for (case, value, ctx) in cases() {
        let x = extract(&value, &ctx);
        for (name, v) in x.iter() {
            out.push_str(&format!("{case} {name} {:016x}\n", v.to_bits()));
        }
    }
    out
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn the_expected_feature_bits_are_the_pinned_file() {
    assert_eq!(
        hex(digest::digest(&digest::SHA256, FEATURE_BITS.as_bytes()).as_ref()),
        FEATURE_BITS_SHA256,
        "tests/golden/feature-bits.txt changed: if on purpose, update FEATURE_BITS_SHA256 (see the module doc)"
    );
}

#[test]
fn every_feature_gives_the_same_bits_on_every_platform() {
    let got = computed();
    assert_eq!(got.lines().count(), cases().len() * NAMES.len());
    let mut want = FEATURE_BITS.lines();
    for g in got.lines() {
        let w = want.next();
        assert_eq!(w, Some(g), "expected {w:?}, computed {g}");
    }
    assert_eq!(want.next(), None, "the file has more lines than the cases give");
}

/// A model of an older version reads the start of the vector, so those values must stay as they were:
/// on that version's cases, the lines of its features are the file it had.
#[test]
fn the_values_of_older_versions_have_not_changed() {
    let computed = computed();
    for (tag, later, sha256) in [
        ("tot-string-features-v2", &["v3_", "v4_"][..], V2_FEATURE_BITS_SHA256),
        ("tot-string-features-v3", &["v4_"][..], V3_FEATURE_BITS_SHA256),
    ] {
        let names = super::names_of(tag).expect("still read");
        let mut old = String::new();
        for line in computed.lines().filter(|l| !later.iter().any(|case| l.starts_with(case))) {
            if line.split(' ').nth(1).is_some_and(|name| names.contains(&name)) {
                old.push_str(line);
                old.push('\n');
            }
        }
        assert_eq!(hex(digest::digest(&digest::SHA256, old.as_bytes()).as_ref()), sha256, "{tag}");
    }
}

/// The cases must keep reaching what they exist for, so a fixture that lost them fails.
#[test]
fn the_cases_reach_what_they_pin() {
    let on = |case: &str, name: &str| {
        let (_, v, ctx) = cases().into_iter().find(|c| c.0 == case).expect("case");
        extract(&v, &ctx).get(name).expect("name")
    };
    assert_eq!(on("cut_at_cap", "len_truncated"), 1.0);
    assert_eq!(on("invalid_utf8", "utf8_valid"), 0.0);
    assert_eq!(on("aws_example", "provider_prefix"), 1.0);
    assert_eq!(on("jwt_bearer", "format_jwt"), 1.0);
    assert_eq!(on("jwt_bearer", "prefix_auth_scheme"), 1.0);
    assert_eq!(on("hex_digest", "format_hex"), 1.0);
    assert_eq!(on("uuid", "format_uuid"), 1.0);
    assert_eq!(on("npmrc_run_together", "provider_prefix"), 1.0);
    assert_eq!(on("npmrc_run_together", "name_secret_word"), 1.0);
    assert_eq!(on("npmrc_run_together", "file_env"), 1.0);
    assert_eq!(on("public_key_test", "file_test_path"), 1.0);
    assert_eq!(on("public_key_test", "format_pem"), 0.0);
    assert_eq!(on("short_jwt", "name_secret_word"), 1.0);
    assert_eq!(on("short_jwt", "format_jwt"), 0.0);
    assert_eq!(on("short_jwt", "file_key"), 0.0);
    assert_eq!(on("pem_tabs_label", "format_pem"), 0.0, "a label of only tabs is blank");
    assert_eq!(AT_CAP_WORD.len(), MAX_WORD, "the word case sits exactly at the cap");
    assert_eq!(on("word_at_max_word", "name_secret_word"), 1.0, "at the cap the word is still looked up");
    assert_eq!(on("camel_test_path", "file_test_path"), 1.0, "FooTest splits camel-case with no test segment");
    assert_eq!(on("v3_named_digest", "value_named_digest"), 1.0);
    assert_eq!(on("v3_url_password", "value_url_password"), 1.0);
    assert_eq!(on("v3_url_prefix", "value_url_password"), 1.0);
    assert_eq!(on("v3_words_and_parts", "value_word_longest"), 6.0, "github");
    assert!(on("v4_letter_tokens", "value_letters_per_token") > 3.0);
    let share = on("mixed_password", "entropy_bytes_share");
    assert!(share > 0.0 && share < 1.0, "{share}");
}

#[test]
#[ignore = "prints feature-bits.txt for a deliberate change; see the module doc"]
fn print_feature_bits() {
    println!("-----8<-----\n{}-----8<-----", computed());
}
