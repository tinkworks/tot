//! Unit tests: values worked out by hand, and the pin on the names.

use ring::digest;

use super::*;

fn f(value: &[u8], ctx: &Context<'_>) -> Features {
    extract(value, ctx)
}

fn get(x: &Features, name: &str) -> f64 {
    x.get(name).unwrap_or_else(|| panic!("no feature {name}"))
}

/// The names of the features that are 1 among those starting with `start`.
fn on(x: &Features, start: &str) -> Vec<&'static str> {
    x.iter().filter(|(n, v)| n.starts_with(start) && v.to_bits() == 1f64.to_bits()).map(|(n, _)| n).collect()
}

/// The SHA-256 of `tot-string-features-v<VERSION>\n` and each name followed by `\n`.
const NAMES_SHA256: &str = "3bed4bca04a827b5e395671321c6ab0ec99a8efd5b91ed224facc063a6f2abde";

#[test]
fn the_names_are_pinned() {
    let mut text = format!("tot-string-features-v{VERSION}\n");
    for n in NAMES {
        text.push_str(n);
        text.push('\n');
    }
    let got: String = digest::digest(&digest::SHA256, text.as_bytes()).as_ref().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        got, NAMES_SHA256,
        "the feature names changed: that is a new feature set. Bump VERSION and TAG, say so in docs/features.md, then update NAMES_SHA256"
    );
    assert_eq!(TAG, format!("tot-string-features-v{VERSION}"));
}

#[test]
fn names_are_unique_non_empty_and_the_vector_matches() {
    let mut seen = std::collections::BTreeSet::new();
    for n in NAMES {
        assert!(!n.is_empty() && n.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'), "{n}");
        assert!(seen.insert(n), "{n} twice");
    }
    let x = f(b"anything", &Context::new());
    assert_eq!(x.values().len(), NAMES.len());
    assert_eq!(x.names(), NAMES);
    for (i, n) in NAMES.iter().enumerate() {
        assert_eq!(index(n), Some(i));
    }
    assert_eq!(index("no_such_feature"), None);
}

/// The word and file lists are sorted and unique, so a new entry has one place to go.
#[test]
fn the_lists_are_sorted() {
    for list in [
        SECRET_WORDS,
        KEY_WORDS,
        BENIGN_WORDS,
        AUTH_SCHEMES,
        LOCK_NAMES,
        KEY_EXTENSIONS,
        KEY_NAME_STARTS,
        CONFIG_EXTENSIONS,
        CODE_EXTENSIONS,
        DOC_EXTENSIONS,
        TEST_WORDS,
        PROVIDER_PREFIXES,
    ] {
        assert!(list.windows(2).all(|w| w[0] < w[1]), "{list:?}");
    }
}

#[test]
fn the_empty_value_is_all_zero() {
    let x = f(b"", &Context::new());
    for (n, v) in x.iter() {
        let want: f64 = if n == "utf8_valid" { 1.0 } else { 0.0 };
        assert_eq!(v.to_bits(), want.to_bits(), "{n}");
    }
}

#[test]
fn length_and_classes() {
    // 'A' 'b' '1' '!' ' ' 0x01 0xff: one of each class.
    let x = f(b"Ab1! \x01\xff", &Context::new());
    assert_eq!(get(&x, "len_bytes"), 7.0);
    assert_eq!(get(&x, "len_truncated"), 0.0);
    for c in ["upper", "lower", "digit", "symbol", "space", "control", "non_ascii"] {
        assert_eq!(get(&x, &format!("count_{c}")), 1.0, "{c}");
        assert_eq!(get(&x, &format!("ratio_{c}")), 1.0 / 7.0, "{c}");
    }
    assert_eq!(get(&x, "class_kinds"), 4.0);
    assert_eq!(get(&x, "utf8_valid"), 0.0, "0xff is never UTF-8");

    let x = f("héllo\tWORLD".as_bytes(), &Context::new());
    assert_eq!(get(&x, "len_bytes"), 12.0);
    assert_eq!(get(&x, "count_non_ascii"), 2.0, "é is two bytes");
    assert_eq!(get(&x, "count_lower"), 4.0);
    assert_eq!(get(&x, "count_upper"), 5.0);
    assert_eq!(get(&x, "count_space"), 1.0);
    assert_eq!(get(&x, "ratio_upper"), 5.0 / 12.0);
    assert_eq!(get(&x, "class_kinds"), 2.0);
    assert_eq!(get(&x, "utf8_valid"), 1.0);
}

#[test]
fn a_long_value_is_cut_at_the_cap() {
    let mut v = vec![b'a'; MAX_VALUE - 1];
    v.extend("é and more".as_bytes());
    let x = f(&v, &Context::new());
    assert_eq!(get(&x, "len_bytes"), MAX_VALUE as f64);
    assert_eq!(get(&x, "len_truncated"), 1.0);
    // The cut falls inside `é`: the first byte alone is still read as valid UTF-8.
    assert_eq!(get(&x, "utf8_valid"), 1.0);
    assert_eq!(get(&x, "count_non_ascii"), 1.0);
    // The same byte at the end of a value that was not cut is invalid.
    assert_eq!(get(&f(&v[..MAX_VALUE], &Context::new()), "utf8_valid"), 0.0);
    // At the cap exactly, nothing is cut.
    assert_eq!(get(&f(&vec![b'a'; MAX_VALUE], &Context::new()), "len_truncated"), 0.0);
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

/// `aabb`: two symbols, each with p = 1/2, so 1 bit per symbol; the most 4 symbols can have is
/// log2(4) = 2 bits, so the share is 1/2. tot's `ln(1/2)` is exactly `-ln 2` and `ln 4` exactly
/// `2 ln 2`, so these two are exact; the others are checked to 1e-12 (their sums round).
#[test]
fn entropy_by_hand() {
    let x = f(b"aabb", &Context::new());
    for cs in ["bytes", "hex", "base64"] {
        assert_eq!(get(&x, &format!("entropy_{cs}")), 1.0, "{cs}");
        assert_eq!(get(&x, &format!("entropy_{cs}_share")), 0.5, "{cs}");
    }
    // Four distinct bytes: 2 bits, the most four symbols can have.
    let x = f(b"Ab1!", &Context::new());
    assert!(close(get(&x, "entropy_bytes"), 2.0));
    assert!(close(get(&x, "entropy_bytes_share"), 1.0));
    // Hex and base64 both read `A`, `b`, `1`: log2(3) bits, all that 3 symbols can have.
    for cs in ["hex", "base64"] {
        assert!(close(get(&x, &format!("entropy_{cs}")), 3f64.log2()), "{cs}");
        assert!(close(get(&x, &format!("entropy_{cs}_share")), 1.0), "{cs}");
        assert!(get(&x, &format!("entropy_{cs}_share")) <= 1.0, "{cs}: the share is capped at 1");
    }
    // Hex is case-folded: `aA` is one symbol.
    let x = f(b"aAaA", &Context::new());
    assert_eq!(get(&x, "entropy_hex").to_bits(), 0);
    assert_eq!(get(&x, "entropy_bytes"), 1.0);
    // One symbol: exactly 0, share 0.
    let x = f(b"zzzzzzzz", &Context::new());
    assert_eq!(get(&x, "entropy_bytes").to_bits(), 0);
    assert_eq!(get(&x, "entropy_bytes_share").to_bits(), 0);
    assert_eq!(get(&x, "entropy_hex_share").to_bits(), 0, "no hex digits");
    // `p = 1/4, 1/4, 1/2`: 1.5 bits, of log2(4) = 2.
    let x = f(b"abcc", &Context::new());
    assert!(close(get(&x, "entropy_bytes"), 1.5));
    assert!(close(get(&x, "entropy_bytes_share"), 0.75));
    // Sixteen hex digits twice: 4 bits, of log2(16) = 4. Bytes: 4 of log2(32) = 5.
    let x = f(b"0123456789abcdef0123456789abcdef", &Context::new());
    assert!(close(get(&x, "entropy_hex"), 4.0));
    assert!(close(get(&x, "entropy_hex_share"), 1.0));
    assert!(close(get(&x, "entropy_bytes_share"), 0.8));
}

#[test]
fn bigrams_by_hand() {
    // aa ab bb: 3 pairs, all distinct; aa and bb repeat; ab is sequential; no class change.
    let x = f(b"aabb", &Context::new());
    assert_eq!(get(&x, "bigram_distinct_ratio"), 1.0);
    assert_eq!(get(&x, "bigram_repeat_ratio"), 2.0 / 3.0);
    assert_eq!(get(&x, "bigram_sequential_ratio"), 1.0 / 3.0);
    assert_eq!(get(&x, "bigram_class_change_ratio"), 0.0);
    assert_eq!(get(&x, "vowel_ratio"), 0.5);
    // abab: the pairs `ab`, `b`+`a` and `ab` again: 2 distinct of 3, all sequential (both directions count).
    let x = f(b"abab", &Context::new());
    assert_eq!(get(&x, "bigram_distinct_ratio"), 2.0 / 3.0);
    assert_eq!(get(&x, "bigram_sequential_ratio"), 1.0);
    // a1B!: three pairs, each changes class; `1B` is not sequential (not neighbors in ASCII).
    let x = f(b"a1B!", &Context::new());
    assert_eq!(get(&x, "bigram_class_change_ratio"), 1.0);
    assert_eq!(get(&x, "bigram_sequential_ratio"), 0.0);
    // Symbols next to each other in ASCII are not sequential: `!"`.
    assert_eq!(get(&f(b"!\"", &Context::new()), "bigram_sequential_ratio"), 0.0);
    // One byte has no pairs.
    let x = f(b"x", &Context::new());
    assert_eq!(get(&x, "bigram_distinct_ratio"), 0.0);
    // No letters: no vowel ratio.
    assert_eq!(get(&f(b"1234", &Context::new()), "vowel_ratio"), 0.0);
}

#[test]
fn names_split_into_words() {
    let name = |n: &str| f(b"v", &Context::new().name(n.as_bytes()));
    let cases: &[(&str, [f64; 4])] = &[
        // (name, [present, secret, key, benign])
        ("AWS_SECRET_ACCESS_KEY", [1.0, 1.0, 1.0, 0.0]),
        ("apiKey", [1.0, 1.0, 1.0, 0.0]),
        ("APIKey", [1.0, 1.0, 1.0, 0.0]),
        ("api-key", [1.0, 1.0, 1.0, 0.0]),
        ("db.password", [1.0, 1.0, 0.0, 0.0]),
        ("DB_PASS", [1.0, 1.0, 0.0, 0.0]),
        ("\"github_token\"", [1.0, 1.0, 0.0, 0.0]),
        ("private_key", [1.0, 1.0, 1.0, 0.0]),
        ("primary_key", [1.0, 0.0, 1.0, 0.0]),
        ("commit_sha", [1.0, 0.0, 0.0, 1.0]),
        ("requestId", [1.0, 0.0, 0.0, 1.0]),
        ("sha256Hash", [1.0, 0.0, 0.0, 1.0]),
        // Whole words only: `tokenizer`, `bypass` and `keyboard` are not secret or key words.
        ("tokenizer", [1.0, 0.0, 0.0, 0.0]),
        ("bypass", [1.0, 0.0, 0.0, 0.0]),
        ("keyboard", [1.0, 0.0, 0.0, 0.0]),
        ("", [0.0, 0.0, 0.0, 0.0]),
    ];
    for (n, want) in cases {
        let x = name(n);
        let got = ["name_present", "name_secret_word", "name_key_word", "name_benign_word"].map(|k| get(&x, k));
        assert_eq!(&got, want, "{n}");
    }
}

#[test]
fn prefixes() {
    let pre = |p: &str| f(b"v", &Context::new().prefix(p.as_bytes()));
    let x = pre("Authorization: Bearer ");
    assert_eq!(on(&x, "prefix_"), ["prefix_secret_word", "prefix_auth_scheme"]);
    let x = pre("  password = \"");
    assert_eq!(on(&x, "prefix_"), ["prefix_secret_word", "prefix_assignment", "prefix_quote"]);
    assert_eq!(on(&pre("level: "), "prefix_"), ["prefix_assignment"]);
    assert_eq!(on(&pre("'api_key' => '"), "prefix_"), ["prefix_secret_word", "prefix_assignment", "prefix_quote"]);
    // A scheme word must be the last word, followed by a blank.
    assert_eq!(on(&pre("token"), "prefix_"), ["prefix_secret_word"]);
    assert_eq!(on(&pre("basic usage "), "prefix_"), Vec::<&str>::new());
    assert_eq!(on(&pre(""), "prefix_"), Vec::<&str>::new());
    // Only the last MAX_PREFIX bytes are read.
    let mut long = b"password=".to_vec();
    long.extend(vec![b' '; MAX_PREFIX]);
    assert_eq!(get(&f(b"v", &Context::new().prefix(&long)), "prefix_secret_word"), 0.0);
}

#[test]
fn surrounding_text() {
    let x = f(b"v", &Context::new().surrounding(b"# the deploy token for staging\nX=v\n"));
    assert_eq!(get(&x, "surrounding_secret_word"), 1.0);
    let x = f(b"v", &Context::new().surrounding(b"let width = v;"));
    assert_eq!(get(&x, "surrounding_secret_word"), 0.0);
    // Past MAX_SURROUNDING is not read.
    let mut long = vec![b' '; MAX_SURROUNDING];
    long.extend(b"secret");
    assert_eq!(get(&f(b"v", &Context::new().surrounding(&long)), "surrounding_secret_word"), 0.0);
}

#[test]
fn file_kinds() {
    let cases: &[(&str, &[&str])] = &[
        (".env", &["file_env"]),
        ("deploy/.env.production", &["file_env"]),
        ("prod.env", &["file_env"]),
        ("Cargo.lock", &["file_lock"]),
        ("web/package-lock.json", &["file_lock"]),
        ("go.sum", &["file_lock"]),
        ("certs/server.PEM", &["file_key"]),
        ("/home/u/.ssh/id_ed25519", &["file_key"]),
        ("config/app.yaml", &["file_config"]),
        ("C:\\repo\\settings.json", &["file_config"]),
        ("src/main.rs", &["file_code"]),
        ("README.md", &["file_doc"]),
        ("src/__tests__/client.test.ts", &["file_code", "file_test_path"]),
        ("testdata/keys.txt", &["file_doc", "file_test_path"]),
        ("examples/config.toml", &["file_config", "file_test_path"]),
        ("Makefile", &[]),
        ("src/latest/contest.rs", &["file_code"]),
        ("dir/", &[]),
    ];
    for (path, want) in cases {
        let x = f(b"v", &Context::new().path(path.as_bytes()));
        assert_eq!(get(&x, "path_present"), 1.0, "{path}");
        assert_eq!(&on(&x, "file_"), want, "{path}");
    }
    assert_eq!(get(&f(b"v", &Context::new()), "path_present"), 0.0);
}

#[test]
fn provider_prefixes() {
    let p = |v: &str| get(&f(v.as_bytes(), &Context::new()), "provider_prefix");
    // AWS's documented example key id.
    assert_eq!(p("AKIAIOSFODNN7EXAMPLE"), 1.0);
    assert_eq!(p("ghp_0000example0000example0000example"), 1.0);
    assert_eq!(p("xoxb-EXAMPLE"), 1.0);
    // The prefix alone is not a key; case matters.
    assert_eq!(p("AKIA"), 0.0);
    assert_eq!(p("akiaiosfodnn7example"), 0.0);
    assert_eq!(p("example"), 0.0);
}

#[test]
fn formats() {
    let fmt = |v: &[u8]| on(&f(v, &Context::new()), "format_");
    assert_eq!(fmt(b"deadBEEF09"), ["format_hex", "format_base64", "format_base64url"]);
    assert_eq!(fmt(b"aGVsbG8="), ["format_base64", "format_base64url"]);
    assert_eq!(fmt(b"aGVsbG8"), ["format_base64", "format_base64url"]);
    assert_eq!(fmt(b"a+b/cQ=="), ["format_base64"]);
    assert_eq!(fmt(b"a-b_cQ"), ["format_base64url"]);
    // A length no base64 string has, too much padding, padding that does not end on 4, a gap.
    assert_eq!(fmt(b"abcdg"), Vec::<&str>::new());
    assert_eq!(fmt(b"ab==="), Vec::<&str>::new());
    assert_eq!(fmt(b"abcde=="), Vec::<&str>::new());
    assert_eq!(fmt(b"ab cd"), Vec::<&str>::new());
    assert_eq!(fmt(b"=="), Vec::<&str>::new());
    // {"alg":"none"} . {"sub":"x"} . (no signature)
    assert_eq!(fmt(b"eyJhbGciOiJub25lIn0.eyJzdWIiOiJ4In0."), ["format_jwt"]);
    assert_eq!(fmt(b"eyJhbGciOiJub25lIn0.eyJzdWIiOiJ4In0.c2ln"), ["format_jwt"]);
    assert_eq!(fmt(b"eyJhbGciOiJub25lIn0..c2ln"), Vec::<&str>::new());
    assert_eq!(fmt(b"abc.def.ghi"), Vec::<&str>::new());
    assert_eq!(fmt(b"eyJa.b.c.d"), Vec::<&str>::new());
    // A UUID is base64url-shaped too.
    assert_eq!(fmt(b"123e4567-e89b-12d3-a456-426614174000"), ["format_base64url", "format_uuid"]);
    assert_eq!(fmt(b"123e4567-e89b-12d3-a456-42661417400g"), ["format_base64url"]);
    assert_eq!(fmt(b"123e4567e89b-12d3-a456-4266141740000"), ["format_base64url"]);
    assert_eq!(fmt(b"-----BEGIN RSA PRIVATE KEY-----\nMIIB"), ["format_pem", "format_pem_private"]);
    assert_eq!(fmt(b"-----BEGIN CERTIFICATE-----"), ["format_pem"]);
    assert_eq!(fmt(b"-----BEGIN PRIVATE KEY"), Vec::<&str>::new(), "no closing dashes");
}

#[test]
fn the_toy_input_matches_the_toy_models_reading() {
    // The toy model (`toy.rs`) reads length, entropy and a known prefix: the same values come out
    // of the extractor under those names.
    let x = f(b"AKIAIOSFODNN7EXAMPLE", &Context::new());
    assert_eq!(get(&x, "len_bytes"), 20.0);
    assert_eq!(get(&x, "provider_prefix"), 1.0);
    assert!(get(&x, "entropy_bytes") > 3.0);
}

#[test]
fn fits_needs_the_names_in_order_and_the_tag() {
    let body = |names: &[&str], meta: &str| {
        let weights = vec!["0.0"; names.len()].join(",");
        let names = names.iter().map(|n| format!("{n:?}")).collect::<Vec<_>>().join(",");
        format!(
            r#"{{"format":1,"features":{},"input_precision":"f64","feature_names":[{names}],"margin_threshold":0.0,{meta}"model":{{"linear":{{"bias":0.0,"weights":[{weights}]}}}}}}"#,
            NAMES.len()
        )
    };
    let load = |text: String| {
        let id = crate::id_of(text.as_bytes(), &crate::Limits::default()).expect("valid");
        crate::load(text.as_bytes(), &id, &crate::Limits::default()).expect("loads")
    };
    let tagged = format!(r#""meta":{{"{META_KEY}":"{TAG}"}},"#);
    let m = load(body(NAMES, &tagged));
    assert!(fits(&m));
    // The vector decides through the model.
    let d = crate::Model::decide(&m, extract(b"value", &Context::new()).values()).expect("decides");
    assert_eq!(d.margin(), 0.0);
    assert!(!fits(&load(body(NAMES, ""))), "no tag");
    assert!(!fits(&load(body(NAMES, r#""meta":{"features":"tot-string-features-v0"},"#))), "another version");
    let mut swapped = NAMES.to_vec();
    swapped.swap(0, 1);
    assert!(!fits(&load(body(&swapped, &tagged))), "names out of order");
}
