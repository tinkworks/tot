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

/// The SHA-256 of [`spec`].
const SPEC_SHA256: &str = "5e6490e525a64ab007b32af42cba436afa02e61c6dcc467c9e8be13926717aaa";

/// The word, file and prefix lists, by name.
fn lists() -> [(&'static str, &'static [&'static str]); 21] {
    [
        ("secret_words", SECRET_WORDS),
        ("secret_qualifiers", SECRET_QUALIFIERS),
        ("key_words", KEY_WORDS),
        ("benign_words", BENIGN_WORDS),
        ("not_secret_before", NOT_SECRET_BEFORE),
        ("not_secret_after", NOT_SECRET_AFTER),
        ("auth_schemes", AUTH_SCHEMES),
        ("assignments", ASSIGNMENTS),
        ("env_names", ENV_NAMES),
        ("env_name_starts", ENV_NAME_STARTS),
        ("env_name_ends", ENV_NAME_ENDS),
        ("env_extensions", ENV_EXTENSIONS),
        ("env_paths", ENV_PATHS),
        ("lock_names", LOCK_NAMES),
        ("lock_extensions", LOCK_EXTENSIONS),
        ("key_extensions", KEY_EXTENSIONS),
        ("key_name_starts", KEY_NAME_STARTS),
        ("public_key_extensions", PUBLIC_KEY_EXTENSIONS),
        ("config_extensions", CONFIG_EXTENSIONS),
        ("code_extensions", CODE_EXTENSIONS),
        ("doc_extensions", DOC_EXTENSIONS),
    ]
}

/// One canonical description of everything that sets a feature's value apart from the code: the
/// tag, the names in order, the caps, every list, the alphabets and the thresholds, one per line.
/// A new list, cap, alphabet or threshold in features.rs goes in here too. The computations are
/// pinned by the golden feature bits (`features::bit_exact`).
fn spec() -> String {
    let mut out = format!("tag {TAG}\nversion {VERSION}\nmeta_key {META_KEY}\n");
    for n in NAMES {
        out.push_str(&format!("name {n}\n"));
    }
    for (tag, count) in TAGS {
        out.push_str(&format!("reads {tag} {count}\n"));
    }
    for (k, v) in [
        ("max_value", MAX_VALUE),
        ("max_name", MAX_NAME),
        ("max_prefix", MAX_PREFIX),
        ("max_path", MAX_PATH),
        ("max_surrounding", MAX_SURROUNDING),
        ("max_word", MAX_WORD),
        ("byte_symbols", BYTE_SYMBOLS),
        ("hex_symbols", HEX_SYMBOLS),
        ("base64_symbols", BASE64_SYMBOLS),
        ("base64_max_pad", BASE64_MAX_PAD),
        ("jwt_min_payload", JWT_MIN_PAYLOAD),
        ("word_min", WORD_MIN),
        ("word_max_consonants", WORD_MAX_CONSONANTS),
        ("max_tokenized", MAX_TOKENIZED),
        ("max_letter_run", MAX_LETTER_RUN),
        ("max_token", letters::MAX_TOKEN),
    ] {
        out.push_str(&format!("{k} {v}\n"));
    }
    for (k, list) in lists().into_iter().chain([("test_words", TEST_WORDS), ("provider_prefixes", PROVIDER_PREFIXES)]) {
        for e in list {
            out.push_str(&format!("{k} {e:?}\n"));
        }
    }
    out.push_str(&format!("letter_tokens {}\n", sha256(letters::LIST)));
    for (p, least) in SHAPED_PREFIXES {
        out.push_str(&format!("shaped_prefix {p:?} {least}\n"));
    }
    for (name, size) in DIGESTS {
        out.push_str(&format!("digest {name:?} {size}\n"));
    }
    for (k, bytes) in [
        ("base64_extra", BASE64_EXTRA),
        ("base64url_extra", BASE64URL_EXTRA),
        ("vowels", VOWELS),
        ("blanks", BLANKS),
        ("quotes", QUOTES),
        ("jwt_header_start", JWT_HEADER_START),
        ("pem_begin", PEM_BEGIN),
        ("pem_end", PEM_END),
        ("pem_private", PEM_PRIVATE),
        ("diff_marks", DIFF_MARKS),
        ("word_vowels", WORD_VOWELS),
        ("separators", SEPARATORS),
        ("part_ends", PART_ENDS),
        ("digest_joints", DIGEST_JOINTS),
        ("digest_gap", DIGEST_GAP),
        ("url_start", URL_START),
        ("url_ends", URL_ENDS),
    ] {
        out.push_str(&format!("{k} \"{}\"\n", bytes.escape_ascii()));
    }
    out
}

/// The SHA-256 of `text`, as hex.
fn sha256(text: &str) -> String {
    digest::digest(&digest::SHA256, text.as_bytes()).as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

/// A model trained on these features reads each value with the meaning the lists, caps,
/// alphabets and thresholds gave it, so changing any of them, not only a name, is a new version.
#[test]
fn the_spec_is_pinned() {
    let got = sha256(&spec());
    assert_eq!(
        got,
        SPEC_SHA256,
        "the feature spec changed (a name, list, cap, alphabet or threshold), so {TAG} models would read these values wrongly. \
         Bump VERSION and TAG, say what changed in docs/features.md, regenerate the golden feature bits, then update SPEC_SHA256. \
         The spec:\n{}",
        spec()
    );
    assert_eq!(TAG, format!("tot-string-features-v{VERSION}"));
}

#[test]
#[ignore = "prints SPEC_SHA256 for a deliberate change; see the_spec_is_pinned"]
fn print_the_spec_sha256() {
    println!("{}", sha256(&spec()));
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
    for (_, list) in lists().into_iter().chain([("test_words", TEST_WORDS), ("provider_prefixes", PROVIDER_PREFIXES)]) {
        assert!(list.windows(2).all(|w| w[0] < w[1]), "{list:?}");
    }
    assert!(SHAPED_PREFIXES.windows(2).all(|w| w[0].0 < w[1].0));
    for (p, _) in SHAPED_PREFIXES {
        assert!(PROVIDER_PREFIXES.contains(p), "{p} is not a provider prefix");
    }
}

/// `in_list` binary-searches its (sorted, lower-case) lists; it must agree with a linear scan,
/// in any case, on every list it searches.
#[test]
fn in_list_agrees_with_a_linear_scan() {
    for (name, list) in lists().into_iter().chain([("test_words", TEST_WORDS)]) {
        assert!(
            list.windows(2).all(|w| cmp_no_case(w[0].as_bytes(), w[1].as_bytes()) == std::cmp::Ordering::Less),
            "{name} sorted ignoring case"
        );
        let mut probes: Vec<Vec<u8>> = list.iter().map(|e| e.as_bytes().to_vec()).collect();
        probes.extend(list.iter().map(|e| e.to_ascii_uppercase().into_bytes()));
        probes.extend([Vec::new(), b"zzzz".to_vec(), b"a".to_vec(), b"tokenn".to_vec(), b"TOKENS".to_vec(), b"Token".to_vec()]);
        for probe in &probes {
            let want = list.iter().any(|e| probe.eq_ignore_ascii_case(e.as_bytes()));
            assert_eq!(in_list(list, probe), want, "{name} {probe:?}");
        }
    }
}

/// A JWT header must decode to a JSON object: an array or a string, even a valid one, is not one.
/// (No golden input can tell this apart — the `eyJ` start decodes to `{"`, so through `jwt_shape`
/// the decoded bytes begin with an object either way — so the function itself is pinned here.)
#[test]
fn a_jwt_header_decoding_to_a_non_object_is_no_object() {
    assert!(json_object(b"eyJhbGciOiJub25lIn0")); // {"alg":"none"}
    assert!(!json_object(b"WzEsMl0")); // [1,2]
    assert!(!json_object(b"ImFiIg")); // "ab"
    assert!(!json_object(b"eyJh")); // {"a (truncated)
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
        // Words run together, and digits after a word.
        ("SECRETKEY", [1.0, 1.0, 1.0, 0.0]),
        ("secretkey", [1.0, 1.0, 1.0, 0.0]),
        ("ACCESSTOKEN", [1.0, 1.0, 0.0, 0.0]),
        ("accesstoken", [1.0, 1.0, 0.0, 0.0]),
        ("privkey", [1.0, 1.0, 1.0, 0.0]),
        ("apikey", [1.0, 1.0, 1.0, 0.0]),
        ("API_KEY2", [1.0, 1.0, 1.0, 0.0]),
        ("apiKey2", [1.0, 1.0, 1.0, 0.0]),
        ("password1", [1.0, 1.0, 0.0, 0.0]),
        ("clientSecret", [1.0, 1.0, 0.0, 0.0]),
        // A qualifier alone, or before a word that is not secret, is not a secret.
        ("private", [1.0, 0.0, 0.0, 0.0]),
        ("public_key", [1.0, 0.0, 1.0, 0.0]),
        // Run-together words split only after a qualifier or a secret word, so `monkey` is no key.
        ("publickey", [1.0, 0.0, 0.0, 0.0]),
        ("monkey", [1.0, 0.0, 0.0, 0.0]),
        ("apiVersion", [1.0, 0.0, 0.0, 1.0]),
        ("clientId", [1.0, 0.0, 0.0, 1.0]),
        ("author", [1.0, 0.0, 0.0, 0.0]),
        ("compass", [1.0, 0.0, 0.0, 0.0]),
        ("md5", [1.0, 0.0, 0.0, 1.0]),
        // Counters and settings are not secrets, however secret their words sound.
        ("max_tokens", [1.0, 0.0, 0.0, 0.0]),
        ("TOKEN_TTL", [1.0, 0.0, 0.0, 0.0]),
        ("token_count", [1.0, 0.0, 0.0, 0.0]),
        ("token_limit", [1.0, 0.0, 0.0, 0.0]),
        ("token_ttl_seconds", [1.0, 0.0, 0.0, 0.0]),
        // The neighbor is compared without its trailing digits.
        ("max2_tokens", [1.0, 0.0, 0.0, 0.0]),
        ("token_ttl2", [1.0, 0.0, 0.0, 0.0]),
        // The longest word that a run-together secret starts with, and the longest it ends with.
        ("authorizationtoken", [1.0, 1.0, 0.0, 0.0]),
        ("apiauthorization", [1.0, 1.0, 0.0, 0.0]),
        // The exclusion is the exact neighboring word, not a word starting with it.
        ("maximum_token", [1.0, 1.0, 0.0, 0.0]),
        ("api_token", [1.0, 1.0, 0.0, 0.0]),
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
    // A setting's name in the prefix is not a secret either.
    assert_eq!(on(&pre("max_tokens = "), "prefix_"), ["prefix_assignment"]);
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
        // A public key is not a key file.
        ("/home/u/.ssh/id_rsa.pub", &[]),
        ("/home/u/.ssh/id_ed25519-cert.pub", &[]),
        // Credential stores and Terraform state hold secrets by design.
        ("/home/u/.npmrc", &["file_env"]),
        ("/home/u/.netrc", &["file_env"]),
        ("C:\\Users\\u\\_netrc", &["file_env"]),
        ("/home/u/.pypirc", &["file_env"]),
        ("/home/u/.git-credentials", &["file_env"]),
        ("/home/u/.aws/credentials", &["file_env"]),
        (".aws/credentials", &["file_env"]),
        ("C:\\Users\\u\\.AWS\\credentials", &["file_env"]),
        ("docs/credentials", &[]),
        ("my.aws/credentials", &[]),
        ("infra/terraform.tfstate", &["file_env"]),
        ("/home/u/.pgpass", &["file_env"]),
        ("/home/u/.kube/config", &["file_env"]),
        (".kube/config", &["file_env"]),
        ("infra/terraform.tfstate.backup", &["file_env"]),
        ("notes.backup", &[]),
        ("config/app.yaml", &["file_config"]),
        ("C:\\repo\\settings.json", &["file_config"]),
        ("src/main.rs", &["file_code"]),
        ("README.md", &["file_doc"]),
        ("src/__tests__/client.test.ts", &["file_code", "file_test_path"]),
        ("testdata/keys.txt", &["file_doc", "file_test_path"]),
        ("examples/config.toml", &["file_config", "file_test_path"]),
        ("Makefile", &[]),
        ("src/latest/contest.rs", &["file_code"]),
        // Path words split at case changes too.
        ("src/test/java/FooTest.java", &["file_code", "file_test_path"]),
        ("app/FooTest.java", &["file_code", "file_test_path"]),
        ("Sources/UserTests.swift", &["file_code", "file_test_path"]),
        ("src/Contest.java", &["file_code"]),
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
    // `sk-` starts ordinary words: it needs a key-shaped body of 32 bytes or more — base64url,
    // with a digit, an upper-case and a lower-case letter, and no hyphen runs.
    assert_eq!(p("sk-learn"), 0.0);
    assert_eq!(p("sk-learn-contributors-and-maintainers"), 0.0, "no digit");
    assert_eq!(p("sk-learn==1.5.2"), 0.0);
    assert_eq!(p("sk-9fK2xQ8mZp4Rt7Yw3Nb6Vc1Xa5Sd8Fg0Hj2"), 1.0);
    assert_eq!(p("sk-proj-9fK2xQ8mZp4Rt7Yw3Nb6Vc1Xa5Sd8Fg0Hj2"), 1.0);
    assert_eq!(p("sk-9fK2xQ8mZp4Rt7Yw3Nb6Vc1Xa5Sd8Fg0Hj--2"), 0.0, "a hyphen run");
    assert_eq!(p("sk-scikit-learn-2024-04-01-release-notes"), 0.0, "a slug: no upper-case letter");
    assert_eq!(p("sk-9fk2xq8mzp4rt7yw3nb6vc1xa5sd8fg0hj2"), 0.0, "no upper-case letter");
    assert_eq!(p("sk-9FK2XQ8MZP4RT7YW3NB6VC1XA5SD8FG0HJ2"), 0.0, "no lower-case letter");
    assert_eq!(p("sk-9fK2xQ8mZp4Rt7Yw3Nb6Vc1Xa5Sd8Fg0Hj 2"), 0.0, "a blank");
    // Stripe's test-key and Slack's and Google's prefixes.
    assert_eq!(p("rk_test_9fK2xQ8m"), 1.0);
    assert_eq!(p("xoxs-9fK2xQ8m"), 1.0);
    assert_eq!(p("ya29.a0AfH6SMx"), 1.0);
    // Other prefixes need only one byte after them.
    assert_eq!(p("sk_live_x"), 1.0);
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
    // The header must decode to a JSON object, and the payload be a plausible length.
    assert_eq!(fmt(b"eyJa.b.c"), Vec::<&str>::new());
    assert_eq!(fmt(b"eyJhbGciOiJub25lIn0.b.c"), Vec::<&str>::new(), "a one-byte payload");
    assert_eq!(fmt(b"eyJhbGciOiJub25lIn0.e30."), ["format_jwt"], "the payload `{{}}`");
    // `{"alg":"none"` with no closing brace.
    assert_eq!(fmt(b"eyJhbGciOiJub25lIg.eyJzdWIiOiJ4In0."), Vec::<&str>::new());
    // `["alg"]`: JSON, but not an object.
    assert_eq!(fmt(b"WyJhbGciXQ.eyJzdWIiOiJ4In0."), Vec::<&str>::new());
    // A part of a length no base64 string has.
    assert_eq!(fmt(b"eyJhbGciOiJub25lIn0.eyJzdWIiOiJ4In0.c2lnX"), Vec::<&str>::new());
    // A UUID is base64url-shaped too.
    assert_eq!(fmt(b"123e4567-e89b-12d3-a456-426614174000"), ["format_base64url", "format_uuid"]);
    assert_eq!(fmt(b"123e4567-e89b-12d3-a456-42661417400g"), ["format_base64url"]);
    assert_eq!(fmt(b"123e4567e89b-12d3-a456-4266141740000"), ["format_base64url"]);
    assert_eq!(fmt(b"-----BEGIN RSA PRIVATE KEY-----\nMIIB"), ["format_pem", "format_pem_private"]);
    assert_eq!(fmt(b"-----BEGIN CERTIFICATE-----"), ["format_pem"]);
    assert_eq!(fmt(b"-----BEGIN PRIVATE KEY"), Vec::<&str>::new(), "no closing dashes");
    assert_eq!(fmt(b"-----BEGIN -----"), Vec::<&str>::new(), "an empty label");
    assert_eq!(fmt(b"-----BEGIN    -----"), Vec::<&str>::new(), "a blank label");
    assert_eq!(fmt(b"-----BEGIN -----BEGIN EC PRIVATE KEY-----"), ["format_pem", "format_pem_private"], "the next header");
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
        let count = names.len();
        let weights = vec!["0.0"; count].join(",");
        let names = names.iter().map(|n| format!("{n:?}")).collect::<Vec<_>>().join(",");
        format!(
            r#"{{"format":1,"features":{count},"input_precision":"f64","feature_names":[{names}],"margin_threshold":0.0,{meta}"model":{{"linear":{{"bias":0.0,"weights":[{weights}]}}}}}}"#
        )
    };
    let load = |text: String| {
        let id = crate::id_of(text.as_bytes(), &crate::Limits::default()).expect("valid");
        crate::load(text.as_bytes(), &id, &crate::Limits::default()).expect("loads")
    };
    let tagged = format!(r#""meta":{{"{META_KEY}":"{TAG}"}},"#);
    let m = fits(load(body(NAMES, &tagged))).expect("fits");
    // The features decide through the model, and so does a candidate, the same.
    let ctx = Context::new().name(b"api_key");
    let d = m.evaluate(&extract(b"value", &ctx)).expect("decides");
    assert_eq!(d.margin(), 0.0);
    assert_eq!(m.margin(&extract(b"value", &ctx)), Ok(0.0));
    assert_eq!(crate::Model::decide(&m, &Candidate::new(b"value", &ctx)), Ok(d));
    assert_eq!(m.model().features(), NAMES.len());

    assert_eq!(fits(load(body(NAMES, ""))), Err(Unfit::Tag { expected: TAG, got: None }), "no tag");
    assert_eq!(
        fits(load(body(NAMES, r#""meta":{"features":"tot-string-features-v0"},"#))),
        Err(Unfit::Tag { expected: TAG, got: Some("tot-string-features-v0".into()) }),
        "another version"
    );
    let mut swapped = NAMES.to_vec();
    swapped.swap(0, 1);
    assert_eq!(
        fits(load(body(&swapped, &tagged))),
        Err(Unfit::Name { index: 0, expected: NAMES[0], got: Some(NAMES[1].into()) }),
        "names out of order"
    );
    assert_eq!(fits(load(body(&NAMES[1..], &tagged))), Err(Unfit::Count { expected: NAMES.len(), got: NAMES.len() - 1 }), "one short");

    // A model of an older version reads the start of the vector, and nothing after it.
    for (old, count) in [("tot-string-features-v2", 54), ("tot-string-features-v3", 60)] {
        let tagged = format!(r#""meta":{{"{META_KEY}":"{old}"}},"#);
        let names = names_of(old).expect("still read");
        let m = fits(load(body(names, &tagged))).expect("fits");
        assert_eq!((m.model().features(), m.margin(&extract(b"value", &ctx))), (count, Ok(0.0)));
        assert_eq!(fits(load(body(NAMES, &tagged))), Err(Unfit::Count { expected: count, got: NAMES.len() }), "version 4's names");
    }
    assert_eq!((names_of(TAG), names_of("tot-string-features-v1")), (Some(NAMES), None));
}

#[test]
fn words_and_parts_of_a_value() {
    for (value, want) in [
        ("", [0.0, 0.0, 0.0, 0.0]),
        ("src/main_test.rs", [8.0 / 16.0, 4.0, 4.0 / 16.0, 3.0 / 16.0]),
        // The mark of a diff's line is not part of the value.
        ("-src/main_test.rs", [8.0 / 16.0, 4.0, 4.0 / 16.0, 3.0 / 16.0]),
        ("fooBarBaz", [1.0, 3.0, 1.0, 0.0]),
        // Too short, no vowel, five consonants in a row, and cut by a digit.
        ("ab.xkcd.abcdfgh.to2go", [0.0, 0.0, 7.0 / 21.0, 3.0 / 21.0]),
        // Four consonants in a row are a word's.
        ("length", [1.0, 6.0, 1.0, 0.0]),
    ] {
        let x = f(value.as_bytes(), &Context::new());
        let got = ["value_word_ratio", "value_word_longest", "value_part_longest_ratio", "value_separator_ratio"].map(|n| get(&x, n));
        assert_eq!(got, want, "{value:?}");
    }
}

#[test]
fn letters_of_words_make_few_tokens() {
    for (value, letters, tokens) in [
        ("", 0, 0),
        ("0123-456", 0, 0),
        ("the", 3, 1),
        // The mark of a diff's line and the digits are no letters, and a token ends at them.
        ("+the7the", 6, 2),
        ("th3e", 3, 2),
        // `get`, `Element` in two, `N`, `ame`: nothing cuts at a case change, but few tokens go over one.
        ("getElementName", 14, 5),
        // `G`, `ET`, `E`, `LE`, `ME`, `NT`, `N`, `A`, `ME`.
        ("GETELEMENTNAME", 14, 9),
        ("qXzKwVjJ", 8, 8),
        // A run is cut at 32 letters, in the middle of a word here.
        (&["the"; 11].concat(), 33, 12),
    ] {
        let got = get(&f(value.as_bytes(), &Context::new()), "value_letters_per_token");
        assert_eq!(got, ratio(letters, tokens), "{value:?}");
    }
    // Letters past the cap aren't read.
    let long = ["the "; MAX_TOKENIZED / 4].concat() + "qXzKwVjJ";
    assert_eq!(get(&f(long.as_bytes(), &Context::new()), "value_letters_per_token"), 3.0);
}

/// Names and words make fewer tokens than any of 2,000 random strings of their lengths does.
#[test]
fn random_letters_make_more_tokens_than_words() {
    let per_token = |v: &[u8]| get(&f(v, &Context::new()), "value_letters_per_token");
    let words = ["max_connections_per_host", "org.example.internal.ConfigLoader", "requestTimeoutMilliseconds"];
    let least = words.iter().map(|w| per_token(w.as_bytes())).fold(f64::INFINITY, f64::min);
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<u8> = (0..1500u32)
        .flat_map(|i| digest::digest(&digest::SHA512, &i.to_le_bytes()).as_ref().to_vec())
        .map(|b| alphabet[usize::from(b & 63)])
        .collect();
    let short = bytes.as_chunks::<24>().0.iter().take(2000).map(|v| per_token(v));
    let long = bytes.as_chunks::<33>().0.iter().take(2000).map(|v| per_token(v));
    let most = short.chain(long).fold(0.0, f64::max);
    assert!(most < least, "{most} is not under {least}");
}

#[test]
fn a_url_may_hold_a_password() {
    for (prefix, value, want) in [
        ("", "postgres://user:pw@host/db", 1.0),
        ("", "+redis://:pw@host", 1.0),
        ("", "url=https://user:p@w@host?x", 1.0),
        ("", "https://host/a:b@c", 0.0),
        ("", "https://host:80/x@y", 0.0),
        ("", "https://user@host", 0.0),
        ("", "https://user:@host", 0.0),
        ("", "git@host:user/repo", 0.0),
        ("", "://", 0.0),
        ("", "", 0.0),
        // The value is the password.
        ("url: postgres://user:", "pw", 1.0),
        ("see https://host/ and redis://:", "8pw", 1.0),
        ("url: postgres://user:", "p/w", 1.0),
        ("http://localhost:", "8080/some/path", 0.0),
        ("http://localhost:", "8080", 0.0),
        ("http://localhost:", "", 0.0),
        ("http://host/a:", "pw", 0.0),
        ("https://user:pw@host:", "pw", 0.0),
        ("http://host: ", "pw", 0.0),
        ("key: ", "pw", 0.0),
    ] {
        assert_eq!(
            get(&f(value.as_bytes(), &Context::new().prefix(prefix.as_bytes())), "value_url_password"),
            want,
            "{prefix:?} {value:?}"
        );
    }
}

#[test]
fn a_digest_is_named_and_as_long_as_its_name_says() {
    let named = |prefix: &str, value: &str| get(&f(value.as_bytes(), &Context::new().prefix(prefix.as_bytes())), "value_named_digest");
    let (hex, padded, bare) = ("0f".repeat(32), format!("{}=", "aB3".repeat(14) + "x"), "aB3".repeat(14) + "x");
    for (prefix, value) in [
        ("sha256: ", hex.clone()),
        ("  \"sha256\": \"", padded.clone()),
        ("x-SHA-256=", bare.clone()),
        ("", format!("sha256-{padded}")),
        ("", format!("+sha256:{hex}")),
        ("example.org/m v1.0.0 ", format!("h1:{padded}")),
        ("md5(x) = md5:", "0f".repeat(16)),
        ("\"sha512\": \"", "aB3/".repeat(21) + "ab=="),
    ] {
        assert_eq!(named(prefix, &value), 1.0, "{prefix:?} {}", value.len());
    }
    for (prefix, value) in [
        ("", hex.clone()),
        ("token: ", hex.clone()),
        ("sha512: ", hex.clone()),
        ("mysha256: ", hex.clone()),
        ("sha256", hex.clone()),
        ("sha256: ", format!("{hex}0")),
        ("sha256: ", "aB3_".repeat(9)),
        ("sha256: ", padded.replace('=', "==")),
        ("sha256: ", format!("{}!", &bare[1..])),
        ("", format!("sha256{hex}")),
        ("sha256: ", String::new()),
    ] {
        assert_eq!(named(prefix, &value), 0.0, "{prefix:?} {}", value.len());
    }
}

/// A candidate keeps only what is read, and gives the same features as the input it came from.
#[test]
fn a_candidate_gives_the_features_of_its_input() {
    let long = |b: u8, n: usize| vec![b; n];
    let mut name = b"api_key".to_vec();
    name.extend(long(b'x', MAX_NAME));
    let mut path = long(b'a', MAX_PATH);
    path.extend(b"/.env");
    let mut surrounding = long(b' ', MAX_SURROUNDING);
    surrounding.extend(b"secret");
    let prefix = [b"password = \"".as_slice(), &long(b' ', MAX_PREFIX)].concat();
    let ctx = Context::new().name(&name).prefix(&prefix).path(&path).surrounding(&surrounding);
    for value in [Vec::new(), b"AKIAIOSFODNN7EXAMPLE".to_vec(), long(b'z', MAX_VALUE), long(b'z', MAX_VALUE + 1), long(b'z', 3 * MAX_VALUE)]
    {
        let c = Candidate::new(&value, &ctx);
        assert_eq!(c.features(), extract(&value, &ctx), "{}", value.len());
        assert!(c.value.len() <= MAX_VALUE + 1);
    }
    let c = Candidate::new(b"v", &ctx);
    assert_eq!((c.name.len(), c.prefix.len(), c.path.len(), c.surrounding.len()), (MAX_NAME, MAX_PREFIX, MAX_PATH, MAX_SURROUNDING));
}
