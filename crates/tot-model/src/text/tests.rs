//! Values worked out by hand for each rule of docs/features.md#text, the refusals of `fits` and of
//! the loader, and the pin of the specification.

use ring::digest;

use super::*;
use crate::{Limits, LoadError, id_of, load};

/// A format-2 text model over `terms`, with their IDFs and weights, bias 0 and threshold 0.
pub(super) fn text_model_json(terms: &[&str], idf: &[f64], weights: &[f64], tag: &str, precision: &str) -> String {
    let list = |v: &[f64]| v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(",");
    let names = terms.iter().map(|t| serde_json::to_string(t).expect("name")).collect::<Vec<_>>().join(",");
    format!(
        r#"{{"format":2,"features":{},"input_precision":"{precision}","feature_names":[{names}],"margin_threshold":0.0,"meta":{{"features":"{tag}"}},"text":{{"idf":[{}]}},"model":{{"linear":{{"bias":0.0,"weights":[{}]}}}}}}"#,
        terms.len(),
        list(idf),
        list(weights)
    )
}

fn loaded(text: &str) -> Result<LoadedModel, LoadError> {
    let id = id_of(text.as_bytes(), &Limits::default())?;
    load(text.as_bytes(), &id, &Limits::default())
}

pub(super) fn model(terms: &[&str], idf: &[f64], weights: &[f64]) -> TextModel {
    model_of(Version::V1, terms, idf, weights)
}

pub(super) fn model_of(version: Version, terms: &[&str], idf: &[f64], weights: &[f64]) -> TextModel {
    fits(loaded(&text_model_json(terms, idf, weights, version.tag(), "f64")).expect("loads")).expect("fits")
}

fn counts(text: &str) -> Vec<(String, u32)> {
    terms(text.as_bytes()).expect("utf-8").counts().iter().map(|(t, c)| (t.clone(), *c)).collect()
}

fn has(text: &str, term: &str) -> u32 {
    terms(text.as_bytes()).expect("utf-8").counts().get(term).copied().unwrap_or(0)
}

/// `ab` is ` ab ` once normalized: two 3-grams, one 4-gram, no 5-gram, one word.
#[test]
fn a_short_text_gives_exactly_these_terms() {
    let want: Vec<(String, u32)> =
        [("c: ab", 1), ("c: ab ", 1), ("c:ab ", 1), ("w:ab", 1)].iter().map(|(t, c)| ((*t).to_owned(), *c)).collect();
    assert_eq!(counts("ab"), want);
    assert_eq!(counts(""), Vec::new());
    assert_eq!(counts(" \n\t\u{a0}"), Vec::new(), "only spaces leave nothing");
}

#[test]
fn only_ascii_letters_are_lowercased() {
    assert_eq!(has("FREE Free", "w:free"), 2);
    assert_eq!(has("Été", "w:Été"), 1, "non-ASCII letters keep their case");
    assert_eq!(has("Été", "w:été"), 0);
    assert_eq!(has("ＦＲＥＥ", "w:ＦＲＥＥ"), 1, "no compatibility mapping: fullwidth stays fullwidth");
}

#[test]
fn invisible_code_points_are_removed_and_spaces_and_controls_are_one_space() {
    assert_eq!(has("fr\u{200b}e\u{ad}e", "w:free"), 1);
    assert_eq!(has("\u{feff}free\u{2060}", "w:free"), 1);
    for sep in ["\u{a0}", "\u{3000}", "\u{2028}", "\u{0}", "\u{7f}", "\u{85}", "\r\n", " \t  "] {
        let t = format!("a{sep}b");
        assert_eq!((has(&t, "c: a "), has(&t, "c:a b"), has(&t, "w:a"), has(&t, "w:b")), (1, 1, 1, 1), "{sep:?}");
    }
}

#[test]
fn words_split_at_ascii_punctuation_and_long_words_give_no_word_term() {
    assert_eq!((has("snake_case-word's", "w:snake"), has("snake_case-word's", "w:case"), has("snake_case-word's", "w:s")), (1, 1, 1));
    assert_eq!(has("naïve café", "w:naïve"), 1, "non-ASCII code points are word characters");
    let long = "a".repeat(MAX_WORD);
    assert_eq!(has(&long, &format!("w:{long}")), 1, "a word of exactly the cap is a term");
    let longer = "a".repeat(MAX_WORD + 1);
    assert_eq!(has(&longer, &format!("w:{longer}")), 0);
    assert_eq!(has(&longer, "c:aaa"), u32::try_from(MAX_WORD - 1).expect("small"), "its n-grams still count");
}

#[test]
fn urls_give_a_mark_and_a_host_and_leave_the_text() {
    let t = "See https://User@WWW.Example.com.:8080/path?q=1#f and [docs](http://docs.example.org/a) or www.shop.test.";
    assert_eq!(has(t, URL_MARK), 3);
    assert_eq!(has(t, "h:example.com"), 1);
    assert_eq!(has(t, "h:docs.example.org"), 1);
    assert_eq!(has(t, "h:shop.test"), 1, "a trailing dot is not part of the host");
    assert_eq!(has(t, "w:path"), 0, "a URL's words are not words of the text");
    assert_eq!(has(t, "w:docs"), 1, "the link text is");
    assert_eq!(has("foohttp://x.y", URL_MARK), 0, "a URL starts after a non-alphanumeric");
    assert_eq!(has("http://", URL_MARK), 1);
    assert_eq!(has("http://", "h:"), 0, "no host, no host term");
    let long = format!("http://{}.com", "a".repeat(MAX_HOST));
    assert_eq!(terms(long.as_bytes()).expect("utf-8").counts().keys().filter(|t| t.starts_with(HOST)).count(), 0);
}

/// Found by `props::assembled_texts_give_valid_terms_and_unit_vectors`: only one leading `www.`
/// is removed, so `www.www.free` has the host `www.free`, and `fits` must accept that term, which
/// it once refused as a host that still starts with `www.`.
#[test]
fn a_host_left_starting_with_www_is_a_term_fits_accepts() {
    assert_eq!(has("www.www.Free", "h:www.free"), 1);
    let text = text_model_json(&["h:www.free"], &[1.0], &[1.0], TAG, "f64");
    assert!(fits(loaded(&text).expect("loads")).is_ok());
}

#[test]
fn code_fence_lines_are_marked_and_taken_out_and_code_stays_text() {
    let t = "Try:\n```rust\nlet x = 1;\n```\n   ~~~\n    ```\n``";
    assert_eq!(has(t, FENCE_MARK), 3, "two backtick fences and one tilde fence; four spaces or two backticks are not");
    assert_eq!(has(t, "w:rust"), 0, "a fence's info string is part of the fence line");
    assert_eq!(has(t, "w:let"), 1);
}

/// Text a reader sees is read: inline code of three backticks is not a fence, and a lone CR ends a
/// line, so a fence line cannot swallow the lines after it.
#[test]
fn a_fence_line_hides_no_text_a_reader_sees() {
    for t in ["```free money```", "``` free money http://a.example ```", "~~~\rfree money", "```rust\rfree money\r```"] {
        assert_eq!((has(t, "w:free"), has(t, "w:money")), (1, 1), "{t:?}");
    }
    assert_eq!(has("```free money```", FENCE_MARK), 0);
    assert_eq!(has("~~~ a`b\n```rust\r\nx\r\n```", FENCE_MARK), 3, "a tilde fence may have a backtick; CRLF ends one line");
}

#[test]
fn a_host_is_the_urls_own_without_the_punctuation_after_it() {
    let t = "www.good.example/r?u=http://evil.example/x";
    assert_eq!((has(t, "h:good.example"), has(t, "h:evil.example")), (1, 0));
    let t = "http://a.example, **http://a.example** http://a.example! http://a.example";
    assert_eq!(has(t, "h:a.example"), 4);
}

#[test]
fn bytes_past_the_cap_are_not_read_and_a_cut_character_is_dropped() {
    let mut t = "a".repeat(MAX_TEXT - 1);
    t.push('é');
    let cut = terms(t.as_bytes()).expect("the cut character is dropped, not refused");
    assert!(cut.truncated());
    assert_eq!(cut.counts().get(&format!("w:{}", "a".repeat(MAX_TEXT - 1))), None, "too long a word");
    assert_eq!(cut, terms(&t.as_bytes()[..MAX_TEXT - 1]).map(|x| Terms { truncated: true, ..x }).expect("utf-8"));
    let mut past = "a".repeat(MAX_TEXT).into_bytes();
    past.extend(b"\xff\xfe");
    assert!(terms(&past).expect("not read").truncated());
}

#[test]
fn text_that_is_not_utf8_is_refused() {
    assert_eq!(terms(b"ok \xff"), Err(EvalError::NotUtf8 { valid_up_to: 3 }));
    let m = model(&["w:ok"], &[1.0], &[1.0]);
    assert_eq!(m.extract(b"ok \xc3("), Err(EvalError::NotUtf8 { valid_up_to: 3 }));
    assert_eq!(m.decide(b"\xff"), Err(EvalError::NotUtf8 { valid_up_to: 0 }));
}

/// Two terms once each with IDFs 3 and 4: `(3, 4) / 5`. One term: exactly 1.
#[test]
fn values_are_tf_idf_divided_by_the_l2_norm() {
    let m = model(&["w:a", "w:b", "w:c"], &[3.0, 4.0, 1.0], &[1.0, 1.0, 1.0]);
    let x = m.extract(b"a b").expect("utf-8");
    assert_eq!(x.values(), &[3.0 / 5.0, 4.0 / 5.0, 0.0]);
    assert_eq!(x.matched(), 2);
    assert_eq!(m.extract(b"c").expect("utf-8").values(), &[0.0, 0.0, 1.0]);
    assert_eq!(m.extract(b"zzz").expect("utf-8").values(), &[0.0, 0.0, 0.0]);
}

/// A term seen 4 times weighs `1 + ln 4`, not 4: with IDF 1 beside a term seen once, the values
/// are `(1 + ln 4, 1)` over their norm.
#[test]
fn term_frequency_is_sublinear() {
    let m = model(&["w:a", "w:b"], &[1.0, 1.0], &[1.0, 1.0]);
    let tf = 1.0 + ln(4.0);
    let norm = (tf * tf + 1.0).sqrt();
    assert_eq!(m.extract(b"a a a a b").expect("utf-8").values(), &[tf / norm, 1.0 / norm]);
}

#[test]
fn a_text_with_no_known_term_is_refused_not_scored() {
    let m = model(&["w:free"], &[1.0], &[2.0]);
    assert_eq!(m.evaluate(b"hello there").map(|d| d.margin), Err(EvalError::NoKnownTerms));
    assert_eq!(m.evaluate(b"").map(|d| d.margin), Err(EvalError::NoKnownTerms));
    assert_eq!(m.evaluate(b"free").map(|d| d.margin), Ok(2.0));
}

/// The drivers of a decision are named by the terms that moved it, most first.
#[test]
fn explanations_name_the_terms_that_moved_the_score() {
    let m = model(&["c:fre", "h:example.com", "w:free", "w:hello"], &[1.0, 2.0, 1.0, 1.0], &[0.5, 3.0, 1.0, -0.25]);
    let d = m.decide(b"Free hello at https://example.com").expect("decide");
    let named: Vec<(&str, f64)> = d
        .drivers(3)
        .iter()
        .map(|dr| {
            let value = if let crate::Driver::Contribution { value, .. } = dr { *value } else { f64::NAN };
            (m.model().feature_name(usize::try_from(dr.feature()).expect("index")).expect("name"), value)
        })
        .collect();
    assert_eq!(named.iter().map(|(n, _)| *n).collect::<Vec<_>>(), ["h:example.com", "w:free", "c:fre"]);
    assert!(named.iter().all(|(_, c)| *c > 0.0));
}

#[test]
fn fits_refuses_a_model_of_other_features() {
    let ok = text_model_json(&["w:a"], &[1.0], &[1.0], TAG, "f64");
    assert!(fits(loaded(&ok).expect("loads")).is_ok());
    let other = text_model_json(&["w:a"], &[1.0], &[1.0], "tot-text-features-v2", "f64");
    assert!(matches!(fits(loaded(&other).expect("loads")), Err(Unfit::Tag { .. })));
    let f32 = text_model_json(&["w:a"], &[1.0], &[1.0], TAG, "f32");
    assert_eq!(fits(loaded(&f32).expect("loads")).err(), Some(Unfit::Precision));
    let plain = format!(
        r#"{{"format":1,"features":1,"input_precision":"f64","feature_names":["w:a"],"margin_threshold":0.0,"meta":{{"features":"{TAG}"}},"model":{{"linear":{{"bias":0.0,"weights":[1.0]}}}}}}"#
    );
    assert_eq!(fits(loaded(&plain).expect("loads")).err(), Some(Unfit::NotText));
    let long_word = format!("w:{}", "a".repeat(MAX_WORD + 1));
    let long_host = format!("h:{}", "a".repeat(MAX_HOST + 1));
    for bad in [
        "a",
        "w:",
        "w:Free",
        "w:a b",
        "w:a_b",
        long_word.as_str(),
        "c:ab",
        "c:abcdef",
        "c:ABC",
        "c:a  b",
        "c:a\u{200b}b",
        "h:",
        "h:a.com.",
        "h:a.com,",
        "h:a.com/x",
        "h:A.com",
        long_host.as_str(),
        "m:link",
        "x:abc",
    ] {
        let text = text_model_json(&[bad], &[1.0], &[1.0], TAG, "f64");
        assert!(matches!(fits(loaded(&text).expect("loads")), Err(Unfit::Term { index: 0, .. })), "{bad:?}");
    }
    for good in ["w:été", "c: ab", "c:a b", "c:€uro", "h:xn--bcher-kva.example", "m:url", "m:code_fence"] {
        let text = text_model_json(&[good], &[1.0], &[1.0], TAG, "f64");
        assert!(fits(loaded(&text).expect("loads")).is_ok(), "{good:?}");
    }
}

fn load_err(text: &str) -> String {
    loaded(text).expect_err(text).to_string()
}

#[test]
fn the_loader_refuses_a_text_block_that_breaks_the_format() {
    let ok = text_model_json(&["w:a", "w:b"], &[1.0, 2.0], &[1.0, 1.0], TAG, "f64");
    assert!(load_err(&ok.replace(r#""format":2"#, r#""format":1"#)).contains("text: needs format 2"));
    let no_text = ok.replace(r#""text":{"idf":[1.0,2.0]},"#, "");
    assert!(load_err(&no_text).contains("text: is required in format 2"));
    assert!(loaded(&no_text.replace(r#""format":2"#, r#""format":1"#)).is_ok(), "the same model without IDFs is format 1");
    assert!(load_err(&ok.replace("[1.0,2.0]", "[1.0]")).contains("text.idf: has 1 values for 2 features"));
    for bad in ["0.0", "-1.0", "1e-7", "1000001.0"] {
        assert!(load_err(&ok.replace("[1.0,2.0]", &format!("[1.0,{bad}]"))).contains("text.idf[1]: must be from"), "{bad}");
    }
    assert!(loaded(&ok.replace("[1.0,2.0]", "[1e-6,1e6]")).is_ok(), "the bounds are inclusive");
    let unnamed = ok.replace(r#""feature_names":["w:a","w:b"],"#, "");
    assert!(load_err(&unnamed).contains("feature_names: are required with a text block"));
    assert!(load_err(&ok.replace(r#""idf""#, r#""df""#)).contains("unknown field"));
    let small = Limits { max_vocabulary: 1, ..Limits::default() };
    assert_eq!(id_of(ok.as_bytes(), &small), Err(LoadError::TooLarge { what: "vocabulary", limit: 1 }));
    assert_eq!(Limits::default().max_vocabulary, 32_768);
    assert_eq!(id_of(br#"{"format":3}"#, &Limits::default()), Err(LoadError::UnsupportedFormat { found: 3 }));
}

/// The `text` block is part of the canonical form, after `meta`, so the IDFs are part of the id.
#[test]
fn the_idf_weights_are_part_of_the_canonical_form_and_the_id() {
    let m = loaded(&text_model_json(&["w:a"], &[1.5], &[1.0], TAG, "f64")).expect("loads");
    let canonical = String::from_utf8(m.canonical()).expect("utf-8");
    assert!(canonical.contains(r#""meta":{"features":"tot-text-features-v1"},"text":{"idf":[1.5e0]},"model":"#), "{canonical}");
    assert_eq!(loaded(&canonical).expect("the canonical form loads").id(), m.id());
    let other = loaded(&text_model_json(&["w:a"], &[2.5], &[1.0], TAG, "f64")).expect("loads");
    assert_ne!(other.id(), m.id());
    assert_eq!(m.idf(), Some(&[1.5][..]));
}

/// Every input that sets a term or a value: the tag, the caps, the prefixes, the marks and every
/// list. Changing one is a new [`VERSION`]: bump it and [`TAG`], then this hash.
#[test]
fn the_spec_is_pinned() {
    let chars = |l: &[char]| l.iter().map(|c| format!("{:x}", u32::from(*c))).collect::<Vec<_>>().join(",");
    let spec = format!(
        "{TAG}\nversion {VERSION}\nmax_text {MAX_TEXT}\nngrams {NGRAM_MIN}..={NGRAM_MAX}\nmax_word {MAX_WORD}\nmax_host {MAX_HOST}\n\
         prefixes {WORD} {NGRAM} {HOST} {MARK}\nmarks {URL_MARK} {FENCE_MARK}\nignored {}\nspaces {}\ncontrols 0-1f,7f-9f\n\
         url_starts {}\nurl_ends {}\nhost_ends {}\nfence {} indent {FENCE_INDENT} len {FENCE_LEN}\n\
         idf {:e}..={:e}\ntf 1+ln\nnorm l2 in vocabulary order\n",
        chars(IGNORED),
        chars(SPACES),
        URL_STARTS.join(","),
        chars(URL_ENDS),
        chars(HOST_ENDS),
        chars(FENCE_CHARS),
        crate::MIN_IDF,
        crate::MAX_IDF,
    );
    let hash: String = digest::digest(&digest::SHA256, spec.as_bytes()).as_ref().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        hash, "71cf5a83f57335babb02dfc6ed4ba762dcf9d279de53096c37ef0d28daf6454a",
        "the text features changed: bump VERSION and TAG, then this hash\n{spec}"
    );
    for list in [IGNORED, SPACES, URL_ENDS, HOST_ENDS, FENCE_CHARS] {
        assert!(list.is_sorted(), "{list:?}");
    }
    assert!(URL_STARTS.is_sorted());
}

fn has_v2(text: &str, term: &str) -> u32 {
    terms_of(Version::V2, text.as_bytes()).expect("utf-8").counts().get(term).copied().unwrap_or(0)
}

/// What version 1 leaves apart, version 2 reads as one word: compatibility forms, any capital, and a
/// letter with its mark apart or not.
#[test]
fn version_2_reads_compatibility_forms_and_capitals_as_the_plain_word() {
    for (text, word) in [
        ("ＦＲＥＥ", "w:free"),
        ("\u{1d405}\u{1d42b}\u{1d41e}\u{1d41e}", "w:free"),
        ("ⓕⓡⓔⓔ", "w:free"),
        ("Été", "w:été"),
        ("E\u{301}te\u{301}", "w:été"),
        ("БЕСПЛАТНО", "w:бесплатно"),
        ("Straße STRASSE", "w:strasse"),
        ("ﬁx", "w:fix"),
        ("e\u{200b}\u{301}", "w:é"),
    ] {
        assert!(has_v2(text, word) > 0, "{text}");
        assert_eq!(has(text, word), u32::from(text.contains("STRASSE")), "version 1 is as it was: {text}");
    }
    assert_eq!(has_v2("Straße STRASSE", "w:strasse"), 2);
}

/// The rules after normalization see its result: a URL in fullwidth letters is a URL, and a
/// compatibility form that holds a space separates words. A code fence is what Markdown reads as one.
#[test]
fn version_2_normalizes_before_urls_and_words_and_after_fences() {
    let t = "ｈｔｔｐｓ：／／Ｗｗｗ．Shop．example／win";
    assert_eq!((has_v2(t, URL_MARK), has_v2(t, "h:shop.example")), (1, 1));
    assert_eq!(has(t, URL_MARK), 0);
    assert_eq!((has_v2("a\u{a8}b", "w:a"), has_v2("a\u{a8}b", "w:\u{308}b")), (1, 1), "U+00A8 is a space and a mark");
    assert_eq!((has_v2("｀｀｀", FENCE_MARK), has_v2("```\nＦree\n```", FENCE_MARK)), (0, 2));
}

#[test]
fn a_version_2_model_reads_text_by_its_own_rules() {
    let m = model_of(Version::V2, &["w:free"], &[1.0], &[2.0]);
    assert_eq!(m.version(), Version::V2);
    assert_eq!(m.evaluate("ＦＲＥＥ".as_bytes()).map(|d| d.margin), Ok(2.0));
    let m = model(&["w:free"], &[1.0], &[2.0]);
    assert_eq!(m.version(), Version::V1);
    assert_eq!(m.evaluate("ＦＲＥＥ".as_bytes()).map(|d| d.margin), Err(EvalError::NoKnownTerms));
}

#[test]
fn fits_refuses_a_term_version_2_cannot_give() {
    let fit = |term: &str| fits(loaded(&text_model_json(&[term], &[1.0], &[1.0], TAG_V2, "f64")).expect("loads"));
    for bad in ["w:Été", "w:ＦＲＥＥ", "w:e\u{301}", "c:ﬁx", "w:straße", "w:Free", "h:ｓhop.example"] {
        assert!(matches!(fit(bad), Err(Unfit::Term { index: 0, .. })), "{bad:?}");
    }
    // An n-gram may start with the mark of the letter before it.
    for good in ["w:été", "c:\u{308} a", "h:shop.example", "m:url", "m:code_fence"] {
        assert!(fit(good).is_ok(), "{good:?}");
    }
}

#[test]
fn a_tag_names_its_version() {
    for v in Version::ALL {
        assert_eq!(Version::from_tag(v.tag()), Some(*v));
    }
    for other in ["", "tot-text-features-v2", "tot-text-features-v2+unicode-17.0"] {
        assert_eq!(Version::from_tag(other), None, "{other}");
    }
}
