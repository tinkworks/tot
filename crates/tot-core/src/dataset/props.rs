//! Property tests (tear-pbt): dataset parsing never panics and keeps its invariants, parsed
//! examples round-trip through the canonical form under the same version id, and the version
//! id covers the manifest header and the examples. A failure prints a
//! `PBT_REPLAY=tpbt2_...` line that replays it.

use std::collections::{BTreeMap, BTreeSet};

use tear_pbt::prelude::*;
use tear_pbt::property;

use super::{Example, Examples, Limits, Manifest, Provenance, canonical, parse_examples, version_id};

fn labels() -> Vec<String> {
    vec!["ham".to_owned(), "spam".to_owned()]
}

fn manifest() -> Manifest {
    Manifest {
        format: 1,
        name: "props".to_owned(),
        version: "1".to_owned(),
        description: String::new(),
        labels: labels(),
        provenance: Provenance {
            source: "props".to_owned(),
            synthetic: true,
            license: "CC0-1.0".to_owned(),
            labeled_by: "props".to_owned(),
            created: "2026-12-15".to_owned(),
        },
        schema: None,
        examples: Examples {
            file: "examples.jsonl".to_owned(),
            count: 0,
            id: "sha256:0000000000000000000000000000000000000000000000000000000000000000".to_owned(),
        },
    }
}

/// Arbitrary bytes: both parsers return or refuse, never panic; what parses keeps the
/// invariants the loader promises (bounded count, unique non-empty ids, known labels).
#[test]
fn any_bytes_parse_or_refuse_without_panicking() {
    let labels = labels();
    property(gens::bytes_len(0..=4096), |cx, bytes: Vec<u8>| {
        for limits in [Limits::default(), Limits { max_examples: 4, max_line_bytes: 64, ..Limits::default() }] {
            match parse_examples(&bytes, &labels, &limits) {
                Ok(examples) => {
                    prop_assert!(examples.len() <= limits.max_examples);
                    let mut ids = BTreeSet::new();
                    for ex in &examples {
                        prop_assert!(!ex.id.is_empty());
                        prop_assert!(labels.contains(&ex.label));
                        prop_assert!(ids.insert(ex.id.clone()), "ids are unique");
                    }
                    cx.collect("parsed");
                }
                Err(_) => cx.collect("refused"),
            }
        }
        if let Ok(text) = std::str::from_utf8(&bytes) {
            let _ = Manifest::parse(text, &Limits::default());
        }
    })
    .check();
}

/// JSON-lines pieces that reach the parser's branches (duplicates, unknown labels, blank
/// lines, invalid UTF-8, missing fields), which random bytes almost never assemble.
const PIECES: &[&[u8]] = &[
    b"{\"id\":\"e1\",\"input\":\"hello\",\"label\":\"ham\"}\n",
    b"{\"id\":\"e2\",\"input\":\"win\",\"label\":\"spam\",\"meta\":{\"source\":\"code\"}}\n",
    b"{\"id\":\"e1\",\"input\":\"dup\",\"label\":\"ham\"}\n",
    b"{\"id\":\"e3\",\"input\":\"x\",\"label\":\"nope\"}\n",
    b"\n",
    b"{\"id\":\"e4\",\"input\":\"no-newline\",\"label\":\"spam\"}",
    b"not json\n",
    b"{\"id\":\"\",\"input\":\"x\",\"label\":\"ham\"}\n",
    b"{\"id\":\"e5\",\"input\":\"\xff\",\"label\":\"ham\"}\n",
    b"{\"id\":\"e6\",\"input\":\"\xc3\xa9\xc3\xa9\",\"label\":\"ham\"}\n",
    b"{\"input\":\"x\",\"label\":\"ham\"}\n",
    b"{\"id\":\"e7\",\"input\":\"x\",\"label\":\"ham\",\"extra\":1}\n",
];

fn assemble(picks: &[u64]) -> Vec<u8> {
    picks.iter().flat_map(|i| PIECES[usize::try_from(*i).unwrap_or(0).checked_rem(PIECES.len()).unwrap_or(0)].iter().copied()).collect()
}

/// What parses re-parses from its canonical form to the same examples, under the same
/// version id (the `dataset_parse` fuzz target's oracle, as a property).
#[test]
fn assembled_lines_round_trip_through_the_canonical_form() {
    let labels = labels();
    let m = manifest();
    property(gens::vec(gens::u64_range(0..=u64::MAX), 0..=8), |cx, picks: Vec<u64>| {
        let bytes = assemble(&picks);
        match parse_examples(&bytes, &labels, &Limits::default()) {
            Ok(examples) => {
                match parse_examples(&canonical(&examples), &labels, &Limits::default()) {
                    Ok(again) => {
                        prop_assert_eq!(&again, &examples);
                        prop_assert_eq!(version_id(&m, &again), version_id(&m, &examples));
                    }
                    Err(e) => prop_assert!(false, "the canonical form is refused: {e}"),
                }
                cx.collect("round-tripped");
            }
            Err(_) => cx.collect("refused"),
        }
    })
    .check();
}

/// The version id is deterministic, well-formed, and moves when the header or any example
/// (input or meta) moves.
#[test]
fn the_version_id_covers_the_header_and_the_examples() {
    let m = manifest();
    let row = gens::tuple((gens::string().max_len(24), gens::usize_range(0..=1)));
    property(gens::vec(row, 0..=6), |cx, rows: Vec<(String, usize)>| {
        let examples: Vec<Example> = rows
            .iter()
            .enumerate()
            .map(|(i, (input, pick))| Example {
                id: format!("e{i}"),
                input: Some(input.clone()),
                record: None,
                label: if *pick == 0 { "ham" } else { "spam" }.to_owned(),
                meta: BTreeMap::new(),
            })
            .collect();
        let id = version_id(&m, &examples);
        prop_assert_eq!(version_id(&m, &examples), id, "deterministic");
        prop_assert!(
            id.strip_prefix("sha256:")
                .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())),
            "{id}"
        );
        let mut other_header = m.clone();
        other_header.version = "2".to_owned();
        prop_assert_ne!(version_id(&other_header, &examples), id, "the header is covered");
        if let Some(first) = examples.first() {
            let mut by_input = examples.clone();
            by_input[0].input = Some(format!("{}x", first.input.as_deref().unwrap_or_default()));
            prop_assert_ne!(version_id(&m, &by_input), id, "the examples are covered");
            let mut by_meta = examples.clone();
            by_meta[0].meta.insert("k".to_owned(), "v".to_owned());
            prop_assert_ne!(version_id(&m, &by_meta), id, "the meta is covered");
            cx.collect("mutated");
        }
        if examples.is_empty() {
            cx.collect("empty");
        }
    })
    .check();
}
