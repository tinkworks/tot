//! Property tests (tear-pbt): dataset parsing never panics and keeps its invariants, parsed
//! examples round-trip through the canonical form under the same version id, and the version
//! id covers the manifest header and the examples. Record datasets that mean the same have one
//! version id however their lines are written, and one changed value gives another. A failure prints a
//! `PBT_REPLAY=tpbt2_...` line that replays it.

use std::collections::{BTreeMap, BTreeSet};

use tear_pbt::prelude::*;
use tear_pbt::property;

use super::{Example, Examples, Limits, Manifest, Provenance, Schema, canonical, parse_examples, parse_examples_with, version_id};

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

const RECORD_SCHEMA: &str = r#"{"name":"props","version":1,"fields":[
    {"name":"n","type":"number","default":0},
    {"name":"b","type":"bool"},
    {"name":"c","type":"category","values":["x","y"],"encoding":"one_hot"},
    {"name":"p","type":"paths","prefixes":["a/","b/"],"max":4}
]}"#;

/// Each field of [`RECORD_SCHEMA`] with its values, and each value with the ways to write it in
/// JSON: spellings of one value are equal, and two values never are. A value a field may also take is
/// missing, which is not its default and not an empty set.
const FIELDS: &[(&str, &[&[&str]])] = &[
    (
        "n",
        &[
            &["0", "-0", "0.0", "-0.0", "0e5", "-0E-3"],
            &["2", "2.0", "2e0", "20e-1", "0.2E+1"],
            &["-2", "-2.0", "-20e-1"],
            &["0.1", "1e-1", "10E-2", "0.1000"],
            // The next `f64` after 0.1.
            &["0.10000000000000002", "10000000000000002e-17"],
            &["1500", "1.5e3", "15E+2"],
            &["1e300", "10e299", "0.1E301"],
        ],
    ),
    ("b", &[&["false"], &["true"]]),
    ("c", &[&[r#""x""#, r#""\u0078""#], &[r#""y""#, r#""\u0079""#]]),
    (
        "p",
        &[
            &["[]", "[ ]"],
            &[r#"["a/1"]"#, r#"["a/1","a/1"]"#, r#"["a\/1"]"#],
            &[r#"["a/1","b/1"]"#, r#"["b/1","a/1"]"#, r#"["b/1","a/1","b/1"]"#],
            // More entries than `max`, not more paths.
            &[r#"["a/1","b/1","c"]"#, r#"["c","c","b/1","a/1","c","a/1"]"#],
        ],
    ),
];

/// Small choices cut from one generated number: the same number makes the same choices, and 0 makes
/// the first choice every time, so a failure shrinks to the plain spelling.
struct Picks(u64);

impl Picks {
    /// A choice below `n`; 0 when there is nothing to choose from.
    fn below(&mut self, n: usize) -> usize {
        let n = u64::try_from(n).unwrap_or(u64::MAX);
        let pick = self.0.checked_rem(n).unwrap_or(0);
        self.0 = self.0.checked_div(n).unwrap_or(0);
        usize::try_from(pick).unwrap_or(0)
    }

    fn shuffle(&mut self, mut parts: Vec<String>) -> Vec<String> {
        let mut out = Vec::with_capacity(parts.len());
        while !parts.is_empty() {
            let at = self.below(parts.len());
            out.push(parts.remove(at));
        }
        out
    }
}

/// What a record holds: for each of [`FIELDS`], 0 for missing, else one more than its value's index.
type Meaning = Vec<usize>;

/// How many choices field `f` has, missing included.
fn choices(f: usize) -> usize {
    FIELDS[f].1.len().saturating_add(1)
}

fn meaning(pick: u64) -> Meaning {
    let mut picks = Picks(pick);
    (0..FIELDS.len()).map(|f| picks.below(choices(f))).collect()
}

/// The dataset's lines, written the way `spellings` picks: number, string and set forms, the order
/// of the keys, a missing field left out or `null`, and spaces.
fn write_lines(rows: &[Meaning], spellings: &[u64]) -> String {
    let mut out = String::new();
    for (i, (row, spelling)) in rows.iter().zip(spellings).enumerate() {
        let mut picks = Picks(*spelling);
        let mut fields = Vec::new();
        for ((name, values), choice) in FIELDS.iter().zip(row) {
            match choice.checked_sub(1) {
                Some(v) => fields.push(format!("\"{name}\":{}", values[v][picks.below(values[v].len())])),
                None if picks.below(2) == 1 => fields.push(format!("\"{name}\":null")),
                None => {}
            }
        }
        let sep = [",", " , "][picks.below(2)];
        let record = picks.shuffle(fields).join(sep);
        let keys = vec![format!("\"id\":\"r{i}\""), format!("\"record\":{{{record}}}"), "\"label\":\"ham\"".to_owned()];
        out.push_str(&format!("{{{}}}\n", picks.shuffle(keys).join(sep)));
    }
    out
}

/// Equal datasets of records have equal version ids, whatever order the fields are in and however
/// the numbers and sets are written; a dataset with one value changed has another id.
#[test]
fn record_datasets_have_equal_ids_exactly_when_they_are_equal() {
    let m = Manifest { schema: Some(Schema::parse(RECORD_SCHEMA).expect("schema")), ..manifest() };
    let any = || gens::u64_range(0..=u64::MAX);
    let row = gens::tuple((any(), any(), any()));
    property(gens::tuple((gens::vec(row, 1..=4), any())), |cx, (rows, change): (Vec<(u64, u64, u64)>, u64)| {
        let id_of = |lines: &str| match parse_examples_with(lines.as_bytes(), &m.labels, m.schema.as_ref(), &Limits::default()) {
            Ok(examples) => version_id(&m, &examples),
            Err(e) => panic!("{e}: {lines}"),
        };
        let mut meanings: Vec<Meaning> = rows.iter().map(|r| meaning(r.0)).collect();
        let (one, other): (Vec<u64>, Vec<u64>) = rows.iter().map(|r| (r.1, r.2)).unzip();
        let (a, b) = (write_lines(&meanings, &one), write_lines(&meanings, &other));
        let id = id_of(&a);
        prop_assert_eq!(&id_of(&b), &id, "one dataset, written two ways:\n{a}{b}");
        cx.collect(if a == b { "same text" } else { "respelled" });

        // Another choice for one field of one record.
        let mut picks = Picks(change);
        let r = picks.below(meanings.len());
        let f = picks.below(FIELDS.len());
        let step = picks.below(choices(f).saturating_sub(1)).saturating_add(1);
        let was = meanings[r][f];
        meanings[r][f] = was.saturating_add(step).checked_rem(choices(f)).unwrap_or(0);
        prop_assert_ne!(meanings[r][f], was, "the change is one");
        let c = write_lines(&meanings, &other);
        prop_assert_ne!(&id_of(&c), &id, "`{}` of record {r} changed:\n{a}{c}", FIELDS[f].0);
    })
    .check();
}
