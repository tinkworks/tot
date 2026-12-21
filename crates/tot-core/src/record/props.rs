//! Property tests (tear-pbt): records and schemas parse or refuse without panicking, a parsed
//! record writes back to JSON that parses to the same record, and a schema's canonical form is a
//! fixed point. A failure prints a `PBT_REPLAY=tpbt2_...` line that replays it.

use tear_pbt::prelude::*;
use tear_pbt::property;

use super::tests::SCHEMA;
use super::{Record, Schema};

/// Pieces of record JSON that reach the parser's and the checker's branches: every type, `null`,
/// a duplicate key, an unknown field, values out of the vocabulary or over the max.
const PIECES: &[&str] = &[
    r#""reruns":3"#,
    r#""reruns":-0.0"#,
    r#""reruns":1e308"#,
    r#""reruns":true"#,
    r#""rerun_passed":false"#,
    r#""rerun_passed":null"#,
    r#""os":"linux""#,
    r#""os":"beos""#,
    r#""size":"l""#,
    r#""changed":["docs/a","crates/b","docs/a"]"#,
    r#""changed":["a","b","c","d","e"]"#,
    r#""changed":[""]"#,
    r#""nope":1"#,
    r#""os":["linux"]"#,
];

fn assemble(picks: &[u64]) -> String {
    let parts: Vec<&str> = picks.iter().map(|i| PIECES[usize::try_from(*i).unwrap_or(0).checked_rem(PIECES.len()).unwrap_or(0)]).collect();
    format!("{{{}}}", parts.join(","))
}

#[test]
fn assembled_records_round_trip_and_check_without_panicking() {
    let schema = Schema::parse(SCHEMA).expect("schema");
    property(gens::vec(gens::u64_range(0..=u64::MAX), 0..=8), |cx, picks: Vec<u64>| {
        let text = assemble(&picks);
        match serde_json::from_str::<Record>(&text) {
            Ok(r) => {
                let back = serde_json::to_string(&r).expect("a record writes");
                let again: Record = serde_json::from_str(&back).expect("its JSON parses");
                prop_assert_eq!(&again, &r);
                prop_assert_eq!(serde_json::to_string(&again).expect("writes"), back, "a fixed point");
                match schema.check(&r) {
                    Ok(()) => cx.collect("fits"),
                    Err(e) => {
                        prop_assert!(r.get(&e.field).is_some(), "the error names a field the record has: {e}");
                        cx.collect("does not fit");
                    }
                }
            }
            Err(_) => cx.collect("refused"),
        }
    })
    .check();
}

#[test]
fn any_text_parses_as_a_schema_or_record_or_is_refused() {
    property(gens::string().max_len(512), |cx, text: String| {
        if let Ok(s) = Schema::parse(&text) {
            let canon = s.canonical();
            let again = Schema::parse(std::str::from_utf8(&canon).expect("utf8")).expect("the canonical form parses");
            prop_assert_eq!(&again, &s);
            cx.collect("schema");
        }
        let _ = serde_json::from_str::<Record>(&text);
    })
    .check();
}
