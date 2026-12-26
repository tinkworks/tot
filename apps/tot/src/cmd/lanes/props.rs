//! Property tests (tear-pbt): whatever mix of well-formed and malformed synthetic rows the tool is
//! given, every row it writes reads back through tot's dataset reader (`dataset::verify`), each
//! lane row is written or skipped by name, and the labels add up. A failure prints a
//! `PBT_REPLAY=tpbt2_...` line that replays it.

use tear_pbt::prelude::*;
use tear_pbt::property;

use super::tests::{campaign, read_back, text};
use super::*;

/// Lane rows: every agent and status form, timed rows, odd cells, and malformed rows.
const LANE_ROWS: &[&str] = &[
    "/w\tb1\t1\tsrc/a.rs,docs/b.md\tsonnet\tmerged",
    "/w\tb2\t2,3\tsrc/c.rs\tlocal:sonnet\tabandoned",
    "/w\tb3\t#4\t-\topus-lane\tmerged",
    "/w\tb4\t-\t\tclaude\tactive",
    "2026-11-02T10:00:00Z\tlane\tb5\t6\t.github/ci.yml,Cargo.toml\tsonnet\tdone",
    "/w\tb5\t6\tCargo.toml\topus\tdone\t2026-11-02T10:00:00Z",
    "/w\tb6\tnone\tsrc/dup.rs,src/dup.rs\tsonnet-fix-pr3\tclosed",
    "/w\tb7\t9\tcrates/x/src/lib.rs\tlocal-opus\tpr-open",
    "/w\tb1\t1\tsrc/a.rs\tsonnet\tmerged",
    "/w\tb8\t10\tdocs/\tunicode-ü\tmerged",
    "# a comment",
    "",
    "only\ttwo",
    "/w\tb9\tnot-a-number\tsrc\tsonnet\tmerged",
    "yesterday\tlane\tb\t1\tsrc\tsonnet\tdone",
    "/w\t\t1\tsrc\tsonnet\tmerged",
];

const REVIEW_ROWS: &[&str] = &[
    "2026-11-01T09:00:00Z\t11\tship\tabc1234\t-",
    "2026-11-01T09:00:00Z\t11\tship\tabc1234\t-",
    "2026-11-02T09:00:00Z\t12\tfix-first\taaaaaaa\tnote",
    "2026-11-02T10:00:00Z\t12\tfixing\t-\t-\tsess",
    "2026-11-02T11:00Z\t12\tship\tbbbbbbb\t-",
    "2026-11-03T09:00:00Z\t13\trethink\tccccccc\t-",
    "2026-11-03T09:00:00Z\t13\tincomplete\t-\t-",
    "wave6\t13\tship\t-\t-",
    "2026-11-03T09:00:00Z\t13\tlooks-good\t-\t-",
];

const PR_ROWS: &[&str] =
    &["acme/a\tb1\t11\tmerged", "acme/a\tb2\t12\tclosed", "acme/b\tb1\t12\tmerged", "acme/b\tb5\t13\topen", "acme/a\tb7\t13\tmerged"];

fn pick(pieces: &[&str], picks: &[u64]) -> String {
    picks.iter().map(|i| pieces[usize::try_from(*i).unwrap_or(0).checked_rem(pieces.len()).unwrap_or(0)]).collect::<Vec<_>>().join("\n")
}

fn picks() -> Gen<Vec<u64>> {
    gens::vec(gens::u64_range(0..=u64::MAX), 0..=12)
}

#[test]
fn every_row_written_reads_back_through_the_dataset_reader() {
    let input = gens::tuple((picks(), picks(), picks(), picks()));
    property(input, |cx, (a_lanes, b_lanes, reviews, prs): (Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>)| {
        let a = campaign("acme/a", &pick(LANE_ROWS, &a_lanes), &pick(REVIEW_ROWS, &reviews));
        let b = campaign("acme/b", &pick(LANE_ROWS, &b_lanes), "");
        // A map may name one branch twice; dedupe so the build is only refused for bad rows.
        let mut seen = BTreeSet::new();
        let prs: Vec<u64> = prs.into_iter().filter(|i| seen.insert(i.checked_rem(5).unwrap_or(0))).collect();
        let prs = [text("prs.tsv", &pick(PR_ROWS, &prs))];
        let built = build(&[a.clone(), b.clone()], &prs, true).expect("builds when skipping");
        let ds = read_back(&built);
        let s = built.summary;
        prop_assert_eq!(Some(ds.examples().len()), s.clean.checked_add(s.not_clean));
        prop_assert_eq!(built.unlabeled.lines().count(), s.unknown);
        prop_assert!(ds.examples().iter().all(|e| e.label != UNKNOWN), "eval would count an unknown as a negative");
        prop_assert_eq!(s.clean.checked_add(s.not_clean).and_then(|n| n.checked_add(s.unknown)), Some(s.rows));
        let lane_rows = |c: &Campaign| c.lanes.as_ref().map_or(0, |t| rows(&t.body).count());
        let lane_skips = built.skipped.iter().filter(|b| b.file.ends_with("lanes.tsv")).count();
        prop_assert_eq!(
            lane_rows(&a).checked_add(lane_rows(&b)),
            s.rows.checked_add(s.repeated).and_then(|n| n.checked_add(lane_skips)),
            "each lane row is written, repeated by a later one or skipped"
        );
        let mut branches = BTreeSet::new();
        let once = |c: &Campaign, seen: &mut BTreeSet<(String, String)>| {
            let lanes = c.lanes.as_ref().map_or_else(Vec::new, |t| one_per_branch(parse_lanes(t, &mut Vec::new())).0);
            lanes.into_iter().all(|l| seen.insert((c.repo.clone(), l.branch)))
        };
        prop_assert!(once(&a, &mut branches) && once(&b, &mut branches), "one lane per branch");
        // Writing the read-back examples again gives the same bytes: the output is canonical.
        let again: String = ds.examples().iter().map(|e| format!("{}\n", serde_json::to_string(e).expect("writes"))).collect();
        prop_assert_eq!(again, built.examples.clone());
        // Strict mode refuses exactly when something was skipped.
        let strict = build(&[a, b], &prs, false);
        prop_assert_eq!(strict.is_err(), !built.skipped.is_empty());
        cx.collect(if built.skipped.is_empty() { "clean input" } else { "skipped rows" });
        cx.collect(if s.clean > 0 { "some merged_clean" } else { "no merged_clean" });
    })
    .check();
}
