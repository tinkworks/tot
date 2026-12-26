//! Unit tests of `tot lanes` on synthetic records written here (no real lane or review record).

use super::*;

pub(super) fn text(name: &str, body: &str) -> Text {
    Text { name: name.to_owned(), body: body.to_owned() }
}

pub(super) fn campaign(repo: &str, lanes: &str, reviews: &str) -> Campaign {
    Campaign {
        repo: repo.to_owned(),
        lanes: (!lanes.is_empty()).then(|| text(&format!("{repo}/lanes.tsv"), lanes)),
        reviews: (!reviews.is_empty()).then(|| text(&format!("{repo}/reviews.tsv"), reviews)),
    }
}

/// The dataset `built` describes, read back through tot's reader.
pub(super) fn read_back(built: &Built) -> dataset::Dataset {
    dataset::verify(&built.manifest, built.examples.as_bytes(), None, &private_limits()).expect("the written dataset reads back")
}

/// The `unknown` examples, as `tot lanes` writes them apart from the dataset.
pub(super) fn unlabeled(built: &Built) -> Vec<Example> {
    built.unlabeled.lines().map(|l| serde_json::from_str(l).expect("an example")).collect()
}

/// Every lane's id, label and reason: the dataset's rows, then the unknown ones, sorted by id.
fn labels(built: &Built) -> Vec<(String, String, String)> {
    let mut all: Vec<(String, String, String)> = read_back(built)
        .examples()
        .iter()
        .chain(unlabeled(built).iter())
        .map(|e| (e.id.clone(), e.label.clone(), e.meta["why"].clone()))
        .collect();
    all.sort();
    all
}

const LANES: &str = "\
# a comment, skipped
/w/one\twork/1-one\t1\tsrc/a.rs,docs/b.md\tsonnet\tmerged
/w/two\twork/2-two\t2,3\tsrc/c.rs\tlocal:sonnet\tabandoned
/w/three\twork/4-four\t#4\t-\topus-lane\tmerged

/w/five\twork/5-five\t-\t\tclaude\tactive
2026-11-02T10:00:00Z\tlane-6\twork/6-six\t6\tsrc/d.rs\tsonnet\tmerged
/w/seven\twork/7-seven\t7\tsrc/e.rs\tsonnet-lane\tmerged
/w/eight\twork/8-eight\t8\tsrc/f.rs\tsonnet\tdone
";

const REVIEWS: &str = "\
2026-11-01T09:00:00Z\t11\tship\tabc1234\t-
2026-11-01T09:00:00Z\t11\tship\tabc1234\t-
2026-11-02T09:00:00Z\t16\tfix-first\taaaaaaa\tneeds a test
2026-11-02T10:00:00Z\t16\tfixing\t-\t-\tsess-1
2026-11-02T11:00:00Z\t16\tship\tbbbbbbb\t-
2026-11-03T09:00:00Z\t17\tfix-first\tccccccc\t-
2026-11-03T09:05:00Z\t17\tship\tccccccc\treconsidered
";

const PRS: &str = "\
acme/widgets\twork/1-one\t11\tmerged
acme/widgets\twork/6-six\t16\tmerged
acme/widgets\twork/7-seven\t17\tmerged
acme/widgets\twork/8-eight\t18\tclosed
";

#[test]
fn every_lane_is_one_row_labeled_by_model_status_and_review_history() {
    let built = build(&[campaign("acme/widgets", LANES, REVIEWS)], &[text("prs.tsv", PRS)], false).expect("builds");
    let got = labels(&built);
    let want = [
        ("acme/widgets:2", CLEAN, "merged with no fix round"),
        ("acme/widgets:3", NOT_CLEAN, "lane ended unmerged"),
        ("acme/widgets:4", UNKNOWN, "not the cheaper model"),
        ("acme/widgets:6", UNKNOWN, "no model recorded"),
        ("acme/widgets:7", NOT_CLEAN, "merged after a fix round"),
        ("acme/widgets:8", CLEAN, "merged with no fix round"),
        ("acme/widgets:9", NOT_CLEAN, "pull request closed unmerged"),
    ];
    let want: Vec<(String, String, String)> = want.iter().map(|(a, b, c)| ((*a).to_owned(), (*b).to_owned(), (*c).to_owned())).collect();
    assert_eq!(got, want);
    assert_eq!(built.summary, Summary { rows: 7, repeated: 0, clean: 2, not_clean: 3, unknown: 2 });
    assert_eq!(read_back(&built).manifest().provenance.created, "2026-11-03");
}

/// `tot eval --positive merged_clean` counts every other label as negative, so an `unknown` lane
/// must not be in the dataset it reads: not as a row, and not as a label of the manifest.
#[test]
fn an_unknown_lane_is_never_in_the_dataset_eval_reads() {
    let built = build(&[campaign("acme/widgets", LANES, REVIEWS)], &[text("prs.tsv", PRS)], false).expect("builds");
    let ds = read_back(&built);
    assert_eq!(ds.manifest().labels, [CLEAN, NOT_CLEAN]);
    assert!(ds.examples().iter().all(|e| e.label == CLEAN || e.label == NOT_CLEAN));
    assert_eq!(ds.examples().len(), 5);
    let apart: Vec<String> = unlabeled(&built).into_iter().map(|e| e.id).collect();
    assert_eq!(apart, ["acme/widgets:4", "acme/widgets:6"]);
    // An unknown row cannot be added to the dataset by hand: the reader refuses its label.
    let with = format!("{}{}", built.examples, built.unlabeled);
    assert!(dataset::verify(&built.manifest, with.as_bytes(), None, &private_limits()).is_err());
    // The count the dataset's metrics see: positives and negatives are exactly the labeled rows.
    let positives = ds.examples().iter().filter(|e| e.label == CLEAN).count();
    assert_eq!((positives, ds.examples().len() - positives), (2, 3));
}

#[test]
fn a_fix_first_with_no_head_is_a_fix_round() {
    let lanes = "/w\tb1\t1\tsrc/a.rs\tsonnet\tmerged\n";
    let reviews = "2026-11-01T09:00:00Z\t11\tfix-first\t-\t-\n2026-11-01T10:00:00Z\t11\tship\tabc1234\t-\n";
    let prs = "acme/widgets\tb1\t11\tmerged\n";
    let built = build(&[campaign("acme/widgets", lanes, reviews)], &[text("p", prs)], false).expect("builds");
    assert_eq!(labels(&built), [("acme/widgets:1".to_owned(), NOT_CLEAN.to_owned(), "merged after a fix round".to_owned())]);
    let rethink = reviews.replace("fix-first", "rethink");
    let built = build(&[campaign("acme/widgets", lanes, &rethink)], &[text("p", prs)], false).expect("builds");
    assert_eq!(labels(&built)[0].1, NOT_CLEAN);
}

#[test]
fn the_record_holds_the_inputs_the_records_carry() {
    let built = build(&[campaign("acme/widgets", LANES, REVIEWS)], &[], false).expect("builds");
    let ds = read_back(&built);
    let schema = ds.manifest().schema.as_ref().expect("a schema");
    let names: Vec<&str> = schema.fields().iter().map(tot_core::record::Field::name).collect();
    assert_eq!(names, ["repository", "issues", "file_count", "files"]);
    let first = unlabeled(&built).into_iter().find(|e| e.id == "acme/widgets:2").expect("lane 1");
    let r = first.record.as_ref().expect("a record");
    assert_eq!(r.get("repository"), Some(&Value::Category("acme/widgets".to_owned())));
    assert_eq!(r.get("issues"), Value::number(1.0).as_ref());
    assert_eq!(r.get("file_count"), Value::number(2.0).as_ref());
    assert_eq!(r.get("files"), Some(&Value::paths(["docs/b.md", "src/a.rs"])));
    let kept = &ds.examples()[0];
    assert_eq!((kept.id.as_str(), kept.label.as_str()), ("acme/widgets:3", NOT_CLEAN));
    let kept = &ds.examples()[0];
    assert_eq!((kept.id.as_str(), kept.label.as_str()), ("acme/widgets:3", NOT_CLEAN));
    // A lane with `-` for issues and files has neither: missing, not zero.
    let lane6 = unlabeled(&built).into_iter().find(|e| e.id == "acme/widgets:6").expect("lane 6");
    let empty = lane6.record.as_ref().expect("a record");
    assert_eq!((empty.get("issues"), empty.get("files")), (None, None));
    // Without a branch map no lane has a pull request, so a merged Sonnet lane is unknown.
    assert_eq!(built.summary, Summary { rows: 7, repeated: 0, clean: 0, not_clean: 1, unknown: 6 });
    let timed = unlabeled(&built).into_iter().find(|e| e.id == "acme/widgets:7").expect("lane 7");
    assert_eq!(timed.meta.get("lane_time").map(String::as_str), Some("2026-11-02T10:00:00Z"));
}

#[test]
fn a_malformed_lane_row_is_refused_with_its_line() {
    let lanes = "/w\tb1\t1\tsrc/a.rs\tsonnet\tmerged\nonly\ttwo\n/w\tb3\tnot-a-number\tsrc\tsonnet\tmerged\n";
    let err = build(&[campaign("acme/widgets", lanes, "")], &[], false).expect_err("refused").to_string();
    assert!(err.starts_with("acme/widgets/lanes.tsv:2: expected 6"), "{err}");
    assert!(!err.contains("only"), "the message doesn't quote the row: {err}");
    let built = build(&[campaign("acme/widgets", lanes, "")], &[], true).expect("skips");
    let skipped: Vec<(usize, &str)> = built.skipped.iter().map(|b| (b.line, b.why)).collect();
    assert_eq!(
        skipped,
        [
            (2, "expected 6 tab-separated columns (worktree, branch, issues, files, agent, status)"),
            (3, "issues is not a comma-separated list of issue numbers")
        ]
    );
    assert_eq!(built.summary.rows, 1);
}

#[test]
fn a_malformed_review_row_is_refused_with_its_line() {
    for (row, why) in [
        ("yesterday\t1\tship\t-\t-", "the time is not ISO"),
        ("2026-11-01T09:00:00Z\tone\tship\t-\t-", "the pull request is not a number"),
        ("2026-11-01T09:00:00Z\t1\tlooks-good\t-\t-", "unknown verdict"),
        ("2026-11-01T09:00:00Z\t1\tship\tnot-a-sha\t-", "the head is not"),
        ("2026-11-01T09:00:00Z\t1\tship", "expected 5 or 6"),
        ("2026-11-01T09:00:00Z\t1\tship\t-\t-\ts\textra", "expected 5 or 6"),
    ] {
        let reviews = format!("2026-11-01T08:00:00Z\t1\tship\t-\t-\n{row}\n");
        let err = build(&[campaign("acme/widgets", "", &reviews)], &[], false).expect_err(row).to_string();
        assert!(err.starts_with("acme/widgets/reviews.tsv:2: "), "{err}");
        assert!(err.contains(why), "{row}: {err}");
    }
}

#[test]
fn a_malformed_or_twice_mapped_branch_is_refused_with_its_line() {
    let lanes = "/w\tb1\t1\tsrc/a.rs\tsonnet\tmerged\n";
    for (prs, line, why) in [
        ("acme/widgets\tb1\t11\tmerged\nacme/widgets\tb1\t12\tmerged\n", 2, "mapped twice"),
        ("acme/widgets\tb1\t11\tdraft\n", 1, "the state is not"),
        ("acme/widgets\tb1\n", 1, "expected 4"),
    ] {
        let err = build(&[campaign("acme/widgets", lanes, "")], &[text("prs.tsv", prs)], false).expect_err(prs).to_string();
        assert!(err.starts_with(&format!("prs.tsv:{line}: ")), "{err}");
        assert!(err.contains(why), "{err}");
    }
}

#[test]
fn duplicate_reviews_of_one_head_count_once_and_the_latest_stands() {
    let h = |reviews: &str| histories(parse_reviews(&text("r", reviews), &mut Vec::new()))[&5].clone();
    // The same row twice: one review row, no fix round.
    let twice = h("2026-11-01T09:00:00Z\t5\tship\tabc1234\t-\n2026-11-01T09:00:00Z\t5\tship\tabc1234\t-\n");
    assert_eq!((twice.rows, twice.fix_round), (1, false));
    // A fix-first reversed by a ship on the same head: no fix round was run.
    let reversed = h("2026-11-01T09:00:00Z\t5\tfix-first\tabc1234\t-\n2026-11-01T09:01:00Z\t5\tship\tabc1234\t-\n");
    assert!(!reversed.fix_round);
    // Order in the file doesn't matter, the time does.
    let late = h("2026-11-01T09:01:00Z\t5\tship\tabc1234\t-\n2026-11-01T09:00:00Z\t5\tfix-first\tabc1234\t-\n");
    assert!(!late.fix_round);
    // A fix-first on one head and a ship on the next: a round.
    let next = h("2026-11-01T09:00:00Z\t5\tfix-first\tabc1234\t-\n2026-11-01T10:00:00Z\t5\tship\tdef5678\t-\n");
    assert!(next.fix_round);
    // A repair pass is a round whatever the heads say.
    let repaired = h("2026-11-01T09:00:00Z\t5\trepairing\t-\t-\ts\n2026-11-01T10:00:00Z\t5\tship\tdef5678\t-\n");
    assert!(repaired.fix_round);
    assert_eq!(repaired.first, "2026-11-01T09:00:00Z");
}

#[test]
fn the_model_is_read_from_the_agent_column_as_a_word() {
    for (agent, want) in [
        ("sonnet", Some("sonnet")),
        ("local:sonnet", Some("sonnet")),
        ("sonnet-fix-pr3", Some("sonnet")),
        ("Opus-lane", Some("opus")),
        ("local-opus (2026-11-01T09:00Z)", Some("opus")),
        ("sonnet then opus", None),
        ("claude", None),
        ("-", None),
        ("sonnets", None),
    ] {
        assert_eq!(model_of(agent), want, "{agent}");
    }
}

#[test]
fn iso_times_are_the_ledgers_form() {
    for ok in ["2026-11-01T09:00:00Z", "2026-11-01T09:00Z", "2026-11-01T09:00:00.123Z"] {
        assert!(is_iso(ok), "{ok}");
    }
    for bad in [
        "2026-11-01",
        "2026-11-01 09:00:00Z",
        "2026-11-01T09:00:00",
        "2026-11-01T09:00:00+01:00",
        "x026-11-01T09:00:00Z",
        "2026-11-01Tab:cd:00Z",
    ] {
        assert!(!is_iso(bad), "{bad}");
    }
}

#[test]
fn reviews_and_branches_join_only_within_their_repository() {
    let lanes = "/w\tb1\t1\tsrc/a.rs\tsonnet\tmerged\n";
    let reviews = "2026-11-01T09:00:00Z\t11\tfix-first\tabc1234\t-\n";
    let prs = "other/repo\tb1\t11\tmerged\nacme/widgets\tb1\t11\tmerged\n";
    let built =
        build(&[campaign("acme/widgets", lanes, ""), campaign("other/repo", "", reviews)], &[text("p", prs)], false).expect("builds");
    // acme's PR 11 has no review rows; other/repo's PR 11 is another pull request.
    assert_eq!(labels(&built)[0].2, "merged with no review rows");
    let repos = read_back(&built).manifest().schema.as_ref().and_then(|s| s.field("repository").map(|f| f.kind().clone()));
    assert!(format!("{repos:?}").contains("other/repo"), "every campaign is a value of the category");
}

#[test]
fn no_files_anywhere_leaves_the_paths_field_out() {
    let built = build(&[campaign("acme/widgets", "/w\tb1\t1\t-\tsonnet\tactive\n", "")], &[], false).expect("builds");
    let ds = read_back(&built);
    assert!(ds.manifest().schema.as_ref().and_then(|s| s.field("files")).is_none());
    assert_eq!(ds.manifest().provenance.created, "unknown");
}

#[test]
fn a_campaign_named_twice_is_refused() {
    let err = build(&[campaign("acme/widgets", "", ""), campaign("acme/widgets", "", "")], &[], false).expect_err("twice");
    assert!(err.to_string().contains("given twice"), "{err}");
}

#[test]
fn run_writes_a_dataset_that_loads_and_refuses_a_non_empty_out() {
    let dir = tot_testkit::Scratch::new("lanes-run");
    let camp = dir.join("acme__widgets");
    std::fs::create_dir_all(&camp).expect("mkdir");
    std::fs::write(camp.join("lanes.tsv"), LANES).expect("lanes");
    std::fs::write(camp.join("reviews.tsv"), REVIEWS).expect("reviews");
    std::fs::write(dir.join("prs.tsv"), PRS).expect("prs");
    let out = dir.join("out");
    let args = || Args { campaigns: vec![camp.clone()], prs: vec![dir.join("prs.tsv")], out: out.clone(), skip_malformed: false };
    run(args()).expect("runs");
    let ds = dataset::load(&out, None, &private_limits()).expect("loads");
    assert_eq!(ds.examples().len(), 5);
    assert_eq!(std::fs::read_to_string(out.join(UNLABELED_FILE)).expect("the unknown rows").lines().count(), 2);
    assert!(ds.examples().iter().all(|e| e.meta["repository"] == "acme/widgets"));
    let err = run(args()).expect_err("out is not empty");
    assert!(err.to_string().contains("is not empty"), "{err}");
}

#[test]
fn a_ship_at_the_full_hash_reverses_a_fix_first_at_the_short_one() {
    let lanes = "/w\tb1\t1\tsrc/a.rs\tsonnet\tmerged\n";
    let reviews = "2026-11-01T09:00:00Z\t11\tfix-first\tabc1234\t-\n2026-11-01T10:00:00Z\t11\tship\tabc1234ffffffffffff\t-\n";
    let prs = "acme/widgets\tb1\t11\tmerged\n";
    let built = build(&[campaign("acme/widgets", lanes, reviews)], &[text("p", prs)], false).expect("builds");
    assert_eq!(labels(&built)[0].1, CLEAN);
}

/// #124: a short head that fits two commits names neither, so it reverses no verdict.
#[test]
fn a_short_head_that_fits_two_commits_reverses_nothing() {
    let h = |rows: &[(&str, &str)]| {
        let body: String = rows.iter().enumerate().map(|(i, (v, head))| format!("2026-11-01T0{i}:00:00Z\t5\t{v}\t{head}\t-\n")).collect();
        histories(parse_reviews(&text("r", &body), &mut Vec::new()))[&5].fix_round
    };
    let (one, two) = ("abc1234aaaa", "abc1234bbbb");
    assert!(h(&[("fix-first", one), ("ship", "abc1234"), ("ship", two)]), "the short ship may be of the second commit");
    assert!(h(&[("fix-first", "abc1234"), ("ship", one), ("ship", two)]), "the short fix-first may be of either");
    assert!(h(&[("fix-first", "abc1234"), ("ship", "abc1234"), ("incomplete", one), ("incomplete", two)]));
    assert!(!h(&[("ship", "abc1234"), ("ship", one), ("ship", two)]), "ambiguity alone is no fix round");
    // Each full head still matches itself, and a longer prefix that fits only one commit matches it.
    assert!(!h(&[("fix-first", one), ("ship", one), ("ship", two)]));
    assert!(!h(&[("fix-first", one), ("ship", "abc1234a"), ("ship", two)]));
    // Three lengths of one commit are one commit, whichever comes first.
    assert!(!h(&[("fix-first", "abc1234a"), ("ship", "abc1234"), ("incomplete", one)]));
}

/// #124: an older lane row has its time after the status.
#[test]
fn a_time_after_the_status_is_read() {
    let lanes = "/w\tb1\t1\tsrc/a.rs\tsonnet\tabandoned\t2026-11-02T10:00:00Z\n";
    let built = build(&[campaign("acme/widgets", lanes, "")], &[], false).expect("builds");
    let ds = read_back(&built);
    let e = &ds.examples()[0];
    assert_eq!(
        (e.label.as_str(), e.meta["status"].as_str(), e.meta["lane_time"].as_str()),
        (NOT_CLEAN, "abandoned", "2026-11-02T10:00:00Z")
    );
    let neither = "/w\tb1\t1\tsrc/a.rs\tsonnet\tabandoned\tlater\n";
    let err = build(&[campaign("acme/widgets", neither, "")], &[], false).expect_err("refused").to_string();
    assert!(err.contains("neither the first nor the last"), "{err}");
}

/// #124: a branch launched again is one lane, not two examples of one pull request.
#[test]
fn a_branch_with_several_rows_is_one_lane_and_its_last_row_stands() {
    let lanes = "\
/w/a\tb1\t1\tsrc/a.rs\tsonnet\tabandoned
/w/b\tb2\t2\tsrc/b.rs\topus\tabandoned
/w/c\tb1\t1,3\tsrc/c.rs\tsonnet\tmerged
/w/d\tb2\t2\tsrc/b.rs\tsonnet\tmerged
/w/e\tb2\t2\tsrc/b.rs\tsonnet\tmerged
/w/f\t-\t4\tsrc/d.rs\tsonnet\tabandoned
/w/g\t-\t5\tsrc/e.rs\tsonnet\tabandoned
";
    let reviews = "2026-11-01T09:00:00Z\t11\tship\tabc1234\t-\n2026-11-01T09:00:00Z\t12\tship\tabc1234\t-\n";
    let prs = "acme/widgets\tb1\t11\tmerged\nacme/widgets\tb2\t12\tmerged\n";
    // The same branch name in another repository is another lane.
    let other = campaign("other/repo", "/w\tb1\t1\tsrc/a.rs\tsonnet\tabandoned\n", "");
    let built = build(&[campaign("acme/widgets", lanes, reviews), other], &[text("p", prs)], false).expect("builds");
    let want = [
        ("acme/widgets:3", CLEAN, "merged with no fix round"),
        ("acme/widgets:5", UNKNOWN, "the branch's rows disagree on the model"),
        ("acme/widgets:6", NOT_CLEAN, "lane ended unmerged"),
        ("acme/widgets:7", NOT_CLEAN, "lane ended unmerged"),
        ("other/repo:1", NOT_CLEAN, "lane ended unmerged"),
    ];
    let want: Vec<(String, String, String)> = want.iter().map(|(a, b, c)| ((*a).to_owned(), (*b).to_owned(), (*c).to_owned())).collect();
    assert_eq!(labels(&built), want);
    assert_eq!(built.summary, Summary { rows: 5, repeated: 3, clean: 1, not_clean: 3, unknown: 1 });
    let ds = read_back(&built);
    let kept = ds.examples().iter().find(|e| e.id == "acme/widgets:3").and_then(|e| e.record.as_ref()).expect("a record");
    assert_eq!(kept.get("issues"), Value::number(2.0).as_ref());
}
