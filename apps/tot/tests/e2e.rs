//! End-to-end tests for the eval harness: docs, release scripts, eval and the regression gate.
#![expect(clippy::disallowed_methods, reason = "end-to-end tests drive the built binary and the scripts as child processes")]

use serde_json::Value;

// docs/benchmarks.md is the one source of published numbers (AGENTS.md, "Benchmarks and public
// docs"): every measured row is dated, names a known machine and a command, and the README only
// quotes rows that exist.
fn repo_file(path: &str) -> String {
    let full = repo_root().join(path);
    std::fs::read_to_string(&full).unwrap_or_else(|e| panic!("{}: {e}", full.display()))
}

/// The checkout this test runs in, read at run time. A path baked in with `env!` names the
/// checkout that compiled the binary, which a reused or seeded worktree can leave stale
/// (docs/development.md, "Working in several worktrees").
fn repo_root() -> std::path::PathBuf {
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    // Absolute: Bazel sets a path relative to the test's directory, and the release tests change it.
    std::path::absolute(&manifest).expect("an absolute manifest dir").join("../..")
}

fn rust_sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        if path.is_dir() {
            if name != "target" && name != "node_modules" {
                rust_sources(&path, out);
            }
        } else if path.extension().is_some_and(|e| e == "rs") && name != "build.rs" {
            out.push(path);
        }
    }
}

// strip:bazel begin
/// The Bazel build (docs/bazel.md) names every crate and the toolchain a second time.
#[test]
fn bazel_names_every_crate_and_the_pinned_toolchain() {
    let module = repo_file("MODULE.bazel");
    let root = repo_file("BUILD.bazel");
    let mut crates = vec!["apps/tot".to_string()];
    for entry in std::fs::read_dir(repo_root().join("crates")).expect("read crates/").flatten() {
        if entry.path().join("Cargo.toml").is_file() {
            crates.push(format!("crates/{}", entry.file_name().to_string_lossy()));
        }
    }
    for krate in crates {
        assert!(module.contains(&format!("\"//{krate}:Cargo.toml\"")), "MODULE.bazel: no manifest for {krate}");
        assert!(root.contains(&format!("\"//{krate}:repo_files\"")), "BUILD.bazel: no repo_files for {krate}");
    }
    let toolchain = repo_file("rust-toolchain.toml");
    let channel = toolchain.lines().find(|l| l.starts_with("channel")).and_then(|l| l.split('"').nth(1)).expect("a channel");
    assert!(module.contains(&format!("versions = [\"{channel}\"]")), "MODULE.bazel: toolchain isn't {channel}");
}
// strip:bazel end

/// Lines in `source` (at `depth` directories below its crate root) whose `include_str!` or
/// `include_bytes!` path climbs out of the crate. `cargo package` leaves such files out, so the
/// crate can't be published (README "Releases → crates.io").
fn includes_outside_crate(source: &str, depth: usize) -> Vec<usize> {
    let mut hits = Vec::new();
    for (i, line) in source.lines().enumerate() {
        for mac in ["include_str!(", "include_bytes!("] {
            let Some(path) = line.split(mac).nth(1).and_then(|r| r.split('"').nth(1)) else { continue };
            let mut level = depth;
            for part in path.split('/') {
                match part {
                    ".." => {
                        let Some(up) = level.checked_sub(1) else {
                            hits.push(i + 1);
                            break;
                        };
                        level = up;
                    }
                    "" | "." => {}
                    _ => level += 1,
                }
            }
        }
    }
    hits
}

#[test]
fn no_crate_embeds_files_from_outside_its_directory() {
    let root = repo_root();
    let mut hits = Vec::new();
    let mut crates = 0;
    for group in ["apps", "crates"] {
        for entry in std::fs::read_dir(root.join(group)).expect("read crate dir").flatten() {
            let krate = entry.path();
            if !krate.join("Cargo.toml").is_file() {
                continue;
            }
            crates += 1;
            let mut files = Vec::new();
            rust_sources(&krate.join("src"), &mut files);
            for f in files {
                let depth = f.parent().and_then(|p| p.strip_prefix(&krate).ok()).map_or(0, |p| p.components().count());
                let src = std::fs::read_to_string(&f).unwrap_or_default();
                hits.extend(includes_outside_crate(&src, depth).into_iter().map(|n| format!("{}:{n}", f.display())));
            }
        }
    }
    assert!(crates > 5, "found only {crates} crates");
    assert!(hits.is_empty(), "embed files from inside the crate so it packages for crates.io: {hits:?}");
}

#[test]
fn include_outside_crate_is_found() {
    let src = "let a = include_str!(\"../sql/x.sql\");\nlet b = include_bytes!(concat!(\"../../../sql/\", $f));\n";
    assert_eq!(includes_outside_crate(src, 1), vec![2]);
    assert_eq!(includes_outside_crate(src, 0), vec![1, 2]);
    assert_eq!(includes_outside_crate("include_str!(concat!(\"../migrations/\", $file))", 1), Vec::<usize>::new());
}

fn cells(line: &str) -> Option<Vec<&str>> {
    let inner = line.trim().strip_prefix('|')?.strip_suffix('|')?;
    Some(inner.split('|').map(str::trim).collect())
}

fn is_row_id(s: &str) -> bool {
    let mut c = s.chars();
    c.next().is_some_and(|f| f.is_ascii_uppercase()) && s.len() > 1 && c.all(|d| d.is_ascii_digit())
}

fn is_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 10 && b[4] == b'-' && b[7] == b'-' && b.iter().enumerate().all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
}

fn slug(heading: &str) -> String {
    heading
        .trim()
        .to_lowercase()
        .chars()
        .filter_map(|c| match c {
            ' ' => Some('-'),
            c if c.is_alphanumeric() || c == '-' || c == '_' => Some(c),
            _ => None,
        })
        .collect()
}

/// Row ids, the machine ids they may name, and the heading anchors of a benchmarks file.
fn benchmark_rows(doc: &str) -> (Vec<String>, Vec<String>) {
    let mut machines = Vec::new();
    let mut ids = Vec::new();
    let mut header: Option<Vec<String>> = None;
    for line in doc.lines() {
        let Some(row) = cells(line) else {
            header = None;
            continue;
        };
        let Some(h) = &header else {
            header = Some(row.iter().map(std::string::ToString::to_string).collect());
            continue;
        };
        if row.iter().all(|c| c.chars().all(|ch| ch == '-')) {
            continue;
        }
        if h[0] == "Id" {
            machines.push(row[0].to_string());
            continue;
        }
        assert_eq!(h[0], "Row", "unknown table: {line}");
        assert!(is_row_id(row[0]), "row id {:?}: {line}", row[0]);
        assert_eq!(row.len(), h.len(), "cell count: {line}");
        let col = |name: &str| row[h.iter().position(|c| c == name).unwrap_or_else(|| panic!("no {name} column: {line}"))];
        for name in ["Measure", "Value", "Runs (range)", "Command"] {
            if h.iter().any(|c| c == name) {
                assert!(!col(name).is_empty(), "{} has no {name}", row[0]);
            }
        }
        assert!(is_date(col("Date")), "{} date {:?}", row[0], col("Date"));
        assert!(machines.iter().any(|m| m == col("Machine")), "{} machine {:?} isn't in Machines", row[0], col("Machine"));
        assert!(!ids.contains(&row[0].to_string()), "duplicate row {}", row[0]);
        ids.push(row[0].to_string());
    }
    let anchors = doc.lines().filter_map(|l| l.strip_prefix("## ")).map(slug).collect();
    (ids, anchors)
}

/// Every `docs/benchmarks.md` link: the anchor must exist, and so must each row id in its text.
fn check_readme_links(readme: &str, ids: &[String], anchors: &[String]) -> usize {
    let mut links = 0;
    for (at, _) in readme.match_indices("](docs/benchmarks.md") {
        let text = &readme[readme[..at].rfind('[').expect("link text") + 1..at];
        let rest = &readme[at + "](docs/benchmarks.md".len()..];
        let target = &rest[..rest.find(')').expect("link end")];
        if let Some(anchor) = target.strip_prefix('#') {
            assert!(anchors.iter().any(|a| a == anchor), "README links #{anchor}, which docs/benchmarks.md lacks");
        }
        for id in text.split([',', ' ']).filter(|t| is_row_id(t)) {
            assert!(ids.iter().any(|r| r == id), "README cites row {id}, which docs/benchmarks.md lacks");
        }
        links += 1;
    }
    links
}

#[test]
fn benchmarks_doc_rows_are_complete_and_readme_quotes_only_its_rows() {
    let (ids, anchors) = benchmark_rows(&repo_file("docs/benchmarks.md"));
    let readme = repo_file("README.md");
    assert!(check_readme_links(&readme, &ids, &anchors) > 0, "README links no benchmark row");
    // "~170 MB" is an estimate: published numbers are measured, and quoted from a row.
    assert!(!readme.contains('~'), "README has an approximate number; measure it into docs/benchmarks.md");
}

#[test]
#[should_panic(expected = "machine")]
fn benchmark_rows_need_a_known_machine() {
    benchmark_rows(
        "| Id | Machine |\n| --- | --- |\n| `a` | x |\n\n| Row | Measure | Value | Date | Machine | Command |\n| --- | --- | --- | --- | --- | --- |\n| B1 | m | 1 s | 2026-12-10 | `b` | c |\n",
    );
}

#[test]
#[should_panic(expected = "date")]
fn benchmark_rows_need_a_date() {
    benchmark_rows(
        "| Row | Measure | Value | Date | Machine | Command |\n| --- | --- | --- | --- | --- | --- |\n| B1 | m | 1 s | recently | `a` | c |\n",
    );
}

#[test]
#[should_panic(expected = "cites row B9")]
fn readme_cannot_cite_a_missing_row() {
    check_readme_links("fast ([B9](docs/benchmarks.md#build-loop))", &["B1".into()], &["build-loop".into()]);
}

#[test]
#[should_panic(expected = "#sizes")]
fn readme_cannot_link_a_missing_section() {
    check_readme_links("[S1](docs/benchmarks.md#sizes)", &["S1".into()], &["build-loop".into()]);
}

/// The name prefixes CI's `test` job skips on a pull request that changes none of the release
/// tests' inputs (`.github/workflows/ci.yml`, `release_tests` in scripts/ci/changes.sh).
const RELEASE_TEST_PREFIXES: &[&str] = &["changelog_", "first_publish_", "publish_", "release_", "set_version_"];

/// What a release-script test calls: the helpers that run a script under scripts/release.
const RELEASE_HARNESS: &[&str] = &["publish_sh(", "release_sh_with_fake_cargo(", "release_script(", "script("];

/// The `#[test]` functions of `source` whose name a prefix matches but whose body calls no
/// release-script helper (directly or through a setup helper that wraps one).
fn release_named_tests_without_harness(source: &str) -> Vec<String> {
    // A setup helper counts when its own body reaches the harness (checked one level deep).
    let mut bodies: Vec<(String, bool, String)> = Vec::new();
    let (mut name, mut is_test, mut body, mut test_attr) = (None::<String>, false, String::new(), false);
    for line in source.lines() {
        if line == "#[test]" || line.starts_with("#[tokio::test") {
            test_attr = true;
        }
        if let Some(rest) = line.strip_prefix("fn ").or_else(|| line.strip_prefix("async fn ")) {
            name = rest.split('(').next().map(str::to_string);
            is_test = test_attr;
            test_attr = false;
            body.clear();
        }
        if name.is_some() {
            body.push_str(line);
            body.push('\n');
        }
        if line == "}"
            && let Some(n) = name.take()
        {
            bodies.push((n, is_test, std::mem::take(&mut body)));
        }
    }
    let uses_harness = |text: &str| RELEASE_HARNESS.iter().any(|h| text.contains(h));
    let wrappers: Vec<&str> = bodies.iter().filter(|(_, t, b)| !t && uses_harness(b)).map(|(n, _, _)| n.as_str()).collect();
    bodies
        .iter()
        .filter(|(n, t, _)| *t && RELEASE_TEST_PREFIXES.iter().any(|p| n.starts_with(p)))
        .filter(|(_, _, b)| !uses_harness(b) && !wrappers.iter().any(|w| b.contains(&format!("{w}("))))
        .map(|(n, _, _)| n.clone())
        .collect()
}

#[test]
fn only_release_script_tests_take_a_name_the_pull_request_filter_skips() {
    let stray = release_named_tests_without_harness(include_str!("e2e.rs"));
    assert!(
        stray.is_empty(),
        "{stray:?} take a release-script test name (skipped on a PR that changes none of their inputs) but run no script under scripts/release: rename them"
    );
    let ci = repo_file(".github/workflows/ci.yml");
    let filter = format!("test(/^({})/)", RELEASE_TEST_PREFIXES.join("|"));
    assert!(ci.contains(&filter), "ci.yml's release-test filter no longer matches RELEASE_TEST_PREFIXES ({filter})");
}

#[test]
fn a_test_named_like_a_release_test_without_the_harness_is_found() {
    let source = "#[test]\nfn release_wire_format_is_stable() {\n    assert!(true);\n}\n#[test]\nfn publish_ok() {\n    publish_sh(a, b, c);\n}\n\
         #[tokio::test(flavor = \"multi_thread\")]\nasync fn release_drains_connections() {\n    assert!(true);\n}\n";
    assert_eq!(
        release_named_tests_without_harness(source),
        vec!["release_wire_format_is_stable".to_string(), "release_drains_connections".to_string()]
    );
}

// scripts/release/publish.sh and set-version.sh (crates.io publishing, README "Releases →
// crates.io"), run against a throwaway workspace and a local sparse index: no network.
// CI's `test` job skips the tests named `changelog_`, `first_publish_`, `publish_`, `release_` and
// `set_version_` on a pull request that changes none of their inputs (`release_tests` in
// scripts/ci/changes.sh): a release-script test takes one of those names, and no other test does.
/// A fresh directory for one test, removed when it drops, on a failed assertion too (tot-testkit).
#[cfg(unix)]
fn scratch(name: &str) -> tot_testkit::Scratch {
    tot_testkit::Scratch::new(&format!("e2e-{name}"))
}

#[cfg(unix)]
fn write(path: &std::path::Path, text: &str) {
    std::fs::create_dir_all(path.parent().expect("path has a parent")).expect("create parent dir");
    std::fs::write(path, text).expect("write file");
}

#[cfg(unix)]
fn script(name: &str) -> std::path::PathBuf {
    repo_root().join("scripts/release").join(name)
}

/// Runs publish.sh `cmd` in `ws` with a local index and a cargo stand-in that records every call
/// except `metadata`. Returns (success, stdout, recorded cargo calls).
#[cfg(unix)]
fn publish_sh(ws: &std::path::Path, index: &std::path::Path, cmd: &str) -> (bool, String, String) {
    release_sh_with_fake_cargo("publish.sh", ws, index, &[cmd])
}

/// Runs the release script `name` with `args`, as `publish_sh` does.
#[cfg(unix)]
fn release_sh_with_fake_cargo(name: &str, ws: &std::path::Path, index: &std::path::Path, args: &[&str]) -> (bool, String, String) {
    let calls = ws.join("calls");
    let _ = std::fs::remove_file(&calls);
    let fake = ws.join("fake-cargo");
    write(&fake, &format!("#!/bin/sh\nif [ \"$1\" = metadata ]; then exec cargo \"$@\"; fi\necho \"$*\" >> '{}'\n", calls.display()));
    std::fs::set_permissions(&fake, std::os::unix::fs::PermissionsExt::from_mode(0o755)).expect("chmod fake cargo");
    let out = std::process::Command::new("bash")
        .arg(script(name))
        .args(args)
        .current_dir(ws)
        .env("CARGO", &fake)
        .env("CRATES_INDEX", index)
        .env("GITHUB_REPOSITORY", "owner/repo")
        .output()
        .expect("run a release script");
    let recorded = std::fs::read_to_string(&calls).unwrap_or_default();
    (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned(), recorded)
}

/// A workspace of `ab`, `abc` and `beta` at 0.2.0, plus `gamma`, which keeps `publish = false`.
#[cfg(unix)]
fn publish_workspace(name: &str) -> tot_testkit::Scratch {
    let ws = scratch(name);
    write(&ws.join("Cargo.toml"), "[workspace]\nresolver = \"3\"\nmembers = [\"ab\", \"abc\", \"beta\", \"gamma\"]\n");
    for krate in ["ab", "abc", "beta", "gamma"] {
        let publish = if krate == "gamma" { "publish = false\n" } else { "" };
        write(
            &ws.join(krate).join("Cargo.toml"),
            &format!("[package]\nname = \"{krate}\"\nversion = \"0.2.0\"\nedition = \"2024\"\n{publish}"),
        );
        write(&ws.join(krate).join("src/lib.rs"), "");
    }
    ws
}

#[cfg(unix)]
fn index_line(name: &str, vers: &str) -> String {
    format!("{{\"name\":\"{name}\",\"vers\":\"{vers}\"}}\n")
}

/// `publish_workspace` with its sparse index (layout 2/ab, 3/a/abc, be/ta/beta): `ab` is up,
/// `abc` has only an older release, `beta` has none. Returns (workspace, index).
#[cfg(unix)]
fn publish_workspace_with_index(name: &str) -> (tot_testkit::Scratch, std::path::PathBuf) {
    let ws = publish_workspace(name);
    let index = ws.join("index");
    write(&index.join("2/ab"), &index_line("ab", "0.2.0"));
    write(&index.join("3/a/abc"), &index_line("abc", "0.1.0"));
    (ws, index)
}

// publish.sh's cases are separate tests, each on its own workspace, so nextest runs them in
// parallel.

#[test]
#[cfg(unix)]
fn publish_lists_packages_and_finds_the_crates_not_on_the_index() {
    let (ws, index) = publish_workspace_with_index("publish-list");
    let (ok, out, calls) = publish_sh(&ws, &index, "list");
    assert!(ok && calls.is_empty());
    assert_eq!(out, "ab 0.2.0\nabc 0.2.0\nbeta 0.2.0\n", "gamma has publish = false");
    let (ok, _, calls) = publish_sh(&ws, &index, "package");
    assert!(ok);
    assert_eq!(calls, "package --locked -p ab -p abc -p beta\n", "package covers every publishable crate");
    let (ok, out, _) = publish_sh(&ws, &index, "pending");
    assert!(ok);
    assert_eq!(out, "abc 0.2.0\nbeta 0.2.0\n");
    let (ok, out, _) = publish_sh(&ws, &index, "unpublished");
    assert!(ok);
    assert_eq!(out, "beta\n", "only beta has no version at all: trusted publishing can't create it");
}

#[test]
#[cfg(unix)]
fn publish_skips_crates_on_the_index() {
    let (ws, index) = publish_workspace_with_index("publish");
    let (ok, _, calls) = publish_sh(&ws, &index, "semver");
    assert!(ok);
    assert_eq!(calls, "semver-checks check-release -p abc\n", "beta has no earlier release to compare with");
    let (ok, _, calls) = publish_sh(&ws, &index, "publish");
    assert!(ok);
    assert_eq!(calls, "publish --locked -p abc -p beta\n");
}

#[test]
#[cfg(unix)]
fn publish_rerun_carries_on_and_a_finished_release_publishes_nothing() {
    let (ws, index) = publish_workspace_with_index("publish-rerun");
    // Stopped after abc reached the index (a rate limit, say): the rerun carries on with beta.
    write(&index.join("3/a/abc"), &(index_line("abc", "0.1.0") + &index_line("abc", "0.2.0")));
    let (ok, _, calls) = publish_sh(&ws, &index, "publish");
    assert!(ok);
    assert_eq!(calls, "publish --locked -p beta\n");

    // Everything is up: rerunning the release publishes nothing and succeeds.
    write(&index.join("be/ta/beta"), &index_line("beta", "0.2.0"));
    let (ok, out, calls) = publish_sh(&ws, &index, "publish");
    assert!(ok, "{out}");
    assert!(calls.is_empty(), "a finished release published again: {calls}");
    let (ok, _, calls) = publish_sh(&ws, &index, "semver");
    assert!(ok && calls.is_empty());
}

#[test]
#[cfg(unix)]
fn publish_api_checks_released_crates_as_a_minor_release_until_bumped() {
    let ws = publish_workspace("publish-api");
    let index = ws.join("index");
    // `ab` is at its published version (a PR between releases), `abc` is bumped past its release
    // (a release PR), `beta` has never been published: no baseline.
    write(&index.join("2/ab"), &index_line("ab", "0.2.0"));
    write(&index.join("3/a/abc"), &index_line("abc", "0.1.0"));

    let (ok, out, calls) = publish_sh(&ws, &index, "released");
    assert!(ok && calls.is_empty());
    assert_eq!(out, "ab 0.2.0\nabc 0.2.0\n", "beta has no release");
    let (ok, _, calls) = publish_sh(&ws, &index, "api");
    assert!(ok);
    assert_eq!(
        calls, "semver-checks check-release -p ab --release-type minor\nsemver-checks check-release -p abc\n",
        "an unbumped crate is checked as a minor release, a bumped one as its bump"
    );
}

/// Runs preflight.sh at `level` in `ws`, with a gh stand-in that answers 404 for the environments
/// in `missing` and 200 for the rest. Returns (success, stdout).
#[cfg(unix)]
fn preflight_sh(ws: &std::path::Path, index: &std::path::Path, level: &str, missing: &[&str]) -> (bool, String) {
    let bin = ws.join("bin");
    let mut gh = String::from("#!/bin/sh\ncase \"$2\" in\n");
    for env in missing {
        gh.push_str(&format!("  */environments/{env}) echo 'gh: Not Found (HTTP 404)' >&2; exit 1 ;;\n"));
    }
    gh.push_str("esac\nexit 0\n");
    write(&bin.join("gh"), &gh);
    std::fs::set_permissions(bin.join("gh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).expect("chmod fake gh");
    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap_or_default());
    let out = std::process::Command::new("bash")
        .arg(script("preflight.sh"))
        .arg(level)
        .current_dir(ws)
        .env("PATH", path)
        .env("CRATES_INDEX", index)
        .env("GITHUB_REPOSITORY", "owner/repo")
        .output()
        .expect("run preflight.sh");
    (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
#[cfg(unix)]
fn release_preflight_fails_on_unpublished_crates_and_warns_on_missing_environments() {
    let ws = publish_workspace("preflight");
    let index = ws.join("index");
    write(&index.join("2/ab"), &index_line("ab", "0.2.0"));
    write(&index.join("3/a/abc"), &index_line("abc", "0.1.0"));

    let (ok, out) = preflight_sh(&ws, &index, "error", &["crates-io"]);
    assert!(!ok, "a release fails in its first job:\n{out}");
    assert!(out.contains("::error::crates never published: beta "), "{out}");
    assert!(out.contains("::warning::environment 'crates-io' is missing"), "a missing environment only warns: {out}");
    assert!(!out.contains("'release' is missing"), "{out}");

    let (ok, out) = preflight_sh(&ws, &index, "warning", &["crates-io"]);
    assert!(ok, "a dry run only warns:\n{out}");
    assert!(out.contains("::warning::crates never published: beta "), "{out}");

    write(&index.join("be/ta/beta"), &index_line("beta", "0.1.0"));
    let (ok, out) = preflight_sh(&ws, &index, "error", &[]);
    assert!(ok, "{out}");
    assert!(out.starts_with("release setup: ok (release crates-io;"), "{out}");

    let (ok, out) = preflight_sh(&ws, &index, "Error", &[]);
    assert!(!ok && out.is_empty(), "an unknown level is a usage error, not a silent pass: {out}");
}

#[test]
#[cfg(unix)]
fn first_publish_publishes_only_crates_the_index_has_never_seen() {
    let ws = publish_workspace("first-publish");
    let index = ws.join("index");
    // `ab` is up to date and `abc` has an older release: neither is new, so neither goes up with
    // the personal token (abc 0.2.0 waits for the release). `beta` was never published.
    write(&index.join("2/ab"), &index_line("ab", "0.2.0"));
    write(&index.join("3/a/abc"), &index_line("abc", "0.1.0"));
    let (ok, out, calls) = release_sh_with_fake_cargo("first-publish.sh", &ws, &index, &[]);
    assert!(ok, "{out}");
    assert_eq!(calls, "publish --locked -p beta\n");
    assert!(out.contains("Never published (1): beta "), "{out}");
    assert!(out.contains("https://crates.io/crates/beta/settings/new-trusted-publisher"), "{out}");
    assert!(out.contains("Repository owner: owner   Repository name: repo"), "{out}");
}

#[test]
#[cfg(unix)]
fn publish_is_a_no_op_when_no_crate_opts_in() {
    let ws = scratch("publish-none");
    write(&ws.join("Cargo.toml"), "[package]\nname = \"solo\"\nversion = \"0.1.0\"\nedition = \"2024\"\npublish = false\n");
    write(&ws.join("src/lib.rs"), "");
    let index = ws.join("index");
    for cmd in ["list", "pending", "package", "semver", "released", "api", "publish", "unpublished"] {
        let (ok, _, calls) = publish_sh(&ws, &index, cmd);
        assert!(ok, "{cmd} failed with nothing publishable");
        assert!(calls.is_empty(), "{cmd} ran cargo with nothing publishable: {calls}");
    }
}

#[test]
#[cfg(unix)]
fn publish_stops_when_the_index_cannot_be_read() {
    let ws = publish_workspace("publish-down");
    // A port nothing listens on: the lookup fails, which must never read as "not published".
    let port = std::net::TcpListener::bind("127.0.0.1:0").expect("bind").local_addr().expect("addr").port();
    let index = std::path::PathBuf::from(format!("http://127.0.0.1:{port}"));
    for cmd in ["pending", "semver", "released", "api", "publish"] {
        let (ok, _, calls) = publish_sh(&ws, &index, cmd);
        assert!(!ok, "{cmd} succeeded without the index");
        assert!(calls.is_empty(), "{cmd} ran cargo without the index: {calls}");
    }
}

// A crate can package a generated, gitignored file, which cargo counts as uncommitted. publish.sh checks the tree itself instead: a clean tree (ignored files aside) passes
// --allow-dirty, and a modified or untracked file stops the run before cargo.
#[test]
#[cfg(unix)]
fn publish_allows_ignored_files_but_stops_on_uncommitted_changes() {
    let ws = publish_workspace("publish-dirty");
    let index = ws.join("index");
    write(&ws.join(".gitignore"), "/index/\n/calls\n/fake-cargo\n/target/\n/ab/dist/\n");
    git(&ws, &["init", "-q"]);
    git(&ws, &["add", "-A"]);
    git(&ws, &["commit", "-qm", "init"]);
    write(&ws.join("ab/dist/index.html"), "<!doctype html>");

    for (cmd, expected) in [
        ("package", "package --locked --allow-dirty -p ab -p abc -p beta\n"),
        ("publish", "publish --locked --allow-dirty -p ab -p abc -p beta\n"),
    ] {
        let (ok, out, calls) = publish_sh(&ws, &index, cmd);
        assert!(ok, "{cmd} failed on a clean tree: {out}");
        assert_eq!(calls, expected, "an ignored file is not a change");
    }

    write(&ws.join("beta/src/lib.rs"), "pub fn edited() {}\n");
    write(&ws.join("notes.txt"), "untracked");
    for cmd in ["package", "publish"] {
        let (ok, _, calls) = publish_sh(&ws, &index, cmd);
        assert!(!ok, "{cmd} ran with uncommitted changes");
        assert!(calls.is_empty(), "{cmd} ran cargo with uncommitted changes: {calls}");
    }
    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
#[cfg(unix)]
fn set_version_rewrites_the_workspace_version_and_internal_pins() {
    let dir = scratch("set-version");
    write(&dir.join("Cargo.toml"), &repo_file("Cargo.toml"));
    let run = |v: &str| {
        std::process::Command::new("bash").arg(script("set-version.sh")).arg(v).current_dir(&dir).output().expect("run set-version.sh")
    };

    let out = run("1.2.3-rc.1");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let root = std::fs::read_to_string(dir.join("Cargo.toml")).expect("read Cargo.toml");
    assert!(root.contains("[workspace.package]\nversion = \"1.2.3-rc.1\"\n"));
    let pins: Vec<&str> = root.lines().filter(|l| l.starts_with("tot-") && l.contains("path = ")).collect();
    assert!(pins.len() >= 3, "internal deps not found: {pins:?}");
    for pin in pins {
        assert!(pin.ends_with(", version = \"=1.2.3-rc.1\" }"), "pin not rewritten: {pin}");
    }

    assert_eq!(run("1.2").status.code(), Some(2), "a malformed version is refused");
}

// The release-PR flow (README "Releases"): changelog.sh, release.sh and notes.sh,
// run against throwaway git repositories with a local bare origin and stand-ins for cargo and gh.

/// Runs `git args` in `dir` with a fixed identity; panics on failure. Returns stdout.
#[cfg(unix)]
fn git(dir: &std::path::Path, args: &[&str]) -> String {
    let out = std::process::Command::new("git")
        .args([
            "-c",
            "user.name=tot-e2e",
            "-c",
            "user.email=tot-e2e@example.invalid",
            "-c",
            "init.defaultBranch=main",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "tag.gpgsign=false",
        ])
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run git");
    assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

/// Runs a release script in `dir` with `env`; returns (exit code, stdout, stderr).
#[cfg(unix)]
fn release_script(dir: &std::path::Path, name: &str, args: &[&str], env: &[(&str, &str)]) -> (Option<i32>, String, String) {
    let out = std::process::Command::new("bash")
        .arg(script(name))
        .args(args)
        .current_dir(dir)
        .envs(env.iter().copied())
        .env("GIT_AUTHOR_NAME", "tot-e2e")
        .env("GIT_AUTHOR_EMAIL", "tot-e2e@example.invalid")
        .env("GIT_COMMITTER_NAME", "tot-e2e")
        .env("GIT_COMMITTER_EMAIL", "tot-e2e@example.invalid")
        .output()
        .unwrap_or_else(|e| panic!("run {name}: {e}"));
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[cfg(unix)]
const CHANGELOG: &str = "# Changelog\n\n## [Unreleased]\n\n### Fixed\n\n- the thing\n\n## [0.1.0] - 2026-01-01\n\n- first\n";

/// A repository holding this checkout's Cargo.toml plus `changelog`, with
/// one commit on `main`.
#[cfg(unix)]
fn release_repo(name: &str, changelog: &str) -> tot_testkit::Scratch {
    let dir = scratch(name);
    write(&dir.join("Cargo.toml"), &repo_file("Cargo.toml"));
    write(&dir.join("CHANGELOG.md"), changelog);
    git(&dir, &["init", "-q"]);
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-qm", "init"]);
    dir
}

#[test]
#[cfg(unix)]
fn changelog_cut_moves_unreleased_entries_under_the_version() {
    let dir = scratch("changelog");
    write(&dir.join("CHANGELOG.md"), CHANGELOG);
    let (code, _, err) = release_script(&dir, "changelog.sh", &["cut", "0.2.0", "2026-12-11"], &[]);
    assert_eq!(code, Some(0), "{err}");
    let got = std::fs::read_to_string(dir.join("CHANGELOG.md")).expect("read CHANGELOG.md");
    assert_eq!(
        got,
        "# Changelog\n\n## [Unreleased]\n\n## [0.2.0] - 2026-12-11\n\n### Fixed\n\n- the thing\n\n## [0.1.0] - 2026-01-01\n\n- first\n"
    );
    let (_, out, _) = release_script(&dir, "changelog.sh", &["section", "0.2.0"], &[]);
    assert_eq!(out, "### Fixed\n\n- the thing\n", "section is trimmed of blank lines");
    let (_, out, _) = release_script(&dir, "changelog.sh", &["section", "0.1.0"], &[]);
    assert_eq!(out, "- first\n");

    // Unreleased is now empty, and 0.2.0 exists: both refuse.
    let (code, _, err) = release_script(&dir, "changelog.sh", &["cut", "0.3.0", "2026-12-12"], &[]);
    assert_eq!(code, Some(1));
    assert!(err.contains("nothing under"), "{err}");
    write(&dir.join("CHANGELOG.md"), &CHANGELOG.replace("## [0.1.0]", "## [0.2.0]"));
    let (code, _, err) = release_script(&dir, "changelog.sh", &["cut", "0.2.0", "2026-12-12"], &[]);
    assert_eq!(code, Some(1));
    assert!(err.contains("already has a [0.2.0]"), "{err}");
}

/// AGENTS.md is read on every agent turn, so its size is a cost on every turn: it keeps its
/// sections in order and within a byte budget (issue #36). Grow the rules by moving detail into
/// docs/, not by raising the budget.
#[test]
fn agents_md_keeps_its_sections_and_size_budget() {
    let agents = repo_file("AGENTS.md");
    let sections: Vec<&str> = agents.lines().filter_map(|l| l.strip_prefix("## ")).collect();
    assert_eq!(
        sections,
        ["Working rules", "Layout", "Benchmarks and public docs", "CI", "Build & validate", "Unsafe boundaries", "Map"],
        "AGENTS.md sections changed: update this list and docs/development.md together"
    );
    let map = agents.find("\n## Map\n").expect("a Map section");
    let (rules, map) = agents.split_at(map);
    // Measured with the template's names: a renamed copy's longer prefix (tot_core -> acme_core) isn't
    // growth, and the budget would otherwise depend on the name chosen in init.py.
    let (rules_len, map_len) = (len_as_template(rules), len_as_template(map));
    assert!(rules_len <= 9_000, "AGENTS.md rules are {rules_len} bytes (as the template), over the 9,000 budget");
    assert!(map_len <= 3_000, "AGENTS.md Map is {map_len} bytes (as the template), over the 3,000 budget: one line per crate");
    assert!(!agents.contains("Push directly to `main`"), "branch and PR, never push to main");
}

/// `text`'s length in bytes with the names init.py gave this copy (`.template.toml`'s `name` and
/// `bin`) counted as the template's `tot`; the plain length in the template itself.
fn len_as_template(text: &str) -> usize {
    let Ok(origin) = std::fs::read_to_string(repo_root().join(".template.toml")) else { return text.len() };
    let field = |key: &str| {
        origin.lines().find_map(|l| l.strip_prefix(&format!("{key} = \"")).and_then(|v| v.strip_suffix('"')).map(str::to_owned))
    };
    let (Some(name), Some(bin)) = (field("name"), field("bin")) else { return text.len() };
    let upper = name.to_uppercase();
    let prefixes = [format!("{name}-"), format!("{name}_"), format!("{upper}_")];
    let extra = |word: &str| word.len().saturating_sub(2);
    let growth: usize = text
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .map(|token| {
            if token == bin {
                extra(&bin)
            } else if prefixes.iter().any(|p| token.starts_with(p.as_str())) {
                extra(&name)
            } else {
                0
            }
        })
        .sum();
    text.len().saturating_sub(growth)
}

/// The rows of the README table under `heading`: each row's first cell.
fn readme_table_keys(heading: &str) -> Vec<String> {
    let readme = repo_file("README.md");
    let at = readme.find(&format!("\n{heading}\n")).unwrap_or_else(|| panic!("README has no {heading}"));
    let body = &readme[at + heading.len() + 2..];
    let body = &body[..body.find("\n#").unwrap_or(body.len())];
    body.lines()
        .filter(|l| l.starts_with("| `"))
        .map(|l| l.trim_start_matches("| ").split(" |").next().unwrap_or_default().to_owned())
        .collect()
}

// `tot eval`: the fixture model and dataset in tests/eval/ (docs/evals.md). The model is
// hand-written: bias -1, weight 2 on `name_secret_word`, `prefix_auth_scheme`,
// `surrounding_secret_word` and `provider_prefix`, -2 on `file_test_path`, 0 elsewhere. Its margins
// on the ten examples are 3 (r01), 1 (r02, r03, r07, r09, r10) and -1 (the rest).

/// `tot eval` with `args`, from the repository root.
fn tot_eval(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_tot")).current_dir(repo_root()).arg("eval").args(args).output().expect("tot eval")
}

const EVAL_MODEL: &str = "apps/tot/tests/eval/model.json";
const EVAL_DATASET: &str = "apps/tot/tests/eval/dataset";

/// Writes a dataset in `dir`: the fixture's manifest over `lines`, with the count and id made to
/// match when the lines parse (a malformed line is refused before the id is checked).
fn eval_dataset(dir: &std::path::Path, lines: &str) -> String {
    use tot_core::dataset::{Limits, Manifest, parse_examples, version_id};
    let mut m = Manifest::parse(&repo_file(&format!("{EVAL_DATASET}/manifest.json")), &Limits::default()).expect("fixture manifest");
    if let Ok(ex) = parse_examples(lines.as_bytes(), &m.labels, &Limits::default()) {
        m.examples.count = ex.len() as u64;
        m.examples.id = version_id(&m, &ex);
    }
    std::fs::create_dir_all(dir).expect("mkdir dataset");
    std::fs::write(dir.join("manifest.json"), serde_json::to_string_pretty(&m).expect("manifest json")).expect("write manifest");
    std::fs::write(dir.join("examples.jsonl"), lines).expect("write examples");
    dir.to_str().expect("utf-8 path").to_owned()
}

/// The text and JSON reports of the fixture are the committed goldens, byte for byte, and the JSON
/// holds the metrics worked out by hand. To change the goldens on purpose, run the two commands
/// in each assertion's message from the repository root.
#[test]
fn eval_reports_match_the_goldens() {
    let args = [EVAL_MODEL, EVAL_DATASET, "--positive", "secret", "--fp-cost", "1", "--fn-cost", "5", "--slice", "source"];
    let text = tot_eval(&args);
    assert!(text.status.success(), "{}", String::from_utf8_lossy(&text.stderr));
    assert_eq!(
        String::from_utf8_lossy(&text.stdout),
        repo_file("apps/tot/tests/eval/report.txt"),
        "tot eval {} > report.txt",
        args.join(" ")
    );

    let manifest = format!("{EVAL_DATASET}/manifest.json");
    let json_args =
        [EVAL_MODEL, &manifest, "--positive", "secret", "--fp-cost", "1", "--fn-cost", "5", "--slice", "source", "--format", "json"];
    let json = tot_eval(&json_args);
    assert!(json.status.success(), "{}", String::from_utf8_lossy(&json.stderr));
    let body = String::from_utf8_lossy(&json.stdout);
    assert_eq!(body, repo_file("apps/tot/tests/eval/report.json"), "tot eval {} > report.json", json_args.join(" "));

    // By hand: positives r01 (3), r02, r03, r09 (1), r04 (-1); negatives r07, r10 (1), r05, r06,
    // r08 (-1). At threshold 0: TP 4, FP 2, TN 3, FN 1.
    let v: Value = serde_json::from_str(&body).expect("json report");
    assert_eq!(v["version"], 1);
    assert_eq!(v["threshold"], 0.0, "the model's own threshold");
    let all = &v["all"];
    assert_eq!(all["confusion"], serde_json::json!({"true_positives": 4, "false_positives": 2, "true_negatives": 3, "false_negatives": 1}));
    assert_eq!(all["precision"], 4.0 / 6.0);
    assert_eq!(all["recall"], 0.8);
    assert_eq!(all["f1"], 8.0 / 11.0);
    // ROC (0,0) (0,0.2) (0.4,0.8) (1,1): 0.4·0.5 + 0.6·0.9 = 0.74. PR (0,1) (0.2,1) (0.8,2/3)
    // (1,0.5): 0.2 + 0.6·5/6 + 0.2·7/12 = 49/60.
    assert!((all["roc"]["auc"].as_f64().expect("roc auc") - 0.74).abs() < 1e-12);
    assert!((all["pr"]["auc"].as_f64().expect("pr auc") - 49.0 / 60.0).abs() < 1e-12);
    assert_eq!(all["roc"]["points"].as_array().map(Vec::len), Some(4), "the JSON keeps the curve points");
    // Cost: 2 false positives at 1, 1 false negative at 5.
    assert_eq!(all["cost"], serde_json::json!({"total": 7.0, "per_example": 0.7}));
    let slices: Vec<(Value, u64)> = v["slices"]
        .as_array()
        .expect("slices")
        .iter()
        .map(|s| (s["value"].clone(), s["metrics"]["examples"].as_u64().expect("count")))
        .collect();
    assert_eq!(slices, [(Value::Null, 1), (Value::from("code"), 5), (Value::from("config"), 4)]);
}

/// Each reserved context key (`name`, `prefix`, `path`, `surrounding`) reaches the features: the
/// same value scores differently with it than without, and so lands on the other side of 0.
#[test]
fn eval_reads_the_context_keys_from_meta() {
    let tmp = tot_testkit::Scratch::new("e2e-eval-context");
    let confusion = |case: &str, meta: &str| {
        let line = format!("{{\"id\":\"x\",\"input\":\"some-example-value\",\"label\":\"secret\"{meta}}}\n");
        let ds = eval_dataset(&tmp.join(case), &line);
        let out = tot_eval(&[EVAL_MODEL, &ds, "--positive", "secret", "--format", "json"]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let v: Value = serde_json::from_slice(&out.stdout).expect("json");
        v["all"]["confusion"].clone()
    };
    let tp = serde_json::json!({"true_positives": 1, "false_positives": 0, "true_negatives": 0, "false_negatives": 0});
    let fn_ = serde_json::json!({"true_positives": 0, "false_positives": 0, "true_negatives": 0, "false_negatives": 1});
    assert_eq!(confusion("none", ""), fn_, "no context: margin -1");
    assert_eq!(confusion("name", r#","meta":{"name":"password"}"#), tp, "name");
    assert_eq!(confusion("prefix", r#","meta":{"prefix":"Authorization: Bearer "}"#), tp, "prefix");
    assert_eq!(confusion("surrounding", r#","meta":{"surrounding":"the api token is below"}"#), tp, "surrounding");
    // A test path lowers the score: with a secret name it is 1 - 2 = -1 again.
    assert_eq!(confusion("path", r#","meta":{"name":"password","path":"tests/fixtures/app.env"}"#), fn_, "path");
    // Another meta key is not context.
    assert_eq!(confusion("other", r#","meta":{"note":"password"}"#), fn_, "only the reserved keys");
}

/// `--slice` on a context key groups by it like any other column, a missing key first.
#[test]
fn eval_slices_by_a_context_key() {
    let out = tot_eval(&[EVAL_MODEL, EVAL_DATASET, "--positive", "secret", "--slice", "name"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let heads: Vec<&str> = text.lines().filter(|l| l.starts_with("slice ")).collect();
    assert_eq!(
        heads,
        [
            "slice name missing: 7 examples, 3 positive, 4 negative",
            "slice name=\"api_token\": 1 examples, 0 positive, 1 negative",
            "slice name=\"db_password\": 1 examples, 1 positive, 0 negative",
            "slice name=\"password\": 1 examples, 1 positive, 0 negative",
        ]
    );
    assert!(!text.contains("cost:"), "no cost section without both costs");
}

/// What `tot eval` refuses, each with a clear error and a failing exit code: a missing
/// `--positive` (a usage error, 2), and, exiting 1, a label the dataset doesn't have, a model that
/// doesn't read the string features, a malformed line (named), and one cost without the other.
#[test]
fn eval_refuses_bad_input() {
    let err = |out: &std::process::Output| String::from_utf8_lossy(&out.stderr).into_owned();

    let out = tot_eval(&[EVAL_MODEL, EVAL_DATASET]);
    assert_eq!(out.status.code(), Some(2), "{}", err(&out));
    assert!(err(&out).contains("--positive"), "{}", err(&out));

    let out = tot_eval(&[EVAL_MODEL, EVAL_DATASET, "--positive", "spam"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("--positive \"spam\" is not one of the dataset's labels: not_secret, secret"), "{}", err(&out));

    let out = tot_eval(&["crates/tot-model/tests/golden/toy.json", EVAL_DATASET, "--positive", "secret"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("does not read tot's string features (tot-string-features-v2)"), "{}", err(&out));
    assert!(err(&out).contains("the model takes 3 features; this feature set has"), "{}", err(&out));

    let tmp = tot_testkit::Scratch::new("e2e-eval-refuses");
    let lines = concat!(
        "{\"id\":\"a\",\"input\":\"x\",\"label\":\"secret\"}\n",
        "{\"id\":\"b\",\"input\":\"y\",\"label\":\"secret\",\"extra\":1}\n",
    );
    let ds = eval_dataset(&tmp.join("malformed"), lines);
    let out = tot_eval(&[EVAL_MODEL, &ds, "--positive", "secret"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("dataset line 2:"), "{}", err(&out));

    let out = tot_eval(&[EVAL_MODEL, EVAL_DATASET, "--positive", "secret", "--fp-cost", "1"]);
    assert_eq!(out.status.code(), Some(2), "{}", err(&out));
    assert!(err(&out).contains("--fn-cost"), "{}", err(&out));
}

/// An empty dataset is reported, not refused: no rows, every rate undefined (docs/evals.md).
#[test]
fn eval_reports_an_empty_dataset() {
    let tmp = tot_testkit::Scratch::new("e2e-eval-empty");
    let ds = eval_dataset(&tmp.join("empty"), "");
    let out = tot_eval(&[EVAL_MODEL, &ds, "--positive", "secret", "--format", "json", "--fp-cost", "1", "--fn-cost", "1"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: Value = serde_json::from_slice(&out.stdout).expect("json");
    let all = &v["all"];
    assert_eq!(all["examples"], 0);
    for metric in ["precision", "recall", "f1"] {
        assert!(all[metric].is_null(), "{metric}: {all}");
    }
    assert!(all["roc"]["auc"].is_null() && all["pr"]["auc"].is_null() && all["calibration"]["brier"].is_null(), "{all}");
    assert_eq!(all["cost"], serde_json::json!({"total": 0.0, "per_example": null}));
}

/// `--out` writes the report to a file and says so; the file is the same as stdout would be.
#[test]
fn eval_writes_the_report_with_out() {
    let tmp = tot_testkit::Scratch::new("e2e-eval-out");
    let path = tmp.join("report.json");
    let p = path.to_str().expect("utf-8 path");
    let out = tot_eval(&[EVAL_MODEL, EVAL_DATASET, "--positive", "secret", "--format", "json", "--out", p]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), format!("wrote {p}\n"));
    let stdout = tot_eval(&[EVAL_MODEL, EVAL_DATASET, "--positive", "secret", "--format", "json"]);
    assert_eq!(std::fs::read(&path).expect("report written"), stdout.stdout);
}

/// `--out` to a path that is a directory fails the rename; the temp file is removed, not left.
#[test]
fn eval_out_to_a_directory_leaves_no_temp_file() {
    let tmp = tot_testkit::Scratch::new("e2e-eval-out-dir");
    let dir = tmp.join("outdir");
    std::fs::create_dir_all(&dir).expect("mkdir output dir");
    let out = tot_eval(&[EVAL_MODEL, EVAL_DATASET, "--positive", "secret", "--out", dir.to_str().expect("utf-8 path")]);
    assert!(!out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    let leftovers: Vec<String> = std::fs::read_dir(tmp.path())
        .expect("read scratch")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .filter(|n| n.contains(".tmp-"))
        .collect();
    assert_eq!(leftovers, Vec::<String>::new(), "no temp file left behind");
}

/// A negative cost is refused saying costs must be 0 or more, not as an unexpected argument;
/// `-inf` is still the finite-number usage error.
#[test]
fn eval_refuses_a_negative_cost() {
    for (fp, fn_) in [("-1", "5"), ("1", "-5")] {
        let out = tot_eval(&[EVAL_MODEL, EVAL_DATASET, "--positive", "secret", "--fp-cost", fp, "--fn-cost", fn_]);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(1), "{err}");
        assert!(err.contains("--fp-cost and --fn-cost must be 0 or more"), "{err}");
        assert!(!err.contains("unexpected argument"), "{err}");
    }
    let out = tot_eval(&[EVAL_MODEL, EVAL_DATASET, "--positive", "secret", "--fp-cost", "-inf", "--fn-cost", "5"]);
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("is not a finite number"), "{err}");
}

// `tot eval --save` and `--accept`: the report file and the baseline next to the model
// (docs/evals.md, "Report files and baselines"). The model is copied into a scratch directory so
// its `model.json.eval/` lands there.

const EVAL_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// `tot eval` with `args` and the date pinned to `epoch` (`SOURCE_DATE_EPOCH`), from the
/// repository root.
fn tot_eval_at(epoch: u64, args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_tot"))
        .current_dir(repo_root())
        .env("SOURCE_DATE_EPOCH", epoch.to_string())
        .arg("eval")
        .args(args)
        .output()
        .expect("tot eval")
}

/// Copies the fixture model into `dir` and returns its path.
fn eval_model_in(dir: &std::path::Path) -> String {
    std::fs::create_dir_all(dir).expect("mkdir model dir");
    let path = dir.join("model.json");
    std::fs::write(&path, repo_file(EVAL_MODEL)).expect("copy model");
    path.to_str().expect("utf-8 path").to_owned()
}

/// `--save` writes `<model>.eval/report.json`, the committed golden byte for byte (keys sorted,
/// the date from `SOURCE_DATE_EPOCH`, the commit from `--commit`), and reads it back: the file
/// parses to the report `--format json` prints, and stdout is what it is without `--save`. A new
/// date changes one line. To change the golden on purpose, run the command in the assertion's
/// message with `SOURCE_DATE_EPOCH=1765800000` and copy `model.json.eval/report.json`.
#[test]
fn eval_saves_a_report_file_and_reads_it_back() {
    use tot_model::metrics::Report;
    use tot_model::metrics::file::ReportFile;
    let tmp = tot_testkit::Scratch::new("e2e-eval-save");
    let model = eval_model_in(&tmp.join("m"));
    let args = [&model, EVAL_DATASET, "--positive", "secret", "--fp-cost", "1", "--fn-cost", "5", "--slice", "source", "--format", "json"];
    let save = [&args[..], &["--save", "--commit", EVAL_COMMIT]].concat();
    let out = tot_eval_at(1_765_800_000, &save);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let path = tmp.join("m").join("model.json.eval").join("report.json");
    assert_eq!(String::from_utf8_lossy(&out.stderr), format!("wrote {}\n", path.display()));
    assert!(!tmp.join("m/model.json.eval/baseline.json").exists(), "--save accepts nothing");
    let written = std::fs::read_to_string(&path).expect("report file");
    assert_eq!(written, repo_file("apps/tot/tests/eval/report-file.json"), "tot eval {}", save.join(" "));

    let plain = tot_eval(&args);
    assert_eq!(out.stdout, plain.stdout, "--save leaves stdout alone");
    let printed: Report = serde_json::from_slice(&plain.stdout).expect("json report");
    let file = ReportFile::parse(written.as_bytes()).expect("the file reads back");
    assert_eq!(file.report, printed, "round trip");
    assert_eq!(file.to_json(), written);
    assert_eq!((file.date.as_str(), file.commit.as_deref()), ("2025-12-15T12:00:00Z", Some(EVAL_COMMIT)));

    let later = tot_eval_at(1_765_900_000, &save);
    assert!(later.status.success(), "{}", String::from_utf8_lossy(&later.stderr));
    let again = std::fs::read_to_string(&path).expect("report file");
    let changed: Vec<(&str, &str)> = written.lines().zip(again.lines()).filter(|(a, b)| a != b).collect();
    assert_eq!(changed, [("  \"date\": \"2025-12-15T12:00:00Z\",", "  \"date\": \"2025-12-16T15:46:40Z\",")]);
}

/// `--accept` saves the report and makes it the baseline in one command. A later `--save` on
/// another dataset version is flagged as not comparable with the baseline, which stays; accepting
/// replaces it and says what it replaced. An unreadable baseline stops `--save`; `--accept`
/// replaces it.
#[test]
fn eval_accept_records_a_baseline() {
    use tot_model::metrics::file::ReportFile;
    let err = |out: &std::process::Output| String::from_utf8_lossy(&out.stderr).into_owned();
    let tmp = tot_testkit::Scratch::new("e2e-eval-accept");
    let model = eval_model_in(&tmp.join("m"));
    let report = tmp.join("m").join("model.json.eval").join("report.json");
    let baseline = tmp.join("m").join("model.json.eval").join("baseline.json");
    let run = |dataset: &str, flags: &[&str]| {
        tot_eval_at(1_765_800_000, &[&[model.as_str(), dataset, "--positive", "secret", "--commit", EVAL_COMMIT], flags].concat())
    };

    let out = run(EVAL_DATASET, &["--accept"]);
    assert!(out.status.success(), "{}", err(&out));
    assert_eq!(err(&out), format!("wrote {}\naccepted {}\n", report.display(), baseline.display()));
    let accepted = std::fs::read(&baseline).expect("baseline");
    assert_eq!(accepted, std::fs::read(&report).expect("report"), "the baseline is the report");
    let fixture = ReportFile::parse(&accepted).expect("baseline reads back");

    let lines = concat!(
        "{\"id\":\"a\",\"input\":\"AKIAZZZZEXAMPLE00001\",\"label\":\"secret\",\"meta\":{\"name\":\"password\"}}\n",
        "{\"id\":\"b\",\"input\":\"hello world\",\"label\":\"not_secret\"}\n",
    );
    let other = eval_dataset(&tmp.join("other"), lines);
    let out = run(&other, &["--save"]);
    assert!(out.status.success(), "{}", err(&out));
    let warning = format!(
        "warning: the baseline {} differs from this report in dataset {} (this report: {}); they can't be compared until one is accepted (--accept)",
        baseline.display(),
        fixture.report.dataset,
        ReportFile::parse(&std::fs::read(&report).expect("report")).expect("report reads back").report.dataset
    );
    assert!(err(&out).contains(&warning), "{}", err(&out));
    assert_eq!(std::fs::read(&baseline).expect("baseline"), accepted, "--save leaves the baseline");
    let saved = ReportFile::parse(&std::fs::read(&report).expect("report")).expect("report reads back");
    assert_eq!(
        fixture.check_matches(&saved.report).map_err(|e| e.iter().map(ToString::to_string).collect::<Vec<_>>()),
        Err(vec![format!("it is for dataset {}, not {}", fixture.report.dataset, saved.report.dataset)])
    );

    let out = run(&other, &["--accept"]);
    assert!(out.status.success(), "{}", err(&out));
    assert!(
        err(&out).contains(&format!("note: it replaces a baseline that differs in dataset {}", fixture.report.dataset)),
        "{}",
        err(&out)
    );
    assert_eq!(std::fs::read(&baseline).expect("baseline"), std::fs::read(&report).expect("report"));

    std::fs::write(&baseline, "{\"format\": 9}").expect("corrupt the baseline");
    let out = run(EVAL_DATASET, &["--save"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("report file format 9 is not one this tot reads (1); fix it, or replace it with --accept"), "{}", err(&out));
    let out = run(EVAL_DATASET, &["--accept"]);
    assert!(out.status.success(), "{}", err(&out));
    assert!(err(&out).contains("note: it replaces an unreadable baseline"), "{}", err(&out));
    assert_eq!(std::fs::read(&baseline).expect("baseline"), accepted, "the same report as the first accept");
}

/// A dot in a model's name is part of the name: `v1.2` and `v1.3` have their own eval directories
/// and baselines, and `v1.2.json` keeps its extension.
#[test]
fn eval_directories_of_dotted_model_names_stay_apart() {
    let err = |out: &std::process::Output| String::from_utf8_lossy(&out.stderr).into_owned();
    let tmp = tot_testkit::Scratch::new("e2e-eval-dotted");
    let copy = |name: &str| {
        let dir = tmp.join("m");
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join(name), repo_file(EVAL_MODEL)).expect("copy model");
        dir.join(name).to_str().expect("utf-8 path").to_owned()
    };
    let run = |model: &str, flag: &str| {
        let out = tot_eval_at(1_765_800_000, &[model, EVAL_DATASET, "--positive", "secret", "--commit", EVAL_COMMIT, flag]);
        assert!(out.status.success(), "{}", err(&out));
        out
    };
    let (v12, v13, json) = (copy("v1.2"), copy("v1.3"), copy("v1.2.json"));
    run(&v12, "--accept");
    let out = run(&v13, "--save");
    run(&json, "--save");
    assert!(tmp.join("m/v1.2.eval/baseline.json").exists());
    assert!(tmp.join("m/v1.3.eval/report.json").exists(), "v1.3 has its own directory");
    assert!(!tmp.join("m/v1.3.eval/baseline.json").exists(), "and none of v1.2's baseline");
    assert!(tmp.join("m/v1.2.json.eval/report.json").exists(), "the extension is part of the name");
    assert!(!tmp.join("m/v1.eval").exists(), "no directory for the name cut at its last dot");
    assert!(!err(&out).contains("baseline"), "{}", err(&out));
}

/// Report files are written whole or not at all: a number that is not finite is refused at the
/// command line, or, when a sum overflows, before the file is touched.
#[test]
fn eval_refuses_numbers_that_are_not_finite() {
    let err = |out: &std::process::Output| String::from_utf8_lossy(&out.stderr).into_owned();
    let tmp = tot_testkit::Scratch::new("e2e-eval-finite");
    let model = eval_model_in(&tmp.join("m"));
    for flags in [
        &["--threshold", "inf"][..],
        &["--threshold", "NaN"],
        &["--threshold", "-inf"],
        &["--fp-cost", "inf", "--fn-cost", "1"],
        &["--fp-cost", "1", "--fn-cost", "nan"],
    ] {
        let out = tot_eval(&[&[model.as_str(), EVAL_DATASET, "--positive", "secret"], flags].concat());
        assert_eq!(out.status.code(), Some(2), "{flags:?}: {}", err(&out));
        assert!(err(&out).contains("finite"), "{flags:?}: {}", err(&out));
    }

    let run =
        |flags: &[&str]| tot_eval_at(1_765_800_000, &[&[model.as_str(), EVAL_DATASET, "--positive", "secret", "--save"], flags].concat());
    let out = run(&["--fp-cost", "1", "--fn-cost", "5"]);
    assert!(out.status.success(), "{}", err(&out));
    let report = tmp.join("m/model.json.eval/report.json");
    let good = std::fs::read(&report).expect("report");
    let out = run(&["--fp-cost", "1e308", "--fn-cost", "1e308"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("not finite"), "{}", err(&out));
    assert_eq!(std::fs::read(&report).expect("report"), good, "a good report is not overwritten");
}

/// A repository with one commit, which the git variables of a hook point at: its work tree and its
/// git directory. Not tot's own checkout, which a sandboxed run (Bazel) does not have.
#[cfg(unix)]
fn decoy_repo(tmp: &std::path::Path) -> (std::path::PathBuf, String) {
    let decoy = tmp.join("decoy");
    std::fs::create_dir_all(&decoy).expect("mkdir decoy");
    git(&decoy, &["init", "-q"]);
    git(&decoy, &["commit", "-q", "--allow-empty", "-m", "decoy"]);
    let dir = git(&decoy, &["rev-parse", "--absolute-git-dir"]);
    (decoy, dir)
}

/// The commit is the one where the model file is, whatever git variables the caller exports (git
/// does for hooks and `rebase --exec`): a model outside a repository has none.
#[test]
#[cfg(unix)]
fn eval_commit_ignores_inherited_git_variables() {
    let tmp = tot_testkit::Scratch::new("e2e-eval-git-env");
    let model = eval_model_in(&tmp.join("m"));
    let (_decoy, other) = decoy_repo(&tmp);
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_tot"))
        .current_dir(repo_root())
        .env("SOURCE_DATE_EPOCH", "1765800000")
        .env("GIT_DIR", &other)
        .arg("eval")
        .args([model.as_str(), EVAL_DATASET, "--positive", "secret", "--save"])
        .output()
        .expect("tot eval");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let written = std::fs::read_to_string(tmp.join("m/model.json.eval/report.json")).expect("report");
    assert!(written.contains("\"commit\": null"), "{written}");
}

/// A baseline is for one configuration: `--save` warns of every field that differs from it, the
/// positive label, threshold, costs and slices as well as the ids, and says which.
#[test]
fn eval_save_warns_of_every_field_that_differs_from_the_baseline() {
    let err = |out: &std::process::Output| String::from_utf8_lossy(&out.stderr).into_owned();
    let tmp = tot_testkit::Scratch::new("e2e-eval-config");
    let model = eval_model_in(&tmp.join("m"));
    let run_as = |positive: &str, flags: &[&str]| {
        let out =
            tot_eval_at(1_765_800_000, &[&[model.as_str(), EVAL_DATASET, "--positive", positive, "--commit", EVAL_COMMIT], flags].concat());
        assert!(out.status.success(), "{}", err(&out));
        err(&out)
    };
    let run = |flags: &[&str]| run_as("secret", flags);
    let accepted = run(&["--accept", "--fp-cost", "1", "--fn-cost", "5", "--slice", "source"]);
    assert!(!accepted.contains("note:"), "{accepted}");
    let same = run(&["--save", "--fp-cost", "1", "--fn-cost", "5", "--slice", "source"]);
    assert!(!same.contains("warning"), "the same configuration: {same}");
    let all = run(&["--save", "--threshold", "1.5"]);
    assert!(all.contains("differs from this report in threshold 0 (this report: 1.5); costs false positive 1, false negative 5 (this report: none); slices source ("), "{all}");
    assert!(!all.contains("model sha256") && !all.contains("dataset sha256"), "{all}");
    let label = run_as("not_secret", &["--save", "--fp-cost", "1", "--fn-cost", "5", "--slice", "source"]);
    assert!(label.contains("differs from this report in positive label \"secret\" (this report: \"not_secret\")"), "{label}");
    let note = run(&["--accept", "--threshold", "1.5"]);
    assert!(note.contains("note: it replaces a baseline that differs in threshold 0 (this report: 1.5)"), "{note}");
}

/// The commit and the dirty flag come from git run in the model's directory, whatever git
/// variables the caller exports; a named commit says nothing of the working tree.
#[test]
#[cfg(unix)]
fn eval_records_the_commit_and_whether_the_model_is_dirty() {
    let tmp = tot_testkit::Scratch::new("e2e-eval-dirty");
    let repo = tmp.join("repo");
    let model = eval_model_in(&repo.join("models"));
    git(&repo, &["init", "-q"]);
    let (decoy, other) = decoy_repo(&tmp);
    let save = |extra: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_tot"))
            .current_dir(repo_root())
            .env("SOURCE_DATE_EPOCH", "1765800000")
            // What git exports to a hook: all of it points at another repository.
            .env("GIT_DIR", &other)
            .env("GIT_WORK_TREE", &decoy)
            .env("GIT_INDEX_FILE", tmp.join("not-an-index"))
            .env("GIT_CEILING_DIRECTORIES", tmp.to_str().expect("utf-8"))
            .arg("eval")
            .args([model.as_str(), EVAL_DATASET, "--positive", "secret", "--save"])
            .args(extra)
            .output()
            .expect("tot eval");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let written = std::fs::read_to_string(repo.join("models/model.json.eval/report.json")).expect("report");
        let field = |name: &str| {
            written.lines().find_map(|l| l.trim().strip_prefix(&format!("\"{name}\": "))).map(|v| v.trim_end_matches(',').to_owned())
        };
        (field("commit").expect("commit"), field("dirty").expect("dirty"))
    };
    git(&repo, &["add", "models/model.json"]);
    git(&repo, &["commit", "-q", "-m", "model"]);
    let head = git(&repo, &["rev-parse", "HEAD"]);
    assert_eq!(save(&[]), (format!("\"{head}\""), "false".to_owned()), "a committed model is clean");
    std::fs::write(repo.join("models/model.json"), format!("{} ", repo_file(EVAL_MODEL))).expect("edit model");
    assert_eq!(save(&[]), (format!("\"{head}\""), "true".to_owned()), "an edited model is dirty");
    git(&repo, &["add", "models/model.json"]);
    assert_eq!(save(&[]), (format!("\"{head}\""), "true".to_owned()), "and so is one that is staged");
    git(&repo, &["commit", "-q", "-m", "edit"]);
    let head = git(&repo, &["rev-parse", "HEAD"]);
    std::fs::write(repo.join("models/other.txt"), "not the model").expect("other file");
    assert_eq!(save(&[]), (format!("\"{head}\""), "false".to_owned()), "other files do not count");
    assert_eq!(save(&["--commit", EVAL_COMMIT]), (format!("\"{EVAL_COMMIT}\""), "null".to_owned()), "a named commit: unknown");
    // A model ignored and never committed is not in the commit either.
    git(&repo, &["rm", "-q", "--cached", "models/model.json"]);
    std::fs::write(repo.join(".gitignore"), "models/model.json\n").expect("gitignore");
    git(&repo, &["add", ".gitignore"]);
    git(&repo, &["commit", "-q", "-m", "ignore the model"]);
    let head = git(&repo, &["rev-parse", "HEAD"]);
    assert_eq!(save(&[]), (format!("\"{head}\""), "true".to_owned()), "an ignored model is dirty");
    // A symlinked model is judged where it really is: in another repository it takes that one's
    // commit, and an edit to it is seen through the link.
    let real = tmp.join("real");
    let target = eval_model_in(&real.join("models"));
    git(&real, &["init", "-q"]);
    git(&real, &["add", "models/model.json"]);
    git(&real, &["commit", "-q", "-m", "model"]);
    let real_head = git(&real, &["rev-parse", "HEAD"]);
    std::fs::remove_file(repo.join("models/model.json")).expect("remove model");
    std::os::unix::fs::symlink(&target, repo.join("models/model.json")).expect("symlink");
    assert_eq!(save(&[]), (format!("\"{real_head}\""), "false".to_owned()), "the link's target, clean");
    std::fs::write(&target, format!("{} ", repo_file(EVAL_MODEL))).expect("edit target");
    assert_eq!(save(&[]), (format!("\"{real_head}\""), "true".to_owned()), "an edited target is dirty");
}

/// Runs on one model take turns: every one of several at once succeeds, and the file is one of
/// theirs, whole.
#[test]
fn eval_runs_on_one_model_take_turns() {
    let tmp = tot_testkit::Scratch::new("e2e-eval-concurrent");
    let model = eval_model_in(&tmp.join("m"));
    for round in 0..3_u64 {
        let children: Vec<_> = (0..8_u64)
            .map(|i| {
                let flag = if i % 2 == 0 { "--accept" } else { "--save" };
                std::process::Command::new(env!("CARGO_BIN_EXE_tot"))
                    .current_dir(repo_root())
                    .env("SOURCE_DATE_EPOCH", (1_765_800_000 + round * 100 + i).to_string())
                    .arg("eval")
                    .args([model.as_str(), EVAL_DATASET, "--positive", "secret", flag, "--commit", EVAL_COMMIT])
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .expect("spawn tot eval")
            })
            .collect();
        for child in children {
            let out = child.wait_with_output().expect("wait");
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        }
    }
    let dir = tmp.join("m/model.json.eval");
    for name in ["report.json", "baseline.json"] {
        let bytes = std::fs::read(dir.join(name)).expect("file");
        assert!(tot_model::metrics::file::ReportFile::parse(&bytes).is_ok(), "{name} reads back");
    }
}

/// `--commit` must be a full commit id, and only goes with `--save` or `--accept`.
#[test]
fn eval_refuses_a_bad_commit() {
    let err = |out: &std::process::Output| String::from_utf8_lossy(&out.stderr).into_owned();
    let tmp = tot_testkit::Scratch::new("e2e-eval-commit");
    let model = eval_model_in(&tmp.join("m"));
    let out = tot_eval_at(0, &[&model, EVAL_DATASET, "--positive", "secret", "--save", "--commit", "HEAD"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("--commit \"HEAD\" is not a full commit id"), "{}", err(&out));
    assert!(!tmp.join("m/model.json.eval").exists(), "nothing written");
    let out = tot_eval_at(0, &[&model, EVAL_DATASET, "--positive", "secret", "--commit", EVAL_COMMIT]);
    assert_eq!(out.status.code(), Some(2), "{}", err(&out));
}

// `tot gate`: the eval regression gate (docs/evals.md, "The regression gate"). Each test builds a
// small repository in a scratch directory: the fixture model at `m/model.json`, the fixture
// dataset at `ds/`, and a baseline accepted there with costs and a slice, as a person would. The
// model's margins on the dataset are in the comment above `tot_eval`.

/// `tot gate root`.
fn tot_gate(root: &std::path::Path) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_tot")).arg("gate").arg(root).output().expect("tot gate")
}

/// A scratch repository with the fixture model, its dataset and an accepted baseline. Returns the
/// model's path.
fn gate_repo(tmp: &tot_testkit::Scratch) -> std::path::PathBuf {
    let model = eval_model_in(&tmp.join("m"));
    let ds = tmp.join("ds");
    std::fs::create_dir_all(&ds).expect("mkdir dataset");
    for file in ["manifest.json", "examples.jsonl"] {
        std::fs::write(ds.join(file), repo_file(&format!("{EVAL_DATASET}/{file}"))).expect("copy dataset");
    }
    let ds = ds.to_str().expect("utf-8 path").to_owned();
    let args =
        [&model, &ds, "--positive", "secret", "--fp-cost", "1", "--fn-cost", "5", "--slice", "source", "--accept", "--commit", EVAL_COMMIT];
    let out = tot_eval_at(1_765_800_000, &args);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    std::path::PathBuf::from(model)
}

/// Edits the model file's JSON in place.
fn edit_json(path: &std::path::Path, edit: impl FnOnce(&mut Value)) {
    let mut v: Value = serde_json::from_slice(&std::fs::read(path).expect("read json")).expect("json");
    edit(&mut v);
    std::fs::write(path, serde_json::to_string_pretty(&v).expect("json")).expect("write json");
}

/// Sets the model's weight on `feature`: a retrained model, in effect.
fn set_weight(model: &std::path::Path, feature: &str, weight: f64) {
    edit_json(model, |v| {
        let names = v["feature_names"].as_array().expect("feature names");
        let at = names.iter().position(|n| n == feature).unwrap_or_else(|| panic!("no feature {feature}"));
        v["model"]["linear"]["weights"][at] = weight.into();
    });
}

/// The gate's stdout and stderr, together, for messages.
fn gate_output(out: &std::process::Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

/// An unchanged model passes. A retrained model that is better passes too, saying what improved
/// and how a person would accept it; nothing is written.
#[test]
fn gate_passes_an_unchanged_model_and_a_better_one() {
    let tmp = tot_testkit::Scratch::new("e2e-gate-better");
    let model = gate_repo(&tmp);
    let baseline = std::fs::read(tmp.join("m/model.json.eval/baseline.json")).expect("baseline");

    let out = tot_gate(tmp.path());
    assert!(out.status.success(), "{}", gate_output(&out));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout, format!("ok   {}\ngate: 1 model with a baseline, 0 failed, 0 without a baseline\n", model.display()));

    // Without the weight on `surrounding_secret_word`, r10 (not a secret) scores -1: one false
    // positive fewer. Precision 4/6 -> 4/5.
    set_weight(&model, "surrounding_secret_word", 0.0);
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert!(out.status.success(), "{text}");
    assert!(text.contains(&format!("ok   {}\n  model changed since the baseline: sha256:", model.display())), "{text}");
    assert!(text.contains(&format!("  better: precision (all): {} -> 0.8, better by ", 4.0 / 6.0)), "{text}");
    assert!(text.contains("  a person may accept this report as the baseline: tot eval "), "{text}");
    assert!(!text.contains("worse:"), "{text}");
    assert_eq!(std::fs::read(tmp.join("m/model.json.eval/baseline.json")).expect("baseline"), baseline, "the gate writes nothing");
    assert_eq!(std::fs::read(tmp.join("m/model.json.eval/report.json")).expect("report"), baseline, "nor the report");
}

/// A retrained model that is worse fails, naming each metric that fell, where, its old and new
/// value and the tolerance.
#[test]
fn gate_fails_a_worse_model_naming_the_metric_and_both_values() {
    let tmp = tot_testkit::Scratch::new("e2e-gate-worse");
    let model = gate_repo(&tmp);
    // Without the weight on `provider_prefix`, r03 (a secret) scores -1: a false negative more.
    // Recall 0.8 -> 0.6, F1 8/11 -> 0.6.
    set_weight(&model, "provider_prefix", 0.0);
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(text.contains(&format!("FAIL {}\n", model.display())), "{text}");
    assert!(text.contains("  worse: recall (all): 0.8 -> 0.6, worse by 0.2 (tolerance 0.01)\n"), "{text}");
    assert!(text.contains(&format!("  worse: f1 (all): {} -> 0.6, worse by ", 8.0 / 11.0)), "{text}");
    assert!(text.contains("  worse: recall (slice source=\"code\"): "), "slices are compared too: {text}");
    assert!(text.contains("(tolerance 0.01)\n"), "{text}");
    assert!(text.contains("gate: 1 model with a baseline, 1 failed, 0 without a baseline\n"), "{text}");
    assert!(text.contains("the eval regression gate failed for 1 of 1 model"), "{text}");
}

/// A drop within the tolerance passes; beyond it fails; a model's own tolerances file loosens it.
#[test]
fn gate_tolerances_decide_how_much_worse_passes() {
    let tmp = tot_testkit::Scratch::new("e2e-gate-tolerance");
    gate_repo(&tmp);
    let baseline = tmp.join("m/model.json.eval/baseline.json");
    let f1 = 8.0 / 11.0;
    // The baseline claims a better F1 than the model has: the model is worse by the difference.
    edit_json(&baseline, |v| v["report"]["all"]["f1"] = (f1 + 0.005).into());
    let out = tot_gate(tmp.path());
    assert!(out.status.success(), "within 0.01: {}", gate_output(&out));

    edit_json(&baseline, |v| v["report"]["all"]["f1"] = (f1 + 0.05).into());
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(text.contains(&format!("  worse: f1 (all): {} -> {f1}, worse by ", f1 + 0.05)), "{text}");

    let tolerances = tmp.join("m/model.json.eval/tolerances.json");
    std::fs::write(&tolerances, r#"{"f1": 0.1}"#).expect("tolerances");
    let out = tot_gate(tmp.path());
    assert!(out.status.success(), "the model's own tolerance: {}", gate_output(&out));

    std::fs::write(&tolerances, r#"{"accuracy": 0.1}"#).expect("tolerances");
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(text.contains("\"accuracy\" is not a metric the gate compares"), "{text}");
}

/// A threshold changed without a new baseline fails: the report can't be compared with the
/// baseline, whatever its metrics. So does a dataset changed without one.
#[test]
fn gate_fails_a_changed_threshold_or_dataset_without_a_new_baseline() {
    let tmp = tot_testkit::Scratch::new("e2e-gate-mismatch");
    let model = gate_repo(&tmp);
    edit_json(&model, |v| v["margin_threshold"] = 0.5.into());
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(text.contains("  not comparable with the baseline, threshold: the baseline's 0, this report's 0.5\n"), "{text}");
    assert!(!text.contains("worse:"), "no metric compared: {text}");
    assert!(text.contains("--fp-cost 1 --fn-cost 5 --slice \"source\" --accept"), "how to accept it: {text}");

    // A person accepts the new threshold: the gate passes again.
    let ds = tmp.join("ds");
    let (m, d) = (model.to_str().expect("utf-8"), ds.to_str().expect("utf-8"));
    let accept =
        [m, d, "--positive", "secret", "--fp-cost", "1", "--fn-cost", "5", "--slice", "source", "--accept", "--commit", EVAL_COMMIT];
    assert!(tot_eval_at(1_765_800_000, &accept).status.success());
    let out = tot_gate(tmp.path());
    assert!(out.status.success(), "{}", gate_output(&out));

    // Another version of the dataset: the baseline's is gone.
    eval_dataset(&ds, "{\"id\":\"a\",\"input\":\"hello world\",\"label\":\"not_secret\"}\n");
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(
        text.contains("its baseline's dataset sha256:a09649988c9df9e3356f8d70ea6497b566873d0f967be5c535a30c6555d269a9 is not under"),
        "{text}"
    );
}

/// A model without a baseline is not gated and does not fail the gate: it is listed as skipped.
/// A baseline whose model is gone fails. No baseline at all passes, saying so.
#[test]
fn gate_skips_a_model_without_a_baseline() {
    let tmp = tot_testkit::Scratch::new("e2e-gate-missing");
    let out = tot_gate(tmp.path());
    assert!(out.status.success(), "{}", gate_output(&out));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "gate: 0 models with a baseline, 0 failed, 0 without a baseline\n");

    let model = gate_repo(&tmp);
    std::fs::remove_file(tmp.join("m/model.json.eval/baseline.json")).expect("remove baseline");
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert!(out.status.success(), "{text}");
    assert!(text.contains(&format!("skip {}: no baseline.json, so not gated", model.display())), "{text}");
    assert!(text.contains("gate: 0 models with a baseline, 0 failed, 1 without a baseline\n"), "{text}");

    let model = gate_repo(&tmp);
    std::fs::remove_file(&model).expect("remove model");
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(text.contains(&format!("no model file {} next to its baseline", model.display())), "{text}");
}

/// The committed secret-vs-not dataset (#9) loads against its own pin, is synthetic, carries both
/// labels with 20 examples in each generator family, and has a datasheet that names its id.
#[test]
fn secret_vs_not_dataset_loads_and_has_a_datasheet() {
    use std::collections::BTreeMap;
    use tot_core::dataset::{Limits, Manifest, load};
    let manifest = repo_file("datasets/secret-vs-not/manifest.json");
    let parsed = Manifest::parse(&manifest, &Limits::default()).expect("manifest parses");
    assert_eq!(parsed.name, "secret-vs-not");
    assert_eq!(parsed.version, "1.0.0");
    assert_eq!(parsed.labels, ["not_secret", "secret"]);
    assert!(parsed.provenance.synthetic, "committed datasets are synthetic");
    let dir = repo_root().join("datasets/secret-vs-not");
    let pin = parsed.examples.id.clone();
    let ds = load(&dir, Some(&pin), &Limits::default()).expect("loads against its own pin");
    assert_eq!(ds.id(), pin);
    assert_eq!(ds.examples().len() as u64, parsed.examples.count);

    let mut labels = BTreeMap::<&str, usize>::new();
    let mut sources = BTreeMap::<&str, usize>::new();
    for ex in ds.examples() {
        *labels.entry(ex.label.as_str()).or_default() += 1;
        let source = ex.meta.get("source").expect("every example names its generator family");
        *sources.entry(source.as_str()).or_default() += 1;
        for key in ex.meta.keys() {
            assert!(matches!(key.as_str(), "name" | "prefix" | "path" | "surrounding" | "source"), "{}: unexpected meta key {key}", ex.id);
        }
    }
    assert_eq!(labels.get("secret"), Some(&240));
    assert_eq!(labels.get("not_secret"), Some(&240));
    assert_eq!(sources.len(), 24, "12 secret and 12 not-secret families");
    assert!(sources.values().all(|n| *n == 20), "{sources:?}");
    assert!(sources.contains_key("other_provider_keys") && sources.contains_key("slug_sk"));
    let datasheet = repo_file("datasets/secret-vs-not/DATASHEET.md");
    assert!(datasheet.contains(&pin), "the datasheet names the version id");
    assert!(datasheet.contains("tools/datasets/gen_secret_vs_not.py"), "and its generator");
}

/// Whether `body` is all ASCII alphanumeric (or an allowed extra punctuation set) and at least
/// `least` chars long: the shapes provider token scanners match after a prefix.
fn token_after_prefix(value: &str, prefixes: &[&str], least: usize, extra: &[char]) -> bool {
    prefixes.iter().any(|p| {
        value
            .strip_prefix(p)
            .is_some_and(|body| body.len() >= least && body.chars().all(|c| c.is_ascii_alphanumeric() || extra.contains(&c)))
    })
}

/// The shape rules GitHub push protection flagged for synthetic values before #71: provider
/// token lengths/alphabets, AWS key-id bodies, and 40-character mixed-case base64 secrets. A
/// dataset value that matches one must be shortened, marked, or moved out of the committed tree.
fn scanner_shape(value: &str) -> Option<&'static str> {
    let body_all = |pred: fn(char) -> bool| value.chars().all(pred);
    let upper = |c: char| c.is_ascii_uppercase() || c.is_ascii_digit();
    let aws_id = ["AKIA", "ASIA", "AGPA", "AIDA", "AROA", "AIPA", "ANPA", "ANVA"]
        .iter()
        .find(|p| value.strip_prefix(**p).is_some_and(|b| b.len() >= 16 && b.chars().all(upper)));
    if aws_id.is_some() {
        return Some("AWS access key id (prefix + 16 upper/digit)");
    }
    if token_after_prefix(value, &["sk_live_", "sk_test_", "rk_live_", "rk_test_"], 24, &[]) {
        return Some("Stripe key (prefix + 24+ alphanumeric)");
    }
    for p in ["ghp_", "gho_", "ghu_", "ghs_", "ghr_"] {
        if token_after_prefix(value, &[p], 36, &[]) {
            return Some("GitHub token (prefix + 36+ alphanumeric)");
        }
    }
    if token_after_prefix(value, &["github_pat_"], 22, &['_']) {
        return Some("GitHub fine-grained PAT");
    }
    if token_after_prefix(value, &["xoxb-", "xoxp-", "xoxa-", "xoxs-", "xoxe-"], 20, &['-']) {
        return Some("Slack token (prefix + 20+ token chars)");
    }
    if token_after_prefix(value, &["AIza"], 35, &['-', '_']) || token_after_prefix(value, &["ya29."], 30, &['-', '_']) {
        return Some("Google key/oauth token");
    }
    if token_after_prefix(value, &["sk-"], 48, &['-', '_']) {
        return Some("OpenAI-style sk- key (prefix + 48+ key chars)");
    }
    if token_after_prefix(value, &["AGE-SECRET-KEY-1"], 58, &[]) {
        return Some("age secret key");
    }
    if token_after_prefix(value, &["npm_"], 36, &[])
        || token_after_prefix(value, &["hf_"], 34, &[])
        || token_after_prefix(value, &["pypi-"], 50, &['-', '_'])
        || token_after_prefix(value, &["dop_v1_"], 64, &[])
        || token_after_prefix(value, &["shpat_"], 32, &[])
        || token_after_prefix(value, &["glpat-"], 20, &['-', '_'])
    {
        return Some("provider token prefix with a realistic-length body");
    }
    if value.len() == 40
        && body_all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '='))
        && value.chars().any(|c| c.is_ascii_uppercase())
        && value.chars().any(|c| c.is_ascii_lowercase())
    {
        return Some("40-character mixed-case base64 value (AWS secret access key shape)");
    }
    None
}

/// Every generated value in the committed dataset stays below the scanner shapes that rejected
/// push before #71, so adding a family or editing the generator can't reintroduce one silently.
#[test]
fn secret_vs_not_values_stay_below_secret_scanner_shapes() {
    let lines = repo_file("datasets/secret-vs-not/examples.jsonl");
    let mut checked = 0_usize;
    for line in lines.lines() {
        let row: Value = serde_json::from_str(line).expect("example json");
        let value = row["input"].as_str().expect("input string");
        let id = row["id"].as_str().expect("id");
        assert_eq!(scanner_shape(value), None, "{id}: {value:?} — {shape:?}", shape = scanner_shape(value));
        checked += 1;
    }
    assert_eq!(checked, 480);
    // The rules still catch the exact shapes that tripped push protection in #71.
    for (bad, why) in [
        (concat!("sk_live_", "example000000000000000000000"), "Stripe"),
        (concat!("AKIA", "ZZZZZZZZZZZZZZZZ"), "AWS access"),
        (concat!("rk_live_", "example000000000000000000000"), "Stripe"),
        ("ZxZxZxZxZxZxZxZxZxZxZxZxZxZxZxZxZxZxZxZx", "40-character"),
        (concat!("xoxb-", "0123456789abcdefghij"), "Slack"),
        (concat!("ghp_", "0123456789abcdefghijklmnopqrstuvwxyz"), "GitHub"),
    ] {
        let got = scanner_shape(bad);
        assert!(got.is_some_and(|r| r.contains(why)), "{bad}: expected {why}, got {got:?}");
    }
}

/// The committed secret classifier (#11) reproduces its baseline report: `tot eval` on the model
/// and the committed dataset gives the report the baseline holds, and the gate passes on it.
#[test]
fn secret_model_eval_reproduces_the_baseline() {
    let baseline: Value = serde_json::from_str(&repo_file("models/secret.json.eval/baseline.json")).expect("baseline json");
    let model = repo_root().join("models/secret.json");
    let dataset = repo_root().join("datasets/secret-vs-not");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_tot"))
        .args(["eval", model.to_str().expect("utf-8 model path"), dataset.to_str().expect("utf-8 dataset path")])
        .args(["--positive", "secret", "--slice", "source", "--format", "json"])
        .output()
        .expect("tot eval");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let printed: Value = serde_json::from_slice(&out.stdout).expect("json report");
    assert_eq!(printed, baseline["report"], "tot eval reproduces the committed baseline report");

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_tot"))
        .args(["gate", repo_root().to_str().expect("utf-8 root")])
        .output()
        .expect("tot gate");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    assert!(String::from_utf8_lossy(&out.stdout).contains("models/secret.json"), "the gate includes the classifier");
}

/// The published secret-model numbers (docs/benchmarks.md S1: p50 2.29 µs, 406 k/s on
/// m3max-shared) must not silently rot by an order of magnitude. This test runs in the
/// unoptimized test profile (local debug p50 about 33 µs), and CI runners are shared and slower
/// than m3max-shared, so the tolerance is deliberately loose: p50 under 250 µs (about 7x the
/// local debug measurement, ~100x the release row) and at least 4 k decisions/s (about 7x below
/// local debug, ~100x below release) over 20,000 warm decisions on the committed model and
/// dataset. Shared-runner noise does not flake while a 10x regression still fails.
#[test]
#[expect(clippy::cast_possible_truncation, reason = "timing measurements: nanoseconds fit in u64 over 20,000 decisions")]
fn secret_model_decision_latency_stays_within_the_published_tolerance() {
    use tot_core::dataset::{Limits, load as load_dataset};
    use tot_model::features::{Candidate, Context, fits};
    use tot_model::{Limits as ModelLimits, Model as _, id_of, load as load_model};
    let bytes = std::fs::read(repo_root().join("models/secret.json")).expect("model");
    let limits = ModelLimits::default();
    let id = id_of(&bytes, &limits).expect("model id");
    let model = fits(load_model(&bytes, &id, &limits).expect("model loads")).expect("string model");
    let ds = load_dataset(&repo_root().join("datasets/secret-vs-not"), None, &Limits::default()).expect("dataset");
    let candidates: Vec<Candidate> = ds
        .examples()
        .iter()
        .map(|ex| {
            let get = |key: &str| ex.meta.get(key).map_or(&[][..], |v| v.as_bytes());
            let ctx = Context::new().name(get("name")).prefix(get("prefix")).path(get("path")).surrounding(get("surrounding"));
            Candidate::new(ex.input.as_bytes(), &ctx)
        })
        .collect();
    for i in 0..2_000 {
        let _ = model.decide(&candidates[i % candidates.len()]).expect("decision");
    }
    let mut ns = Vec::with_capacity(20_000);
    for i in 0..20_000 {
        let t = std::time::Instant::now();
        let _ = std::hint::black_box(model.decide(std::hint::black_box(&candidates[i % candidates.len()])).expect("decision"));
        ns.push(t.elapsed().as_nanos() as u64);
    }
    ns.sort_unstable();
    let p50 = ns[ns.len() / 2];
    assert!(p50 < 250_000, "p50 decision latency {p50} ns is over the 250 µs debug-profile tolerance (published release S1 is 2.29 µs)");
    let t = std::time::Instant::now();
    for i in 0..20_000 {
        let _ = std::hint::black_box(model.decide(std::hint::black_box(&candidates[i % candidates.len()])).expect("decision"));
    }
    let per_sec = 20_000.0 / t.elapsed().as_secs_f64();
    assert!(per_sec >= 4_000.0, "throughput {per_sec:.0}/s is under the 4k/s debug-profile tolerance (published release S1 is 406 k/s)");
}

/// The library classify seam erk#27 agreed to: an entropy candidate with bounded context gets a
/// decision with score/confidence in 0..=1 and an explanation of static feature terms summing to
/// the raw margin; an ordinary phrase is not secret; a non-string model is refused statically.
#[test]
fn erk_expected_inputs_get_explained_decisions() {
    use tot_model::Limits;
    use tot_model::classify::{CONTEXT_BYTES, Classifier, ClassifyError, Context};
    let bytes = std::fs::read(repo_root().join("models/secret.json")).expect("model");
    let limits = Limits::default();
    let pin = tot_model::id_of(&bytes, &limits).expect("model id");
    let classifier = Classifier::load(&bytes, &pin, &limits).expect("classifier");
    assert_eq!(classifier.model_id(), pin.as_str());
    assert_eq!(classifier.model_version(), tot_model::features::TAG);

    let secret_input = b"api_key = \"AKIAexample00\"";
    let secret = b"AKIAexample00";
    let context = Context::around(secret_input, 11..11 + secret.len(), "high-entropy", CONTEXT_BYTES);
    let decision = classifier.classify(secret, &context).expect("decision");
    assert!(decision.score > 0.5 && decision.score < 1.0, "{}", decision.score);
    assert!((0.0..=1.0).contains(&decision.confidence));
    assert!(decision.explanation.iter().any(|term| term.feature == "provider_prefix" && term.contribution > 0.0));
    assert!(decision.explanation.iter().all(|term| term.contribution.is_finite()));
    let sum: f64 = decision.explanation.iter().map(|term| term.contribution).sum();
    let margin = tot_model::math::ln(decision.score / (1.0 - decision.score));
    assert!((sum - margin).abs() < 1e-9, "explanation sums to the margin: {sum} vs {margin}");
    assert_eq!(classifier.classify(secret, &context).expect("again"), decision);

    let text_input = b"message = \"hello world\"";
    let text = b"hello world";
    let text_context = Context::around(text_input, 12..12 + text.len(), "high-entropy", CONTEXT_BYTES);
    let ordinary = classifier.classify(text, &text_context).expect("decision");
    assert!(ordinary.score < 0.5, "an ordinary phrase is not secret: {}", ordinary.score);

    let toy = std::fs::read(repo_root().join("crates/tot-model/tests/golden/toy.json")).expect("toy model");
    let toy_pin = tot_model::id_of(&toy, &limits).expect("toy pin");
    assert!(matches!(Classifier::load(&toy, &toy_pin, &limits), Err(ClassifyError::ModelUnavailable)));
}

/// README "Commands" names every `tot` subcommand and no other: a hand-kept table that mirrors the
/// code drifts unless something checks it (AGENTS.md, "Layout").
#[test]
fn readme_command_table_matches_the_cli() {
    let help = std::process::Command::new(env!("CARGO_BIN_EXE_tot")).arg("--help").output().expect("tot --help");
    let help = String::from_utf8_lossy(&help.stdout);
    let commands = help.split("Commands:\n").nth(1).expect("tot --help lists commands");
    let mut cli: Vec<&str> =
        commands.lines().take_while(|l| l.starts_with("  ")).filter_map(|l| l.split_whitespace().next()).filter(|c| *c != "help").collect();
    let mut readme: Vec<String> = readme_table_keys("### Commands")
        .iter()
        .flat_map(|cell| cell.split("`tot ").skip(1).map(|c| c.split([' ', '`']).next().unwrap_or_default().to_owned()).collect::<Vec<_>>())
        .collect();
    cli.sort_unstable();
    readme.sort();
    assert_eq!(readme, cli, "README \"### Commands\" and `tot --help` list different subcommands");
}

/// changelog.d/ fragments fold into the release section by kind, after Unreleased's own entries
/// and in file-name order; the fragments are deleted, and a malformed one stops the cut.
#[test]
#[cfg(unix)]
fn changelog_cut_folds_fragments_in_by_kind_and_deletes_them() {
    let dir = scratch("changelog-fragments");
    write(&dir.join("CHANGELOG.md"), CHANGELOG);
    write(&dir.join("changelog.d/README.md"), "not a fragment\n");
    write(&dir.join("changelog.d/b-retry.fixed.md"), "- retry \\[no longer\\] panics\n");
    write(&dir.join("changelog.d/a-cache.fixed.md"), "- cache\n  keeps its entries\n");
    write(&dir.join("changelog.d/zz-api.added.md"), "- a new API\n");
    let (code, _, err) = release_script(&dir, "changelog.sh", &["check"], &[]);
    assert_eq!(code, Some(0), "{err}");
    let (code, _, err) = release_script(&dir, "changelog.sh", &["cut", "0.2.0", "2026-12-12"], &[]);
    assert_eq!(code, Some(0), "{err}");
    let (_, out, _) = release_script(&dir, "changelog.sh", &["section", "0.2.0"], &[]);
    assert_eq!(out, "### Added\n\n- a new API\n\n### Fixed\n\n- the thing\n- cache\n  keeps its entries\n- retry \\[no longer\\] panics\n");
    let left: Vec<_> =
        std::fs::read_dir(dir.join("changelog.d")).expect("read changelog.d").map(|e| e.expect("entry").file_name()).collect();
    assert_eq!(left, ["README.md"], "the fragments are folded in and deleted");

    // Fragments alone are enough to cut: Unreleased is empty now.
    write(&dir.join("changelog.d/later.changed.md"), "- later\n");
    let (code, _, err) = release_script(&dir, "changelog.sh", &["cut", "0.3.0", "2026-12-13"], &[]);
    assert_eq!(code, Some(0), "{err}");
    let (_, out, _) = release_script(&dir, "changelog.sh", &["section", "0.3.0"], &[]);
    assert_eq!(out, "### Changed\n\n- later\n");

    // A badly named or written fragment, or an entry outside a known heading, stops the cut.
    write(&dir.join("changelog.d/x.misc.md"), "- x\n");
    write(&dir.join("changelog.d/y.fixed.md"), "prose\n");
    let (code, _, err) = release_script(&dir, "changelog.sh", &["cut", "0.4.0", "2026-12-14"], &[]);
    assert_eq!(code, Some(1));
    assert!(err.contains("x.misc.md: name it") && err.contains("y.fixed.md: write '- ' bullets"), "{err}");
    std::fs::remove_file(dir.join("changelog.d/x.misc.md")).expect("rm");
    std::fs::remove_file(dir.join("changelog.d/y.fixed.md")).expect("rm");
    let text = std::fs::read_to_string(dir.join("CHANGELOG.md")).expect("read CHANGELOG.md");
    write(&dir.join("CHANGELOG.md"), &text.replace("## [Unreleased]\n", "## [Unreleased]\n\n### Notes\n\n- x\n"));
    write(&dir.join("changelog.d/z.fixed.md"), "- z\n");
    let (code, _, err) = release_script(&dir, "changelog.sh", &["cut", "0.4.0", "2026-12-14"], &[]);
    assert_eq!(code, Some(1));
    assert!(err.contains("unknown heading under Unreleased: ### Notes"), "{err}");
}

/// apps/tot/Cargo.toml's `cargo binstall` templates name the archive package-cli.sh builds and the
/// binary inside it; a template that drifts from the archive layout fails the check.
#[test]
#[cfg(unix)]
fn binstall_metadata_names_the_packaged_archive() {
    let dir = scratch("binstall");
    let target = "x86_64-unknown-linux-gnu";
    write(&dir.join(format!("target/{target}/dist/tot")), "rb");
    write(&dir.join("README.md"), "readme");
    write(&dir.join("LICENSE-FSL.md"), "license");
    let (code, _, err) = release_script(&dir, "package-cli.sh", &["0.2.0", target], &[]);
    assert_eq!(code, Some(0), "{err}");

    let manifest = repo_root().join("apps/tot/Cargo.toml");
    let manifest = manifest.to_str().expect("utf-8 path");
    let env = [("MANIFEST", manifest), ("TARGETS", target)];
    let (code, out, err) = release_script(&dir, "check-binstall.sh", &["dist", "0.2.0"], &env);
    assert_eq!(code, Some(0), "{err}");
    assert!(out.contains(&format!("tot-0.2.0-{target}.tar.gz → tot-0.2.0-{target}/tot")), "{out}");

    // A `v` in the archive's directory (the tag has one, the archive doesn't) is caught.
    let drifted = dir.join("drifted.toml");
    write(&drifted, &repo_file("apps/tot/Cargo.toml").replace("bin-dir = \"tot-", "bin-dir = \"tot-v"));
    let env = [("MANIFEST", drifted.to_str().expect("utf-8 path")), ("TARGETS", target)];
    let (code, _, err) = release_script(&dir, "check-binstall.sh", &["dist", "0.2.0"], &env);
    assert_eq!(code, Some(1));
    assert!(err.contains(&format!("bin-dir tot-v0.2.0-{target}/tot is not in")), "{err}");

    // A target with no archive in dist is caught too.
    let env = [("MANIFEST", manifest), ("TARGETS", "aarch64-apple-darwin")];
    let (code, _, err) = release_script(&dir, "check-binstall.sh", &["dist", "0.2.0"], &env);
    assert_eq!(code, Some(1));
    assert!(err.contains("tot-0.2.0-aarch64-apple-darwin.tar.gz, which is not in dist"), "{err}");
}

/// The license is chosen once, in root Cargo.toml (`scripts/template/init.py --license` switches
/// it): every manifest that names one, the license files and every crate's links to them, the
/// README's License section, CONTRIBUTING, `deny.toml`'s allow list and the release metadata
/// (`license.sh`) must all say the same.
#[test]
#[cfg(unix)]
fn license_is_one_choice_everywhere() {
    let root = repo_root();
    let manifest_license =
        |text: &str| text.lines().find_map(|l| l.strip_prefix("license = \"").and_then(|l| l.strip_suffix('"')).map(str::to_owned));
    let spdx = manifest_license(&repo_file("Cargo.toml")).expect("root Cargo.toml sets license");
    let files: Vec<&str> = match spdx.as_str() {
        "MIT OR Apache-2.0" => vec!["LICENSE-MIT", "LICENSE-APACHE"],
        "MIT" => vec!["LICENSE-MIT"],
        "Apache-2.0" => vec!["LICENSE-APACHE"],
        "FSL-1.1-ALv2" => vec!["LICENSE-FSL.md"],
        other => panic!("license {other:?}: init.py --license knows fsl, mit, apache and dual"),
    };

    let tracked = git(&root, &["ls-files"]);
    let mut crate_dirs = std::collections::BTreeMap::<&str, Vec<&str>>::new();
    for path in tracked.lines() {
        let (dir, name) = path.rsplit_once('/').unwrap_or(("", path));
        if name == "Cargo.toml" {
            if let Some(own) = manifest_license(&repo_file(path)) {
                assert_eq!(own, spdx, "{path}: license differs from root Cargo.toml's");
            }
        } else if name.starts_with("LICENSE") {
            assert!(files.contains(&name), "{path}: {spdx} has no {name}; init.py --license removes it");
            crate_dirs.entry(dir).or_default().push(name);
        }
    }
    for (dir, mut have) in crate_dirs {
        have.sort_unstable();
        let mut want = files.clone();
        want.sort_unstable();
        assert_eq!(have, want, "{dir:?}: license files");
    }

    let readme = repo_file("README.md");
    let section = readme.split("\n## License\n").nth(1).expect("README has a License section");
    let section = section.split("\n## ").next().unwrap_or(section);
    for name in ["LICENSE-MIT", "LICENSE-APACHE", "LICENSE-FSL.md"] {
        let linked = section.contains(&format!("]({name})"));
        assert_eq!(linked, files.contains(&name), "README's License section and {name} for {spdx}");
    }
    let contributing = repo_file("CONTRIBUTING.md").replace('\n', " ");
    assert!(contributing.contains(&format!("licensed under {spdx}, as in")), "CONTRIBUTING.md names {spdx}");
    let deny = repo_file("deny.toml");
    // FSL-1.1-ALv2 is never an allowed dependency license: the project's own crates are private.
    let allowed: Vec<&str> = if spdx == "FSL-1.1-ALv2" { vec![] } else { spdx.split(" OR ").collect() };
    for id in allowed {
        assert!(deny.contains(&format!("\"{id}\",")), "deny.toml's license allow list lacks {id}");
    }

    let (code, out, err) = release_script(&root, "license.sh", &[], &[]);
    assert_eq!((code, out.trim()), (Some(0), spdx.as_str()), "{err}");
    let (code, out, err) = release_script(&root, "license.sh", &["--brew"], &[]);
    let brew = if files.len() == 2 { "license any_of: [\"MIT\", \"Apache-2.0\"]".to_owned() } else { format!("license \"{spdx}\"") };
    assert_eq!((code, out.trim()), (Some(0), brew.as_str()), "{err}");
}

/// A repo (`release_repo`) pushed to a local bare origin, and stand-ins for cargo and gh that
/// record their arguments (gh also keeps the PR body) in the origin's directory as `calls`.
/// Returns (repo, origin, env).
#[cfg(unix)]
fn release_pr_setup(name: &str, changelog: &str) -> (tot_testkit::Scratch, tot_testkit::Scratch, Vec<(String, String)>) {
    use std::os::unix::fs::PermissionsExt;
    let dir = release_repo(name, changelog);
    let origin = scratch(&format!("{name}-origin"));
    git(&dir, &["init", "-q", "--bare", origin.to_str().expect("utf-8 path")]);
    git(&dir, &["remote", "add", "origin", origin.to_str().expect("utf-8 path")]);
    git(&dir, &["push", "-q", "origin", "HEAD:refs/heads/main"]);
    let calls = origin.join("calls");
    let mut env = vec![("RELEASE_DATE".to_owned(), "2026-12-11".to_owned())];
    for (tool, body) in [
        ("cargo", format!("#!/bin/sh\necho \"cargo $*\" >> '{0}'\n", calls.display())),
        (
            "gh",
            format!(
                "#!/bin/sh\necho \"gh $*\" >> '{0}'\nwhile [ $# -gt 0 ]; do [ \"$1\" = --body-file ] && cat \"$2\" >> '{0}'; shift; done\n",
                calls.display()
            ),
        ),
    ] {
        let fake = origin.join(tool);
        write(&fake, &body);
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).expect("chmod fake");
        env.push((tool.to_uppercase(), fake.display().to_string()));
    }
    (dir, origin, env)
}

#[test]
#[cfg(unix)]
fn release_opens_a_pr_from_a_release_branch_and_never_tags() {
    let (dir, origin, env) = release_pr_setup("release-pr", CHANGELOG);
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    write(&dir.join("changelog.d/api.added.md"), "- a new API\n");
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-qm", "a change with a fragment"]);
    git(&dir, &["push", "-q", "origin", "HEAD:refs/heads/main"]);
    let (code, _, err) = release_script(&dir, "release.sh", &["0.2.0"], &env);
    assert_eq!(code, Some(0), "{err}");

    // The branch is on origin with the version, the pins and the changelog moved; no tag anywhere.
    let branch = git(&origin, &["rev-parse", "refs/heads/release/v0.2.0"]);
    assert_eq!(git(&origin, &["log", "-1", "--format=%s", &branch]), "Release v0.2.0");
    let toml = git(&origin, &["show", &format!("{branch}:Cargo.toml")]);
    assert!(toml.contains("[workspace.package]\nversion = \"0.2.0\"\n") && toml.contains("version = \"=0.2.0\""));
    assert!(
        git(&origin, &["show", &format!("{branch}:CHANGELOG.md")])
            .contains("## [Unreleased]\n\n## [0.2.0] - 2026-12-11\n\n### Added\n\n- a new API\n\n### Fixed\n")
    );
    assert_eq!(git(&origin, &["ls-tree", "--name-only", &branch, "changelog.d/"]), "", "the release commit deletes the fragments");
    assert_eq!(git(&origin, &["tag", "-l"]), "", "the release workflow makes the tag, not release.sh");
    assert_eq!(git(&dir, &["tag", "-l"]), "");

    let calls = std::fs::read_to_string(origin.join("calls")).expect("read calls");
    assert!(calls.contains("cargo update --workspace --offline\n"), "{calls}");
    assert!(
        calls.contains("gh pr create --base main --head release/v0.2.0 --title Release v0.2.0 --body-file ")
            && calls.ends_with(
                "### Fixed\n\n- the thing\n\n---\n\nMerge once the Release workflow's dry run on this PR passes: merging publishes v0.2.0.\n"
            ),
        "the PR body is the changelog section and when to merge: {calls}"
    );

    // Again: the branch is already on origin.
    git(&dir, &["switch", "-q", "--detach", "origin/main"]);
    let (code, _, err) = release_script(&dir, "release.sh", &["0.2.0"], &env);
    assert_eq!(code, Some(1));
    assert!(err.contains("already on origin"), "{err}");
}

#[test]
#[cfg(unix)]
fn release_refuses_a_dirty_tree_an_existing_tag_or_an_empty_changelog() {
    let (dir, _origin, env) = release_pr_setup("release-refuse", CHANGELOG);
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let pushed = |dir: &std::path::Path| git(dir, &["ls-remote", "--heads", "origin", "release/*"]);

    write(&dir.join("stray"), "x");
    let (code, _, err) = release_script(&dir, "release.sh", &["0.2.0"], &env);
    assert_eq!(code, Some(1));
    assert!(err.contains("not clean"), "{err}");
    std::fs::remove_file(dir.join("stray")).expect("remove stray");

    // The tag only on origin (made by an earlier release) still counts.
    git(&dir, &["tag", "v0.2.0"]);
    git(&dir, &["push", "-q", "origin", "v0.2.0"]);
    git(&dir, &["tag", "-d", "v0.2.0"]);
    let (code, _, err) = release_script(&dir, "release.sh", &["0.2.0"], &env);
    assert_eq!(code, Some(1));
    assert!(err.contains("v0.2.0 exists"), "{err}");

    let (code, _, _) = release_script(&dir, "release.sh", &["0.2"], &env);
    assert_eq!(code, Some(2), "a malformed version is refused");
    assert_eq!(pushed(&dir), "");

    let (dir, _origin, env) = release_pr_setup("release-empty", "# Changelog\n\n## [Unreleased]\n\n## [0.1.0] - 2026-01-01\n\n- first\n");
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let (code, _, err) = release_script(&dir, "release.sh", &["0.2.0"], &env);
    assert_eq!(code, Some(1));
    assert!(err.contains("nothing under"), "{err}");
    assert_eq!(pushed(&dir), "", "nothing is pushed for an empty release");
}

#[test]
#[cfg(unix)]
fn notes_cover_an_untagged_commit() {
    // The release job writes notes before the tag exists, from the commit.
    let dir = release_repo("notes", CHANGELOG);
    git(&dir, &["tag", "v0.1.0"]);
    write(&dir.join("CHANGELOG.md"), &CHANGELOG.replace("## [Unreleased]\n", "## [Unreleased]\n\n## [0.2.0] - 2026-12-11\n"));
    git(&dir, &["commit", "-qam", "fix the thing"]);
    let head = git(&dir, &["rev-parse", "HEAD"]);
    let (code, out, err) = release_script(&dir, "notes.sh", &["v0.2.0", &head], &[("GITHUB_REPOSITORY", "o/r")]);
    assert_eq!(code, Some(0), "{err}");
    assert!(out.starts_with("### Fixed\n\n- the thing\n\n## Changes since v0.1.0\n\n- fix the thing ("), "{out}");
    assert!(out.contains("https://github.com/o/r/releases/download/v0.2.0/"));
}

/// `scripts/leak-check.sh <cmd>` with its own temp dir, so the entries these checks plant never
/// reach the real one and other tests' scratch dirs never count.
#[cfg(target_os = "linux")]
fn leak_check(tmp: &std::path::Path, script: &str) -> (Option<i32>, String) {
    leak_check_in(tmp, tmp, script)
}

/// `leak_check` with `dirs` as the directory it searches and `tmp` as the command's `TMPDIR`.
#[cfg(target_os = "linux")]
fn leak_check_in(tmp: &std::path::Path, dirs: &std::path::Path, script: &str) -> (Option<i32>, String) {
    let out = std::process::Command::new(repo_root().join("scripts/leak-check.sh"))
        .args(["sh", "-c", script])
        .env("TMPDIR", tmp)
        .env("LEAK_CHECK_DIRS", dirs)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("run leak-check.sh");
    (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
}

#[test]
#[cfg(target_os = "linux")]
fn leak_check_fails_a_run_that_leaves_a_dir_or_a_process() {
    let tmp = scratch("leak-check");
    let (code, err) = leak_check(&tmp, "mkdir \"$TMPDIR/tot-test-made-and-removed\"; rmdir \"$TMPDIR/tot-test-made-and-removed\"");
    assert_eq!(code, Some(0), "{err}");

    let (code, err) = leak_check(&tmp, "exit 7");
    assert_eq!(code, Some(7), "the command's own failure wins: {err}");

    let (code, err) = leak_check(&tmp, "mkdir \"$TMPDIR/tot-test-left-behind\" \"$TMPDIR/other\"");
    assert_eq!(code, Some(3), "{err}");
    assert!(err.contains("tot-test-left-behind") && !err.contains("other"), "only `tot-test-` entries count: {err}");

    // A directory given as a symlink is searched too: macOS's /tmp is one (-> private/tmp).
    let real = tmp.join("real");
    let link = tmp.join("link");
    std::fs::create_dir(&real).expect("mkdir real");
    std::os::unix::fs::symlink(&real, &link).expect("symlink");
    let (code, err) = leak_check_in(&real, &link, "mkdir \"$TMPDIR/tot-test-behind-a-link\"");
    assert_eq!(code, Some(3), "{err}");
    assert!(err.contains("tot-test-behind-a-link"), "{err}");

    // The bug behind #69: a shell stopped by pid orphans its child, which let go of the output,
    // so nextest's leak-timeout can't see it. The sweep lists the `sleep` and kills it.
    let (code, err) = leak_check(&tmp, "sleep 600 >/dev/null 2>&1 & exit 0");
    assert_eq!(code, Some(3), "{err}");
    assert!(err.contains("sleep 600"), "{err}");
}
