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

/// The committed dataset in `path`, where its files really are. tot refuses a dataset file that is a
/// symlink, and a Bazel test on this machine (not on grotz) gets every file as one.
fn committed_dataset(path: &str) -> std::path::PathBuf {
    let dir = repo_root().join(path);
    let manifest = dir.join("manifest.json");
    if !manifest.is_symlink() {
        return dir;
    }
    let real = std::fs::canonicalize(&manifest).expect("the manifest's real path");
    real.parent().expect("a file is in a directory").to_path_buf()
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
/// tests' inputs (`.github/workflows/ci.yml`, `release` in ci-verdict.toml).
const RELEASE_TEST_PREFIXES: &[&str] = &["release_", "set_version_"];

/// What a release-script test calls: the helpers that run a script under scripts/release.
const RELEASE_HARNESS: &[&str] = &["release_script(", "script("];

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
    let source = "#[test]\nfn release_wire_format_is_stable() {\n    assert!(true);\n}\n#[test]\nfn publish_ok() {\n    release_script(a, b, c, d);\n}\n\
         #[tokio::test(flavor = \"multi_thread\")]\nasync fn release_drains_connections() {\n    assert!(true);\n}\n";
    assert_eq!(
        release_named_tests_without_harness(source),
        vec!["release_wire_format_is_stable".to_string(), "release_drains_connections".to_string()]
    );
}

// The release scripts (README "Releases"), run against throwaway workspaces: no network.
// CI's `test` job skips the tests named `release_` and `set_version_` on a pull request that
// changes none of their inputs (`release` in ci-verdict.toml): a release-script test takes one of
// those names, and no other test does.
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

// The release-PR flow (README "Releases"): release.sh and notes.sh, run against throwaway git
// repositories with a local bare origin and stand-ins for cargo, gh and release-plan.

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

/// The one-unit commands AGENTS.md gives: each `--ignore` is our word that a path can't affect a
/// crate, so the list never covers `datasets/` or `models/`, which tests evaluate.
#[test]
fn agents_md_one_unit_commands_ignore_only_prose() {
    let agents = repo_file("AGENTS.md");
    assert!(agents.contains("`one-unit test <crate>::<target> <test> --range <green>..<red>`"), "the red-main command");
    let command = agents
        .split('`')
        .find(|code| code.starts_with("one-unit affected origin/main"))
        .expect("AGENTS.md gives the `one-unit affected` command");
    let ignored: Vec<&str> = command.split(" --ignore ").skip(1).map(str::trim).collect();
    assert_eq!(ignored, ["docs", "CHANGELOG.md", "changelog.d"], "only prose is ignored: {command}");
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

/// `tot`, which records nothing in a log of runs that the host's environment names.
fn tot() -> std::process::Command {
    let mut tot = std::process::Command::new(env!("CARGO_BIN_EXE_tot"));
    tot.env_remove("RUNZ_LOG");
    tot
}

/// `tot eval` with `args`, from the repository root.
fn tot_eval(args: &[&str]) -> std::process::Output {
    tot().current_dir(repo_root()).arg("eval").args(args).output().expect("tot eval")
}

const EVAL_MODEL: &str = "apps/tot/tests/eval/model.json";
const EVAL_DATASET: &str = "apps/tot/tests/eval/dataset";

/// [`EVAL_DATASET`] as an argument for `tot`, which runs in the repository root: the relative path, or the
/// real directory when the files are symlinks.
fn eval_fixture() -> &'static str {
    static DIR: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        let real = committed_dataset(EVAL_DATASET);
        if real == repo_root().join(EVAL_DATASET) { EVAL_DATASET.to_owned() } else { real.to_str().expect("utf-8 path").to_owned() }
    });
    &DIR
}

/// Writes a dataset in `dir`: the fixture's manifest over `lines`, with the count and id made to
/// match when the lines parse (a malformed line is refused before the id is checked).
fn eval_dataset(dir: &std::path::Path, lines: &str) -> String {
    eval_dataset_marked(dir, lines, true)
}

/// [`eval_dataset`], with the manifest's `provenance.synthetic` set to `synthetic`.
fn eval_dataset_marked(dir: &std::path::Path, lines: &str, synthetic: bool) -> String {
    use tot_core::dataset::{Limits, Manifest, parse_examples, version_id};
    let mut m = Manifest::parse(&repo_file(&format!("{EVAL_DATASET}/manifest.json")), &Limits::default()).expect("fixture manifest");
    m.provenance.synthetic = synthetic;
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
    let args = [EVAL_MODEL, eval_fixture(), "--positive", "secret", "--fp-cost", "1", "--fn-cost", "5", "--slice", "source"];
    let text = tot_eval(&args);
    assert!(text.status.success(), "{}", String::from_utf8_lossy(&text.stderr));
    assert_eq!(
        String::from_utf8_lossy(&text.stdout),
        repo_file("apps/tot/tests/eval/report.txt"),
        "tot eval {} > report.txt",
        args.join(" ")
    );

    let manifest = format!("{}/manifest.json", eval_fixture());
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
    let out = tot_eval(&[EVAL_MODEL, eval_fixture(), "--positive", "secret", "--slice", "name"]);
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

    let out = tot_eval(&[EVAL_MODEL, eval_fixture()]);
    assert_eq!(out.status.code(), Some(2), "{}", err(&out));
    assert!(err(&out).contains("--positive"), "{}", err(&out));

    let out = tot_eval(&[EVAL_MODEL, eval_fixture(), "--positive", "spam"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("--positive \"spam\" is not one of the dataset's labels: not_secret, secret"), "{}", err(&out));

    let out = tot_eval(&["crates/tot-model/tests/golden/toy.json", eval_fixture(), "--positive", "secret"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("does not read tot's string features (tot-string-features-v4)"), "{}", err(&out));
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

    let out = tot_eval(&[EVAL_MODEL, eval_fixture(), "--positive", "secret", "--fp-cost", "1"]);
    assert_eq!(out.status.code(), Some(2), "{}", err(&out));
    assert!(err(&out).contains("--fn-cost"), "{}", err(&out));
}

/// `--min-recall` and `--max-fp-rate` fail the run when the report misses them, naming each, and
/// change nothing else. The fixture finds 4 of 5 positives and flags 2 of 5 negatives. A rate that is
/// undefined misses its target.
#[test]
fn eval_fails_when_a_target_is_missed() {
    let plain = tot_eval(&[EVAL_MODEL, eval_fixture(), "--positive", "secret"]);
    let with = |dataset: &str, more: &[&str]| tot_eval(&[&[EVAL_MODEL, dataset, "--positive", "secret"], more].concat());

    let met = with(eval_fixture(), &["--min-recall", "0.8", "--max-fp-rate", "0.4"]);
    assert!(met.status.success(), "exactly at both targets: {}", String::from_utf8_lossy(&met.stderr));
    assert_eq!(met.stdout, plain.stdout);

    let recall = "recall: 4 of 5 positives found, --min-recall 0.81";
    let fp_rate = "false-positive rate: 2 of 5 negatives flagged, --max-fp-rate 0.39";
    for (more, says, not) in [
        (&["--min-recall", "0.81", "--max-fp-rate", "0.4"][..], &[recall][..], "--max-fp-rate"),
        (&["--min-recall", "0.8", "--max-fp-rate", "0.39"], &[fp_rate], "--min-recall"),
        (&["--min-recall", "0.81", "--max-fp-rate", "0.39"], &[recall, fp_rate], "no such text"),
    ] {
        let out = with(eval_fixture(), more);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{more:?}: {err}");
        assert!(says.iter().all(|s| err.contains(s)) && !err.contains(not), "{more:?}: {err}");
        assert_eq!(out.stdout, plain.stdout, "the report is printed all the same");
    }

    let tmp = tot_testkit::Scratch::new("e2e-eval-targets");
    let empty = eval_dataset(&tmp.join("empty"), "");
    for target in [["--min-recall", "0"], ["--max-fp-rate", "1"]] {
        assert_eq!(with(&empty, &target).status.code(), Some(1), "{target:?} on an empty dataset");
    }
    assert_eq!(with(eval_fixture(), &["--min-recall", "99"]).status.code(), Some(2), "a percentage is not a share");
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
    let out = tot_eval(&[EVAL_MODEL, eval_fixture(), "--positive", "secret", "--format", "json", "--out", p]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), format!("wrote {p}\n"));
    let stdout = tot_eval(&[EVAL_MODEL, eval_fixture(), "--positive", "secret", "--format", "json"]);
    assert_eq!(std::fs::read(&path).expect("report written"), stdout.stdout);
}

/// `--out` to a path that is a directory fails the rename; the temp file is removed, not left.
#[test]
fn eval_out_to_a_directory_leaves_no_temp_file() {
    let tmp = tot_testkit::Scratch::new("e2e-eval-out-dir");
    let dir = tmp.join("outdir");
    std::fs::create_dir_all(&dir).expect("mkdir output dir");
    let out = tot_eval(&[EVAL_MODEL, eval_fixture(), "--positive", "secret", "--out", dir.to_str().expect("utf-8 path")]);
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
        let out = tot_eval(&[EVAL_MODEL, eval_fixture(), "--positive", "secret", "--fp-cost", fp, "--fn-cost", fn_]);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(1), "{err}");
        assert!(err.contains("--fp-cost and --fn-cost must be 0 or more"), "{err}");
        assert!(!err.contains("unexpected argument"), "{err}");
    }
    let out = tot_eval(&[EVAL_MODEL, eval_fixture(), "--positive", "secret", "--fp-cost", "-inf", "--fn-cost", "5"]);
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("is not a finite number"), "{err}");
}

// `tot eval --allow-real` (docs/evals.md): a dataset marked `synthetic: false`, read only from
// outside every repository, whose text is never printed. The datasets are made up, only marked
// real.

/// Made-up values and contexts that must never appear in `tot eval`'s output for a real dataset.
const REAL_TEXT: &[&str] = &["made-up-value-one", "made-up-value-two", "made-up-context", "made-up-token"];

/// Two examples: one the fixture model gets right (a secret name, margin 1) and one it gets wrong
/// (a `not_secret` with the same name, a false positive).
fn real_lines() -> String {
    format!(
        "{{\"id\":\"r1\",\"input\":\"{}\",\"label\":\"secret\",\"meta\":{{\"name\":\"password\",\"source\":\"code\",\"surrounding\":\"{}\"}}}}\n\
         {{\"id\":\"r2\",\"input\":\"{}\",\"label\":\"not_secret\",\"meta\":{{\"name\":\"password\",\"source\":\"config\"}}}}\n",
        REAL_TEXT[0], REAL_TEXT[2], REAL_TEXT[1]
    )
}

/// Asserts `out` names none of [`REAL_TEXT`], on stdout or stderr.
fn assert_no_real_text(out: &std::process::Output) {
    for stream in [&out.stdout, &out.stderr] {
        let text = String::from_utf8_lossy(stream);
        for t in REAL_TEXT {
            assert!(!text.contains(t), "{t} printed: {text}");
        }
    }
}

/// A scratch directory outside every repository (checked: a temp directory inside one would make
/// every dataset in it count as inside it).
fn scratch_outside_work_trees(name: &str) -> tot_testkit::Scratch {
    let tmp = tot_testkit::Scratch::new(&format!("e2e-{name}"));
    let real = std::fs::canonicalize(tmp.path()).expect("resolves");
    let inside = real.ancestors().any(|d| d.join(".git").exists() || d.join(".jj").exists());
    assert!(!inside, "the temp directory {} is inside a repository", real.display());
    tmp
}

/// Without `--allow-real` a dataset marked `synthetic: false` is refused as before; with it, one
/// outside every work tree is evaluated like the same dataset marked synthetic, and one inside a
/// work tree is refused, through a `..` or a link too.
#[test]
fn eval_allow_real_reads_a_real_dataset_only_outside_a_work_tree() {
    let err = |out: &std::process::Output| String::from_utf8_lossy(&out.stderr).into_owned();
    let tmp = scratch_outside_work_trees("eval-real");
    let real = eval_dataset_marked(&tmp.join("real"), &real_lines(), false);
    let synthetic = eval_dataset(&tmp.join("synthetic"), &real_lines());

    let out = tot_eval(&[EVAL_MODEL, &real, "--positive", "secret"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("dataset is not marked synthetic"), "{}", err(&out));

    let report = |ds: &str, extra: &[&str]| {
        let mut args = vec![EVAL_MODEL, ds, "--positive", "secret", "--format", "json", "--slice", "source"];
        args.extend_from_slice(extra);
        let out = tot_eval(&args);
        assert!(out.status.success(), "{}", err(&out));
        assert_no_real_text(&out);
        let mut v: Value = serde_json::from_slice(&out.stdout).expect("json");
        v["dataset"] = Value::Null;
        v
    };
    let v = report(&real, &["--allow-real"]);
    assert_eq!(
        v["all"]["confusion"],
        serde_json::json!({"true_positives": 1, "false_positives": 1, "true_negatives": 0, "false_negatives": 0})
    );
    assert_eq!(v, report(&synthetic, &[]), "the same report as the dataset marked synthetic, but for its id");
    // The text report, and the flag on a synthetic dataset, are fine too.
    let out = tot_eval(&[EVAL_MODEL, &real, "--positive", "secret", "--allow-real"]);
    assert!(out.status.success(), "{}", err(&out));
    assert_no_real_text(&out);
    assert!(tot_eval(&[EVAL_MODEL, eval_fixture(), "--positive", "secret", "--allow-real"]).status.success());

    // Inside a work tree: refused, naming it, and so is a path or link that resolves into it.
    let tree = tmp.join("tree");
    std::fs::create_dir_all(tree.join(".git")).expect("mkdir .git");
    let inside = eval_dataset_marked(&tree.join("data"), &real_lines(), false);
    let dotted = tmp.join("real").join("..").join("tree").join("data");
    #[cfg(unix)]
    let link = {
        let link = tmp.join("link");
        std::os::unix::fs::symlink(tree.join("data"), &link).expect("link");
        Some(link.to_str().expect("utf-8 path").to_owned())
    };
    #[cfg(not(unix))]
    let link = None;
    for path in [Some(inside), Some(dotted.to_str().expect("utf-8 path").to_owned()), link].into_iter().flatten() {
        let out = tot_eval(&[EVAL_MODEL, &path, "--positive", "secret", "--allow-real"]);
        assert_eq!(out.status.code(), Some(1), "{path}: {}", err(&out));
        assert!(err(&out).contains("is not synthetic and lies inside the repository"), "{path}: {}", err(&out));
    }
    // A path that doesn't resolve can't be placed.
    let missing = tmp.join("missing");
    let out = tot_eval(&[EVAL_MODEL, missing.to_str().expect("utf-8 path"), "--positive", "secret", "--allow-real"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
}

/// With a real dataset, nothing `tot eval` prints quotes an example: not a broken line, not a slice
/// by a context key (refused), and no report is saved next to the model.
#[test]
fn eval_never_prints_the_text_of_a_real_dataset() {
    let err = |out: &std::process::Output| String::from_utf8_lossy(&out.stderr).into_owned();
    let tmp = scratch_outside_work_trees("eval-real-text");
    let broken = [
        format!("{{\"id\":\"a\",\"input\":\"x\",\"label\":\"secret\",\"meta\":\"{}\"}}\n", REAL_TEXT[3]),
        format!("{{\"id\":\"a\",\"input\":\"x\",\"label\":\"secret\",\"{}\":1}}\n", REAL_TEXT[3]),
    ];
    for (i, line) in broken.iter().enumerate() {
        let lines = real_lines() + line;
        let real = eval_dataset_marked(&tmp.join(format!("broken-real-{i}")), &lines, false);
        let out = tot_eval(&[EVAL_MODEL, &real, "--positive", "secret", "--allow-real"]);
        assert_eq!(out.status.code(), Some(1), "{}", err(&out));
        assert!(err(&out).contains("dataset line 3: not an example of the expected shape (details withheld"), "{}", err(&out));
        assert_no_real_text(&out);
        // Marked synthetic, the same line is quoted: the check above is not vacuous.
        let synthetic = eval_dataset(&tmp.join(format!("broken-synthetic-{i}")), &lines);
        let out = tot_eval(&[EVAL_MODEL, &synthetic, "--positive", "secret"]);
        assert!(err(&out).contains(REAL_TEXT[3]), "{}", err(&out));
    }

    let real = eval_dataset_marked(&tmp.join("real"), &real_lines(), false);
    for key in ["name", "prefix", "path", "surrounding"] {
        let out = tot_eval(&[EVAL_MODEL, &real, "--positive", "secret", "--allow-real", "--slice", key]);
        assert_eq!(out.status.code(), Some(1), "{key}: {}", err(&out));
        assert!(err(&out).contains(&format!("--slice {key}: a context key's values are the examples' text")), "{}", err(&out));
        assert_no_real_text(&out);
    }

    // An example the model can't score (its margin overflows) is named by its line; marked synthetic,
    // by its id.
    let overflowing = eval_model_in(&tmp.join("overflowing"));
    for feature in ["name_present", "name_secret_word"] {
        set_weight(std::path::Path::new(&overflowing), feature, 1e308);
    }
    let lines = format!(
        "{{\"id\":\"r1\",\"input\":\"x\",\"label\":\"secret\"}}\n\
         {{\"id\":\"{}\",\"input\":\"x\",\"label\":\"secret\",\"meta\":{{\"name\":\"password\"}}}}\n",
        REAL_TEXT[0]
    );
    let unscorable = eval_dataset_marked(&tmp.join("unscorable-real"), &lines, false);
    let out = tot_eval(&[&overflowing, &unscorable, "--positive", "secret", "--allow-real"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("dataset line 2") && err(&out).contains("the margin is not finite"), "{}", err(&out));
    assert_no_real_text(&out);
    let unscorable = eval_dataset(&tmp.join("unscorable-synthetic"), &lines);
    let out = tot_eval(&[&overflowing, &unscorable, "--positive", "secret"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains(&format!("example \"{}\"", REAL_TEXT[0])), "{}", err(&out));

    let model = eval_model_in(tmp.path());
    for flag in ["--save", "--accept"] {
        let out = tot_eval(&[&model, &real, "--positive", "secret", "--allow-real", flag, "--commit", EVAL_COMMIT]);
        assert_eq!(out.status.code(), Some(1), "{flag}: {}", err(&out));
        assert!(err(&out).contains("--save and --accept are refused for a dataset that is not synthetic"), "{}", err(&out));
    }
    assert!(!tmp.join("model.json.eval").exists(), "nothing saved");
}

// `tot eval --save` and `--accept`: the report file and the baseline next to the model
// (docs/evals.md, "Report files and baselines"). The model is copied into a scratch directory so
// its `model.json.eval/` lands there.

const EVAL_COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

/// `tot eval` with `args` and the date pinned to `epoch` (`SOURCE_DATE_EPOCH`), from the
/// repository root.
fn tot_eval_at(epoch: u64, args: &[&str]) -> std::process::Output {
    tot().current_dir(repo_root()).env("SOURCE_DATE_EPOCH", epoch.to_string()).arg("eval").args(args).output().expect("tot eval")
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
    let args =
        [&model, eval_fixture(), "--positive", "secret", "--fp-cost", "1", "--fn-cost", "5", "--slice", "source", "--format", "json"];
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

    let out = run(eval_fixture(), &["--accept"]);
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
    let out = run(eval_fixture(), &["--save"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("report file format 9 is not one this tot reads (1); fix it, or replace it with --accept"), "{}", err(&out));
    let out = run(eval_fixture(), &["--accept"]);
    assert!(out.status.success(), "{}", err(&out));
    assert!(err(&out).contains("note: it replaces an unreadable baseline"), "{}", err(&out));
    assert_eq!(std::fs::read(&baseline).expect("baseline"), accepted, "the same report as the first accept");
}

/// `--accept` with a target the report misses saves the report and leaves the baseline: none is
/// made, and one that is there stays, an unreadable one too. With the targets met it accepts.
#[test]
fn eval_accepts_no_baseline_that_misses_a_target() {
    let err = |out: &std::process::Output| String::from_utf8_lossy(&out.stderr).into_owned();
    let tmp = tot_testkit::Scratch::new("e2e-eval-accept-target");
    let model = eval_model_in(&tmp.join("m"));
    let report = tmp.join("m").join("model.json.eval").join("report.json");
    let baseline = tmp.join("m").join("model.json.eval").join("baseline.json");
    let run = |flags: &[&str]| {
        let base = [model.as_str(), eval_fixture(), "--positive", "secret", "--commit", EVAL_COMMIT, "--accept"];
        tot_eval_at(1_765_800_000, &[&base, flags].concat())
    };
    let refused = |flags: &[&str]| {
        let _ = std::fs::remove_file(&report);
        let out = run(flags);
        assert_eq!(out.status.code(), Some(1), "{flags:?}: {}", err(&out));
        assert!(err(&out).contains("target missed: "), "{flags:?}: {}", err(&out));
        assert!(err(&out).contains("not accepted: "), "{flags:?}: {}", err(&out));
        assert!(!out.stdout.is_empty(), "{flags:?}: the report is printed all the same");
        assert!(report.exists(), "{flags:?}: the report is saved all the same");
    };

    refused(&["--min-recall", "0.81"]);
    assert!(!baseline.exists(), "no baseline is made");

    let met = run(&["--min-recall", "0.8", "--max-fp-rate", "0.4"]);
    assert!(met.status.success(), "{}", err(&met));
    let accepted = std::fs::read(&baseline).expect("baseline");

    refused(&["--threshold", "1.5", "--max-fp-rate", "0", "--min-recall", "1"]);
    assert_eq!(std::fs::read(&baseline).expect("baseline"), accepted, "the baseline stays");

    std::fs::write(&baseline, "{\"format\": 9}").expect("corrupt the baseline");
    refused(&["--max-fp-rate", "0.39"]);
    assert_eq!(std::fs::read(&baseline).expect("baseline"), b"{\"format\": 9}", "an unreadable one stays too");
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
        let out = tot_eval_at(1_765_800_000, &[model, eval_fixture(), "--positive", "secret", "--commit", EVAL_COMMIT, flag]);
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
        let out = tot_eval(&[&[model.as_str(), eval_fixture(), "--positive", "secret"], flags].concat());
        assert_eq!(out.status.code(), Some(2), "{flags:?}: {}", err(&out));
        assert!(err(&out).contains("finite"), "{flags:?}: {}", err(&out));
    }

    let run =
        |flags: &[&str]| tot_eval_at(1_765_800_000, &[&[model.as_str(), eval_fixture(), "--positive", "secret", "--save"], flags].concat());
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
    let out = tot()
        .current_dir(repo_root())
        .env("SOURCE_DATE_EPOCH", "1765800000")
        .env("GIT_DIR", &other)
        .arg("eval")
        .args([model.as_str(), eval_fixture(), "--positive", "secret", "--save"])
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
        let out = tot_eval_at(
            1_765_800_000,
            &[&[model.as_str(), eval_fixture(), "--positive", positive, "--commit", EVAL_COMMIT], flags].concat(),
        );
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
        let out = tot()
            .current_dir(repo_root())
            .env("SOURCE_DATE_EPOCH", "1765800000")
            // What git exports to a hook: all of it points at another repository.
            .env("GIT_DIR", &other)
            .env("GIT_WORK_TREE", &decoy)
            .env("GIT_INDEX_FILE", tmp.join("not-an-index"))
            .env("GIT_CEILING_DIRECTORIES", tmp.to_str().expect("utf-8"))
            .arg("eval")
            .args([model.as_str(), eval_fixture(), "--positive", "secret", "--save"])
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
                tot()
                    .current_dir(repo_root())
                    .env("SOURCE_DATE_EPOCH", (1_765_800_000 + round * 100 + i).to_string())
                    .arg("eval")
                    .args([model.as_str(), eval_fixture(), "--positive", "secret", flag, "--commit", EVAL_COMMIT])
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
    let out = tot_eval_at(0, &[&model, eval_fixture(), "--positive", "secret", "--save", "--commit", "HEAD"]);
    assert_eq!(out.status.code(), Some(1), "{}", err(&out));
    assert!(err(&out).contains("--commit \"HEAD\" is not a full commit id"), "{}", err(&out));
    assert!(!tmp.join("m/model.json.eval").exists(), "nothing written");
    let out = tot_eval_at(0, &[&model, eval_fixture(), "--positive", "secret", "--commit", EVAL_COMMIT]);
    assert_eq!(out.status.code(), Some(2), "{}", err(&out));
}

// `tot gate`: the eval regression gate (docs/evals.md, "The regression gate"). Each test builds a
// small repository in a scratch directory: the fixture model at `m/model.json`, the fixture
// dataset at `ds/`, and a baseline accepted there with costs and a slice, as a person would. The
// model's margins on the dataset are in the comment above `tot_eval`.

/// `tot gate root`.
fn tot_gate(root: &std::path::Path) -> std::process::Output {
    tot().arg("gate").arg(root).output().expect("tot gate")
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

/// Copies the files of `from` to `to`, directories included, each as a file of its own: under Bazel
/// they are symlinks, which the gate doesn't follow.
fn copy_tree(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).expect("mkdir");
    for entry in std::fs::read_dir(from).unwrap_or_else(|e| panic!("{}: {e}", from.display())) {
        let path = entry.expect("entry").path();
        let copy = to.join(path.file_name().expect("a name"));
        if path.is_dir() {
            copy_tree(&path, &copy);
        } else {
            std::fs::copy(&path, &copy).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
    }
}

/// Every committed model with a baseline passes the gate, as CI's `eval` job asks of `tot gate .`,
/// so that whoever runs only the tests (mek/pull-request.js) runs the gate too. On a copy of the two
/// directories the gate needs: the checkout also has the build's output and other tests' files.
#[test]
fn gate_passes_the_committed_models() {
    let tmp = tot_testkit::Scratch::new("e2e-gate-committed");
    for dir in ["models", "datasets"] {
        copy_tree(&repo_root().join(dir), &tmp.join(dir));
    }
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert!(out.status.success(), "{text}");
    for model in ["secret.json", "moderation.example.json"] {
        // One component at a time: on Windows a joined `models/x` would keep its `/`, and the gate prints `\`.
        let path = tmp.join("models").join(model);
        assert!(text.contains(&format!("ok   {}\n", path.display())), "{model} was gated: {text}");
    }
}

/// A dataset that is not synthetic is refused, outside every work tree too, where `tot eval
/// --allow-real` would read it.
#[test]
fn gate_refuses_a_real_dataset_outside_a_work_tree() {
    let tmp = scratch_outside_work_trees("gate-real");
    gate_repo(&tmp);
    let ds = tmp.join("ds");
    let id = || {
        let m: Value = serde_json::from_slice(&std::fs::read(ds.join("manifest.json")).expect("manifest")).expect("json");
        m["examples"]["id"].as_str().expect("an id").to_owned()
    };
    let synthetic = id();
    eval_dataset_marked(&ds, &repo_file(&format!("{EVAL_DATASET}/examples.jsonl")), false);
    let baseline = tmp.join("m/model.json.eval/baseline.json");
    let text = std::fs::read_to_string(&baseline).expect("baseline");
    assert!(text.contains(&synthetic), "the baseline names the dataset");
    std::fs::write(&baseline, text.replace(&synthetic, &id())).expect("write baseline");

    let out = tot_gate(tmp.path());
    assert_eq!(out.status.code(), Some(1), "{}", gate_output(&out));
    assert!(gate_output(&out).contains("dataset is not marked synthetic"), "{}", gate_output(&out));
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
/// labels with 20 examples in each generator family, long values among them (#108), and has a
/// datasheet that names its id.
#[test]
fn secret_vs_not_dataset_loads_and_has_a_datasheet() {
    use std::collections::BTreeMap;
    use tot_core::dataset::{Limits, Manifest, load};
    let manifest = repo_file("datasets/secret-vs-not/manifest.json");
    let parsed = Manifest::parse(&manifest, &Limits::default()).expect("manifest parses");
    assert_eq!(parsed.name, "secret-vs-not");
    assert_eq!(parsed.version, "1.1.0");
    assert_eq!(parsed.labels, ["not_secret", "secret"]);
    assert!(parsed.provenance.synthetic, "committed datasets are synthetic");
    let dir = committed_dataset("datasets/secret-vs-not");
    let pin = parsed.examples.id.clone();
    let ds = load(&dir, Some(&pin), &Limits::default()).expect("loads against its own pin");
    assert_eq!(ds.id(), pin);
    assert_eq!(ds.examples().len() as u64, parsed.examples.count);

    let mut labels = BTreeMap::<&str, usize>::new();
    let mut sources = BTreeMap::<&str, usize>::new();
    let mut lengths = BTreeMap::<(&str, &str), usize>::new();
    for ex in ds.examples() {
        *labels.entry(ex.label.as_str()).or_default() += 1;
        let source = ex.meta.get("source").expect("every example names its generator family");
        *sources.entry(source.as_str()).or_default() += 1;
        for key in ex.meta.keys() {
            assert!(
                matches!(key.as_str(), "name" | "prefix" | "path" | "surrounding" | "source" | "length"),
                "{}: unexpected meta key {key}",
                ex.id
            );
        }
        let length = ex.meta.get("length").expect("every example names its length bucket");
        *lengths.entry((ex.label.as_str(), length.as_str())).or_default() += 1;
    }
    assert_eq!(labels.get("secret"), Some(&400));
    assert_eq!(labels.get("not_secret"), Some(&400));
    assert_eq!(sources.len(), 40, "20 secret and 20 not-secret families");
    for label in ["secret", "not_secret"] {
        let long = lengths.get(&(label, "1024-4096")).copied().unwrap_or(0);
        assert!(long >= 50, "{label}: {long} examples of 1 to 4 KiB, want 50 or more (#108)");
    }
    assert!(sources.values().all(|n| *n == 20), "{sources:?}");
    assert!(sources.contains_key("other_provider_keys") && sources.contains_key("slug_sk"));
    assert!(
        sources.contains_key("long_jwt")
            && sources.contains_key("lockfile_hash")
            && sources.contains_key("quoted_token")
            && sources.contains_key("quoted_hex_data")
            && sources.contains_key("password_in_text")
            && sources.contains_key("password_on_command_line")
    );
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
    assert_eq!(checked, 800);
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
/// and the committed dataset gives the report the baseline holds. (`tot gate .` runs the model in
/// CI's `eval` job; this test walks only the committed files, not the whole checkout, so the
/// Reads trace sees no skippable directories and the path assertion is platform-neutral.)
#[test]
fn secret_model_eval_reproduces_the_baseline() {
    let baseline: Value = serde_json::from_str(&repo_file("models/secret.json.eval/baseline.json")).expect("baseline json");
    let model = repo_root().join("models/secret.json");
    let dataset = committed_dataset("datasets/secret-vs-not");
    let out = tot()
        .args(["eval", model.to_str().expect("utf-8 model path"), dataset.to_str().expect("utf-8 dataset path")])
        .args(["--positive", "secret", "--slice", "source", "--slice", "length", "--format", "json"])
        .output()
        .expect("tot eval");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let printed: Value = serde_json::from_slice(&out.stdout).expect("json report");
    assert_eq!(printed, baseline["report"], "tot eval reproduces the committed baseline report");
}

/// `models/secret.json` is trained in part on real text, which is never committed: the file holds names
/// of features and numbers, and no other string. The recipe's page names the model and the data.
#[test]
fn the_secret_model_holds_no_text_of_its_data() {
    fn strings<'a>(v: &'a Value, out: &mut std::collections::BTreeSet<&'a str>) {
        match v {
            Value::String(s) => _ = out.insert(s),
            Value::Array(items) => items.iter().for_each(|v| strings(v, out)),
            Value::Object(map) => map.iter().for_each(|(k, v)| {
                out.insert(k);
                strings(v, out);
            }),
            _ => {}
        }
    }
    const FORMAT: &[&str] = &[
        "base_score",
        "f64",
        "feature",
        "feature_names",
        "features",
        "format",
        "input_precision",
        "leaf",
        "left",
        "margin_threshold",
        "meta",
        "missing",
        "model",
        "nodes",
        "right",
        "split",
        "threshold",
        "trees",
    ];
    let text = repo_file("models/secret.json");
    let id = tot_model::id_of(text.as_bytes(), &tot_model::Limits::default()).expect("id");
    let mut model: Value = serde_json::from_str(&text).expect("json");
    let (meta, names) = (model["meta"].take(), model["feature_names"].take());
    assert_eq!(names, serde_json::json!(tot_model::features::NAMES.to_vec()));
    let mut found = std::collections::BTreeSet::new();
    strings(&model, &mut found);
    assert!(found.iter().all(|s| FORMAT.contains(s)), "{found:?}");
    let dataset = meta["dataset"].as_str().expect("dataset");
    let recipe = "tot train: boosted trees for \"secret\", 100 rounds, depth 3, learning rate 0.25, L2 1, least weight 1";
    assert_eq!(meta, serde_json::json!({"dataset": dataset, "features": tot_model::features::TAG, "recipe": recipe}));
    let page = repo_file("docs/recipes/secret.md");
    assert!(page.contains(id.as_str()) && page.contains(dataset), "docs/recipes/secret.md names {} and {dataset}", id.as_str());
}

/// The committed moderation dataset (#16) loads against its own pin, is synthetic, has 20 examples
/// in each family, each family in one group and under one label, names only hosts nobody can
/// register, and has a datasheet that names its id and every family.
#[test]
fn moderation_dataset_loads_and_has_a_datasheet() {
    use std::collections::{BTreeMap, BTreeSet};
    use tot_core::dataset::{Limits, Manifest, load};
    let parsed = Manifest::parse(&repo_file("datasets/moderation/manifest.json"), &Limits::default()).expect("manifest parses");
    assert!(parsed.provenance.synthetic, "committed datasets are synthetic");
    assert_eq!(parsed.labels, ["ordinary", "unwanted"]);
    let pin = parsed.examples.id;
    let ds = load(&committed_dataset("datasets/moderation"), Some(&pin), &Limits::default()).expect("loads against its own pin");

    let mut families = BTreeMap::<&str, usize>::new();
    let mut kinds = BTreeSet::new();
    for ex in ds.examples() {
        assert_eq!(ex.meta.keys().collect::<Vec<_>>(), ["group", "source", "surface"], "{}", ex.id);
        *families.entry(&ex.meta["source"]).or_default() += 1;
        kinds.insert((ex.meta["source"].as_str(), ex.meta["group"].as_str(), ex.label.as_str()));
        assert!(matches!(ex.meta["surface"].as_str(), "issue" | "request"), "{}", ex.id);
        let text = ex.input.as_deref().expect("a text");
        for host in tot_model::text::terms(text.as_bytes()).expect("utf-8").counts().keys().filter_map(|t| t.strip_prefix("h:")) {
            assert!(host.ends_with(".example") || host.ends_with(".invalid"), "{}: {host} could be real", ex.id);
        }
    }
    assert_eq!(families.len(), 20);
    assert!(families.values().all(|n| *n == 20), "{families:?}");
    assert_eq!(kinds.len(), 20, "each family has one group and one label: {kinds:?}");
    for (family, group, label) in kinds {
        assert_eq!(label == "ordinary", matches!(group, "newcomer" | "regular"), "{family}");
    }
    let datasheet = repo_file("datasets/moderation/DATASHEET.md");
    assert!(datasheet.contains(&pin), "the datasheet names the version id");
    for family in families.keys() {
        assert!(datasheet.contains(&format!("| `{family}` |")), "the datasheet describes {family}");
    }
}

/// The committed moderation model, its baseline and the dataset, in a scratch repository. Returns
/// the model's path.
fn moderation_repo(tmp: &tot_testkit::Scratch) -> std::path::PathBuf {
    let files = [
        "datasets/moderation/examples.jsonl",
        "datasets/moderation/manifest.json",
        "models/moderation.example.json",
        "models/moderation.example.json.eval/baseline.json",
        "models/moderation.example.json.eval/tolerances.json",
    ];
    for file in files {
        let to = tmp.join(file);
        std::fs::create_dir_all(to.parent().expect("a parent")).expect("mkdir");
        std::fs::write(to, repo_file(file)).expect("copy");
    }
    tmp.join("models/moderation.example.json")
}

/// A moderation model that starts to flag more ordinary texts fails the gate (#16), naming the
/// false-positive rate for all of them and for the slices it hurts, although it catches more spam.
#[test]
fn gate_fails_a_moderation_model_that_flags_more_ordinary_texts() {
    let tmp = tot_testkit::Scratch::new("e2e-gate-moderation");
    let model = moderation_repo(&tmp);
    let out = tot_gate(tmp.path());
    assert!(out.status.success(), "the committed model passes: {}", gate_output(&out));
    assert!(gate_output(&out).contains("gate: 1 model with a baseline, 0 failed"), "{}", gate_output(&out));

    // Now a polite word counts as spam. Newcomers use it most.
    set_weight(&model, "w:please", 6.0);
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert_eq!(out.status.code(), Some(1), "{text}");
    for scope in ["(all)", "(slice group=\"newcomer\")", "(slice source=\"non_native\")"] {
        assert!(text.contains(&format!("  worse: false_positive_rate {scope}: ")), "{scope}: {text}");
    }
    assert!(text.contains("  better: recall (all): "), "it catches more: {text}");
}

/// One more ordinary text flagged fails, however small its share: the tolerance is 0.
#[test]
fn gate_allows_a_moderation_model_no_extra_false_positive() {
    let tmp = tot_testkit::Scratch::new("e2e-gate-moderation-one");
    moderation_repo(&tmp);
    // The baseline had one false positive fewer: 1 of 240 is under the default tolerance of 0.01.
    edit_json(&tmp.join("models/moderation.example.json.eval/baseline.json"), |v| {
        let c = &mut v["report"]["all"]["confusion"];
        let (fp, tn) = (c["false_positives"].as_u64().expect("fp"), c["true_negatives"].as_u64().expect("tn"));
        c["false_positives"] = (fp - 1).into();
        c["true_negatives"] = (tn + 1).into();
    });
    let out = tot_gate(tmp.path());
    let text = gate_output(&out);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert_eq!(text.matches("  worse: ").count(), 1, "{text}");
    assert!(text.contains("  worse: false_positive_rate (all): ") && text.contains("(tolerance 0)"), "{text}");
}

/// A text the model has no term for is never scored: the eval stops and names it.
#[test]
fn eval_refuses_a_text_the_model_cannot_read() {
    let tmp = tot_testkit::Scratch::new("e2e-eval-text-unread");
    let ds = eval_dataset(tmp.path(), "{\"id\":\"odd\",\"input\":\"zzz\",\"label\":\"secret\"}\n");
    let model = repo_root().join("models/moderation.example.json");
    let out = tot_eval(&[model.to_str().expect("utf-8 path"), &ds, "--positive", "secret"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("example \"odd\"") && stderr.contains("no term of the model's vocabulary"), "{stderr}");
}

/// The published secret-model numbers (docs/benchmarks.md S1: p50 about 5 µs, 100 k/s on
/// m3max-shared) must not silently rot by an order of magnitude. This test runs in the
/// unoptimized test profile (local debug p50 about 42 µs and 18 k/s, 2026-12-25, the debug
/// `bench_secret` example), and CI runners are shared and slower than m3max-shared, so the
/// tolerance is deliberately loose: p50 under 250 µs (about 6x the local debug measurement, 50x
/// the release row) and at least 3 k decisions/s (about 6x below local debug, ~50x below
/// release) over 20,000 warm decisions on the committed model and dataset. The dataset's values
/// of up to 4 KiB (#108) set the throughput. Shared-runner noise does not flake while a 10x
/// regression still fails.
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
    let ds = load_dataset(&committed_dataset("datasets/secret-vs-not"), None, &Limits::default()).expect("dataset");
    let candidates: Vec<Candidate> = ds
        .examples()
        .iter()
        .map(|ex| {
            let get = |key: &str| ex.meta.get(key).map_or(&[][..], |v| v.as_bytes());
            let ctx = Context::new().name(get("name")).prefix(get("prefix")).path(get("path")).surrounding(get("surrounding"));
            Candidate::new(ex.input.as_deref().unwrap_or_default().as_bytes(), &ctx)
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
    assert!(p50 < 250_000, "p50 decision latency {p50} ns is over the 250 µs debug-profile tolerance (published release S1 is about 6 µs)");
    let t = std::time::Instant::now();
    for i in 0..20_000 {
        let _ = std::hint::black_box(model.decide(std::hint::black_box(&candidates[i % candidates.len()])).expect("decision"));
    }
    let per_sec = 20_000.0 / t.elapsed().as_secs_f64();
    assert!(
        per_sec >= 3_000.0,
        "throughput {per_sec:.0}/s is under the 3k/s debug-profile tolerance (published release S1 is about 65 k/s)"
    );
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

/// Long secret-shaped tokens stay at or above erk's keep threshold, 0.10 (#108): a 2 KiB
/// JWT-shaped token, and random base64url tokens of 1, 2, 3 and 4 KiB, each in `token = "..."`
/// with the context erk passes. The tokens are generated here from a fixed counter (no committed
/// long look-alike, no real secret). The model before #108 scored this JWT 0.0003.
#[test]
fn long_secret_shaped_tokens_score_above_erks_threshold() {
    use tot_model::Limits;
    use tot_model::classify::{CONTEXT_BYTES, Classifier, Context};
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let bytes = std::fs::read(repo_root().join("models/secret.json")).expect("model");
    let limits = Limits::default();
    let pin = tot_model::id_of(&bytes, &limits).expect("model id");
    let classifier = Classifier::load(&bytes, &pin, &limits).expect("classifier");
    let mut state = 0x7465_7374_u64;
    let mut random = |n: usize| -> String {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                char::from(ALPHABET[usize::try_from(state >> 58).expect("6 bits")])
            })
            .collect()
    };
    let score = |token: &str| {
        let input = format!("token = \"{token}\"");
        let start = "token = \"".len();
        let context = Context::around(input.as_bytes(), start..start + token.len(), "high-entropy", CONTEXT_BYTES);
        classifier.classify(token.as_bytes(), &context).expect("decision").score
    };
    // eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9 is {"alg":"HS256","typ":"JWT"}; eyJzdWIiOiJleGFtcGxl
    // starts {"sub":"example. The rest of the payload and the signature are random base64url.
    let header = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9";
    let payload = format!("eyJzdWIiOiJleGFtcGxl{}", random(2048 - header.len() - 20 - 2 - 43));
    let jwt = format!("{header}.{payload}.{}", random(43));
    assert_eq!(jwt.len(), 2048);
    let jwt_score = score(&jwt);
    assert!(jwt_score >= 0.10, "a 2 KiB JWT-shaped token scores {jwt_score}, below erk's 0.10");
    for len in [1024, 2048, 3072, 4096] {
        let s = score(&random(len));
        assert!(s >= 0.10, "a random {len}-byte base64url token scores {s}, below erk's 0.10");
    }
}

/// Short secret-shaped tokens in a quoted literal with no secret word stay at or above erk's keep
/// threshold, 0.10 (#111): random alphanumeric tokens of 16 to 64 bytes in `const BODY: &str =
/// "...";` and `"value": "...",`, and random hex in `let token = "...";`, each with the context
/// erk passes. The model before #111's fix suppressed about 70% of them (mean score 0.07 to 0.10)
/// while main's kept all of them (0.24 to 0.42). The tokens are generated here from a fixed
/// counter: no committed look-alike, no real secret.
#[test]
fn short_tokens_in_neutral_quoted_literals_score_above_erks_threshold() {
    use tot_model::Limits;
    use tot_model::classify::{CONTEXT_BYTES, Classifier, Context};
    const ALNUM: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    const HEX: &[u8] = b"0123456789abcdef";
    let bytes = std::fs::read(repo_root().join("models/secret.json")).expect("model");
    let limits = Limits::default();
    let pin = tot_model::id_of(&bytes, &limits).expect("model id");
    let classifier = Classifier::load(&bytes, &pin, &limits).expect("classifier");
    let mut state = 0x0073_686f_7274_u64;
    let mut random = |alphabet: &[u8], n: usize| -> String {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let at = usize::try_from(state >> 33).expect("31 bits") % alphabet.len();
                char::from(alphabet[at])
            })
            .collect()
    };
    let lines: [(&str, &str, &[u8]); 3] =
        [("    const BODY: &str = \"", "\";", ALNUM), ("  \"value\": \"", "\",", ALNUM), ("    let token = \"", "\";", HEX)];
    let mut low = Vec::new();
    for len in [16, 20, 24, 32, 40, 48, 64] {
        for (before, after, alphabet) in lines {
            for _ in 0..8 {
                let token = random(alphabet, len);
                let input = format!("{before}{token}{after}");
                let range = before.len()..before.len() + token.len();
                let context = Context::around(input.as_bytes(), range, "high-entropy", CONTEXT_BYTES);
                let score = classifier.classify(token.as_bytes(), &context).expect("decision").score;
                if score < 0.10 {
                    low.push(format!("{input} scores {score:.3}"));
                }
            }
        }
    }
    assert!(low.is_empty(), "{} of 168 short tokens score below erk's 0.10:\n{}", low.len(), low.join("\n"));
}

/// The lines erk scans passwords and tokens in, as (name, text before the candidate, the part of the
/// candidate before the value, text after it, the value kinds tried in it). `-p` belongs to the
/// candidate: erk reads `-p<password>` as one word.
const ERK_SHAPES: &[(&str, &str, &str, &str, &[ShapeValue])] = {
    use ShapeValue::{Alnum, AlnumLong, Hex, KeyLine, KeyStart, Longest, Symbols};
    const ALL: &[ShapeValue] = &[Symbols, Alnum, AlnumLong, Longest, Hex];
    // Without hex: alone on a line it reads as a digest, and both models suppress about nine in ten.
    const DIFF: &[ShapeValue] = &[Symbols, Alnum, AlnumLong, Longest, KeyLine, KeyStart];
    &[
        ("prose `pw <v>`", "pw ", "", "", ALL),
        ("prose `log in with <v> …`", "log in with ", "", " for the staging box", ALL),
        ("prose `it's <v> i think`", "it's ", "", " i think", ALL),
        ("prose `the password is <v>`", "the password is ", "", " until friday", ALL),
        ("markdown `` `<v>` ``", "Use `", "", "` to sign in.", ALL),
        ("cli `mysql -p<v>`", "mysql -u root ", "-p", " app", ALL),
        ("cli `curl -u user:<v>`", "curl -u admin:", "", " https://api.example.invalid/v1/status", ALL),
        ("cli `--password <v>`", "deploy login --user ci --password ", "", "", ALL),
        ("cli `sshpass -p <v>`", "sshpass -p ", "", " ssh deploy@build.example.invalid", ALL),
        ("conn `postgres://u:<v>@h/db`", "postgres://app:", "", "@db.example.invalid/prod", ALL),
        ("conn `DATABASE_URL=…`", "DATABASE_URL=mysql://root:", "", "@127.0.0.1:3306/app", ALL),
        ("env `PW=<v>`", "PW=", "", "", ALL),
        ("env `export DB_PASSWORD=<v>`", "export DB_PASSWORD=", "", "", ALL),
        ("yaml `password: <v>`", "  password: ", "", "", ALL),
        ("yaml `value: <v>`", "  value: ", "", "", ALL),
        ("json `\"password\": \"<v>\"`", "  \"password\": \"", "", "\",", ALL),
        ("json `\"value\": \"<v>\"`", "  \"value\": \"", "", "\",", ALL),
        ("toml `password = \"<v>\"`", "password = \"", "", "\"", ALL),
        ("toml `body = \"<v>\"`", "body = \"", "", "\"", ALL),
        ("rust `let password = \"<v>\"`", "    let password = \"", "", "\";", ALL),
        ("rust `const BODY: &str = \"<v>\"`", "    const BODY: &str = \"", "", "\";", ALL),
        ("rust `let token = \"<v>\"`", "    let token = \"", "", "\";", ALL),
        ("python `PASSWORD = '<v>'`", "    PASSWORD = '", "", "'", ALL),
        ("python `check('<v>')`", "    check('", "", "')", ALL),
        ("js `const password = \"<v>\"`", "const password = \"", "", "\";", ALL),
        ("js `fetch(…, { body: \"<v>\" })`", "  fetch(url, { body: \"", "", "\" });", ALL),
        ("bare `<v>`", "", "", "", ALL),
        ("diff `+<v>`", "@@ -1,3 +1,3 @@\n", "+", "\n", DIFF),
        ("diff `-<v>`", "@@ -1,3 +1,3 @@\n", "-", "\n", DIFF),
    ]
};

/// What a value of an [`ERK_SHAPES`] line is: a password with symbols (14 to 24 bytes, two or more
/// of `!#$%&*?@^~`, as erk's own examples), a random alphanumeric token, short (20 to 24 bytes, erk's
/// base64 minimum is 20) or long (32 to 64), lower-case hex (32 to 64, erk's hex minimum is 32),
/// base64 longer than any other kind (65 to 512, erk's maximum), or a line of a private key: a full one
/// of its body, as PEM (64), `ssh-keygen` (70) and MIME (76) wrap it, or the first of a PKCS#8 Ed25519
/// or SEC1 P-256 key, which starts with fixed bytes. A certificate's lines look like a key's: in a diff
/// that shows no header, both must be kept.
#[derive(Clone, Copy, Debug)]
enum ShapeValue {
    Symbols,
    Alnum,
    AlnumLong,
    Hex,
    Longest,
    KeyLine,
    KeyStart,
}

impl ShapeValue {
    /// The model before #108 is no measure for these: it suppresses most of the longest.
    const fn never_suppressed(self) -> bool {
        matches!(self, Self::Longest | Self::KeyLine | Self::KeyStart)
    }
}

/// erk's examples of passwords its entropy detector redacts, in the lines erk shows them in
/// (erk crates/erk-scan/src/entropy.rs and entropy/tests.rs, as (before, candidate, after)).
const ERK_EXAMPLE_PASSWORDS: &[(&str, &str, &str)] = &[
    ("//!   was a hit, for passwords such as `", "x7$Kq!2@pL#9vZm4", "` and `qIoK.Ri?vlL5=Xs`; the word must hold"),
    ("//!   was a hit, for passwords such as `x7$Kq!2@pL#9vZm4` and `", "qIoK.Ri?vlL5=Xs", "`; the word must hold"),
    ("//! is read whole as a password too (`", "x7(Kq!2@pL,9vZm4", "`), when it has two of `!#$%&*?@^~` and none of"),
    ("pw ", "xK9#mQ2$vL7!pR4@wZ", ""),
];

/// How many more of a shape's 100 values the committed model may suppress than the model before #108.
const SHAPE_TOLERANCE: usize = 3;

/// No line shape erk scans loses secrets to the classifier (#111): for each of [`ERK_SHAPES`] and
/// each kind of value, 100 values drawn here from a fixed counter are scored with the context erk
/// passes, and the committed model may suppress (score below erk's 0.10) at most
/// [`SHAPE_TOLERANCE`] more of them (of the longest values and the lines of a key, that many in all)
/// than the model before #108 (`tests/models/secret-1.0.0.json`,
/// `sha256:a9045641…`, committed as the reference). Each fix pass of #111 moved a regression to a
/// context nothing measured (quoted tokens, then plain-text passwords at about half suppressed);
/// this covers the contexts erk exists for. erk's own example passwords must score 0.10 or more.
/// The values are generated, so no committed look-alike and no real secret.
#[test]
fn secret_model_suppresses_no_erk_shape_more_than_the_model_before_108() {
    use tot_model::Limits;
    use tot_model::classify::{CONTEXT_BYTES, Classifier, Context};
    const ALNUM: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    const SYMBOLS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&*?@^~";
    const HEX: &[u8] = b"0123456789abcdef";
    const BASE64: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const PER_SHAPE: usize = 100;
    let load = |path: &str| {
        let bytes = std::fs::read(repo_root().join(path)).expect("model");
        let limits = Limits::default();
        let pin = tot_model::id_of(&bytes, &limits).expect("model id");
        Classifier::load(&bytes, &pin, &limits).expect("classifier")
    };
    let (before, now) = (load("apps/tot/tests/models/secret-1.0.0.json"), load("models/secret.json"));
    let score = |classifier: &Classifier, input: &str, range: std::ops::Range<usize>| {
        let context = Context::around(input.as_bytes(), range.clone(), "high-entropy", CONTEXT_BYTES);
        classifier.classify(&input.as_bytes()[range], &context).expect("decision").score
    };
    let mut state = 0x0065_726b_7368_6170_u64;
    let mut next = |below: usize| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(state >> 33).expect("31 bits") % below
    };
    let mut value = |kind: ShapeValue| loop {
        let (alphabet, len) = match kind {
            ShapeValue::Symbols => (SYMBOLS, 14 + next(11)),
            ShapeValue::Alnum => (ALNUM, 20 + next(5)),
            ShapeValue::AlnumLong => (ALNUM, 32 + next(33)),
            ShapeValue::Hex => (HEX, 32 + next(33)),
            ShapeValue::Longest => (BASE64, 65 + next(448)),
            ShapeValue::KeyLine => (BASE64, [64, 70, 76][next(3)]),
            ShapeValue::KeyStart => (BASE64, 64),
        };
        let mut v: String = (0..len).map(|_| char::from(alphabet[next(alphabet.len())])).collect();
        if matches!(kind, ShapeValue::KeyStart) {
            // The DER before the 32 private bytes.
            let start = ["MC4CAQAwBQYDK2VwBCIEI", "MHcCAQEEI"][next(2)];
            v.replace_range(..start.len(), start);
        }
        let has = |f: fn(&u8) -> bool| v.as_bytes().iter().any(f);
        let ok = match kind {
            ShapeValue::Symbols => {
                v.bytes().filter(|b| b"!#$%&*?@^~".contains(b)).count() >= 2
                    && has(u8::is_ascii_digit)
                    && has(u8::is_ascii_lowercase)
                    && has(u8::is_ascii_uppercase)
            }
            ShapeValue::Alnum | ShapeValue::AlnumLong | ShapeValue::Longest | ShapeValue::KeyLine | ShapeValue::KeyStart => {
                has(u8::is_ascii_digit) && has(u8::is_ascii_lowercase) && has(u8::is_ascii_uppercase)
            }
            ShapeValue::Hex => has(u8::is_ascii_digit) && has(u8::is_ascii_lowercase),
        };
        if ok {
            break v;
        }
    };
    let mut table = String::from("shape | value | suppressed before #108 | suppressed now\n");
    let mut worse = Vec::new();
    for (name, head, lead, tail, kinds) in ERK_SHAPES {
        for kind in *kinds {
            let (mut was, mut is) = (0, 0);
            for _ in 0..PER_SHAPE {
                let input = format!("{head}{lead}{}{tail}", value(*kind));
                let range = head.len()..input.len() - tail.len();
                was += usize::from(score(&before, &input, range.clone()) < 0.10);
                is += usize::from(score(&now, &input, range) < 0.10);
            }
            let row = format!("{name} | {kind:?} | {was} | {is}");
            table.push_str(&row);
            table.push('\n');
            if is > SHAPE_TOLERANCE + if kind.never_suppressed() { 0 } else { was } {
                worse.push(row);
            }
        }
    }
    eprintln!("{table}");
    let mut low = Vec::new();
    for (head, candidate, tail) in ERK_EXAMPLE_PASSWORDS {
        let input = format!("{head}{candidate}{tail}");
        let s = score(&now, &input, head.len()..head.len() + candidate.len());
        if s < 0.10 {
            low.push(format!("{candidate} in {input:?} scores {s:.3}"));
        }
    }
    assert!(
        worse.is_empty(),
        "{} shapes lose more than {SHAPE_TOLERANCE} of {PER_SHAPE} values to the classifier against the model before #108:\n{}",
        worse.len(),
        worse.join("\n")
    );
    assert!(low.is_empty(), "erk's example passwords score below its 0.10:\n{}", low.join("\n"));
}

/// README "Commands" names every `tot` subcommand and no other: a hand-kept table that mirrors the
/// code drifts unless something checks it (AGENTS.md, "Layout").
#[test]
fn readme_command_table_matches_the_cli() {
    let help = tot().arg("--help").output().expect("tot --help");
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
}

/// A repo (`release_repo`) pushed to a local bare origin, and stand-ins for cargo, gh and
/// release-plan that record their arguments (gh also keeps the PR body) in the origin's directory
/// as `calls`. The release-plan stand-in answers `changelog section` with a fixed section; what it
/// decides is tested in its own repository. Returns (repo, origin, env).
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
        (
            "release-plan",
            format!(
                "#!/bin/sh\necho \"release-plan $*\" >> '{0}'\ncase \"$1 $2\" in\n  'changelog section') printf '### Fixed\\n\\n- the thing\\n' ;;\nesac\nexit 0\n",
                calls.display()
            ),
        ),
    ] {
        let fake = origin.join(tool);
        write(&fake, &body);
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).expect("chmod fake");
        let key = if tool == "release-plan" { "RELEASE_PLAN".to_owned() } else { tool.to_uppercase() };
        env.push((key, fake.display().to_string()));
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
    assert_eq!(git(&origin, &["tag", "-l"]), "", "the release workflow makes the tag, not release.sh");
    assert_eq!(git(&dir, &["tag", "-l"]), "");

    let calls = std::fs::read_to_string(origin.join("calls")).expect("read calls");
    assert!(calls.contains("cargo update --workspace --offline\n"), "{calls}");
    assert!(
        calls.contains("release-plan changelog cut 0.2.0 2026-12-11\n") && calls.contains("release-plan changelog section 0.2.0\n"),
        "the changelog is cut and its section is the PR body: {calls}"
    );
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
fn release_refuses_a_dirty_tree_or_an_existing_tag() {
    let (dir, origin, env) = release_pr_setup("release-refuse", CHANGELOG);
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
    assert!(!origin.join("calls").exists(), "nothing reached cargo or release-plan");
}

#[test]
#[cfg(unix)]
fn notes_cover_an_untagged_commit() {
    // The release job writes notes before the tag exists, from the commit.
    let dir = release_repo("notes", CHANGELOG);
    git(&dir, &["tag", "v0.1.0"]);
    write(&dir.join("fix.txt"), "x");
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-qm", "fix the thing"]);
    let plan = dir.join("release-plan");
    write(&plan, "#!/bin/sh\ncase \"$1 $2\" in 'changelog section') printf '### Fixed\\n\\n- the thing\\n' ;; esac\n");
    std::fs::set_permissions(&plan, std::os::unix::fs::PermissionsExt::from_mode(0o755)).expect("chmod fake");
    let head = git(&dir, &["rev-parse", "HEAD"]);
    let env = [("GITHUB_REPOSITORY", "o/r"), ("RELEASE_PLAN", plan.to_str().expect("utf-8 path"))];
    let (code, out, err) = release_script(&dir, "notes.sh", &["v0.2.0", &head], &env);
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

// `tot train` (docs/training.md): models trained by recipes from committed and made-up datasets.

/// `tot train` on the recipe `json`, written to a file in `tmp`, and `dataset`, into `out`.
fn tot_train(tmp: &tot_testkit::Scratch, json: &Value, dataset: &str, out: &std::path::Path, more: &[&str]) -> std::process::Output {
    let recipe = tmp.join("recipe.json");
    std::fs::write(&recipe, json.to_string()).expect("write recipe");
    let mut tot = tot();
    tot.current_dir(repo_root()).arg("train").arg(recipe).arg(dataset).arg("--out").arg(out).args(more);
    tot.output().expect("tot train")
}

/// The whole-dataset metrics of `model` on `dataset`.
fn eval_all(model: &str, dataset: &str, positive: &str) -> Value {
    let out = tot_eval(&[model, dataset, "--positive", positive, "--format", "json"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice::<Value>(&out.stdout).expect("json")["all"].take()
}

/// `tot train` and `tot eval` add their runs to the log, and `tot runs` lists and compares them. No
/// path gets into the log, and stdout is what it is without one.
#[test]
fn runs_are_recorded_listed_and_compared() {
    let tmp = tot_testkit::Scratch::new("e2e-runs");
    let log = tmp.join("runs.jsonl");
    let log_arg = log.to_str().expect("utf-8 path");
    let dataset = committed_dataset("datasets/secret-vs-not");
    let dataset = dataset.to_str().expect("utf-8 path");
    let recipe: Value = serde_json::from_str(&repo_file("models/recipes/secret.json")).expect("recipe");
    let model = tmp.join("model.json");
    let ok = |out: std::process::Output| {
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).expect("utf-8")
    };
    ok(tot_train(&tmp, &recipe, dataset, &model, &["--run-log", log_arg]));
    let eval = [model.to_str().expect("utf-8 path"), dataset, "--positive", "secret"];
    let plain = ok(tot_eval(&eval));
    assert_eq!(ok(tot_eval(&[&eval[..], &["--run-log", log_arg]].concat())), plain);
    // The variable names the log too.
    ok(tot().current_dir(repo_root()).env("RUNZ_LOG", &log).arg("eval").args(eval).args(["--threshold", "2"]).output().expect("tot eval"));
    // An empty `RUNZ_LOG` is no log, not an error.
    ok(tot().current_dir(repo_root()).env("RUNZ_LOG", "").arg("eval").args(eval).output().expect("tot eval"));

    let text = std::fs::read_to_string(&log).expect("read the log");
    assert!(!text.contains(tmp.to_str().expect("utf-8 path")) && !text.contains(dataset), "{text}");
    let runs: Vec<Value> = text.lines().map(|line| serde_json::from_str(line).expect("json")).collect();
    let tools: Vec<&str> = runs.iter().filter_map(|run| run["tool"].as_str()).collect();
    assert_eq!(tools, ["tot train", "tot eval", "tot eval"]);
    assert_eq!((&runs[0]["recipe"], &runs[0]["params"]["linear.l2"]), (&Value::from("recipe.json"), &recipe["linear"]["l2"]));
    assert_eq!((&runs[0]["model"], &runs[0]["dataset"]), (&runs[1]["model"], &runs[1]["dataset"]));
    let report = eval_all(eval[0], dataset, "secret");
    assert_eq!((&runs[1]["metrics"]["recall"], &runs[1]["metrics"]["roc_auc"]), (&report["recall"], &report["roc"]["auc"]));

    let listed = |args: &[&str]| ok(tot().args(["runs", "--run-log", log_arg]).args(args).output().expect("tot runs"));
    assert_eq!(listed(&[]).lines().count(), 5);
    assert_eq!(listed(&["--tool", "tot eval", "--last", "1"]).lines().count(), 3);
    let compared = listed(&["2", "3"]);
    assert!(compared.contains("| params.threshold ") && !compared.contains("| model "), "{compared}");

    // An eval that misses its target fails, and is recorded.
    let out = tot_eval(&[&eval[..], &["--threshold", "1000", "--min-recall", "0.5", "--run-log", log_arg]].concat());
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("target missed"), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(listed(&[]).lines().count(), 6);

    // A log that can't be read stops the run before it writes a model.
    std::fs::write(&log, "not a run\n").expect("write");
    let other = tmp.join("other.json");
    let out = tot_train(&tmp, &recipe, dataset, &other, &["--run-log", log_arg]);
    assert!(!out.status.success() && !other.exists());
    assert!(String::from_utf8_lossy(&out.stderr).contains("line 1"), "{}", String::from_utf8_lossy(&out.stderr));
    // So does one that can't be made.
    let nowhere = tmp.join("no-such-directory/runs.jsonl");
    let out = tot_train(&tmp, &recipe, dataset, &other, &["--run-log", nowhere.to_str().expect("utf-8 path")]);
    assert!(!out.status.success() && !other.exists());
}

/// The secret recipe gives the same model on every platform, pinned by its id, about as good as
/// the one `tools/train/secret/train.py` makes. If the trainer or the dataset changes on purpose, take the id it prints.
#[test]
fn train_gives_one_secret_model_as_good_as_the_python_one() {
    const ID: &str = "sha256:7ecff71d53d3df1f297daa9203dea901673a321b1ceaaea1aa35949ffd0a8976";
    let tmp = tot_testkit::Scratch::new("e2e-train-secret");
    let dataset = committed_dataset("datasets/secret-vs-not");
    let dataset = dataset.to_str().expect("utf-8 path");
    let recipe: Value = serde_json::from_str(&repo_file("models/recipes/secret.json")).expect("recipe");
    let model = tmp.join("model.json");
    let out = tot_train(&tmp, &recipe, dataset, &model, &[]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(said.contains(&format!("model id: {ID}\n")), "{said}");

    let trained = eval_all(model.to_str().expect("utf-8 path"), dataset, "secret");
    let python = eval_all("apps/tot/tests/models/secret-1.1.0.json", dataset, "secret");
    for (metric, margin) in [("/precision", 0.01), ("/recall", 0.01), ("/roc/auc", 0.001)] {
        let of = |v: &Value| v.pointer(metric).and_then(Value::as_f64).expect(metric);
        assert!((of(&trained) - of(&python)).abs() <= margin, "{metric}: {} and from Python {}", of(&trained), of(&python));
    }
}

/// A text model learns the words that tell its examples apart, scores a text it has not seen, and
/// leaves out one with no term of its vocabulary. Training it again gives the same bytes.
#[test]
fn train_makes_a_text_model() {
    let tmp = tot_testkit::Scratch::new("e2e-train-text");
    let line = |id: &str, input: &str, label: &str| format!("{}\n", serde_json::json!({"id": id, "input": input, "label": label}));
    let known = [
        line("a", "win free coins today", "secret"),
        line("b", "free coins, win now", "secret"),
        line("c", "the build fails on linux", "not_secret"),
        line("d", "linux build fails again", "not_secret"),
        line("e", "?", "not_secret"),
    ];
    let dataset = eval_dataset(&tmp.join("known"), &known.concat());
    let recipe: Value = serde_json::json!({
        "format": 1, "features": "tot-text-features-v1", "positive": "secret", "linear": {"l2": 0.01},
        "text": {"max_terms": 100, "min_texts": 2},
    });
    let (first, second) = (tmp.join("first.json"), tmp.join("second.json"));
    for model in [&first, &second] {
        let out = tot_train(&tmp, &recipe, &dataset, model, &[]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(said.contains("4 right of the 4 examples it was fitted on, 1 left out"), "{said}");
    }
    let bytes = std::fs::read(&first).expect("model");
    assert_eq!(bytes, std::fs::read(&second).expect("model"));
    let names = serde_json::from_slice::<Value>(&bytes).expect("json")["feature_names"].take();
    let names: Vec<&str> = names.as_array().expect("names").iter().filter_map(Value::as_str).collect();
    assert!(names.is_sorted() && names.contains(&"w:free") && !names.contains(&"w:today"), "{names:?}");

    let new = [line("f", "get free coins", "secret"), line("g", "it fails on my linux", "not_secret")];
    let all = eval_all(first.to_str().expect("utf-8 path"), &eval_dataset(&tmp.join("new"), &new.concat()), "secret");
    assert_eq!(all["confusion"], serde_json::json!({"true_positives": 1, "false_positives": 0, "true_negatives": 1, "false_negatives": 0}));
}

/// A recipe for version 2 of the text features gives a model of that version, which `tot eval` reads as
/// one: it knows a word in fullwidth letters, which a model of version 1 does not.
#[test]
fn train_makes_a_text_model_of_version_2() {
    let tmp = tot_testkit::Scratch::new("e2e-train-text-v2");
    let line = |id: &str, input: &str, label: &str| format!("{}\n", serde_json::json!({"id": id, "input": input, "label": label}));
    let known = [line("a", "win free coins", "secret"), line("b", "the build fails", "not_secret")];
    let dataset = eval_dataset(&tmp.join("known"), &known.concat());
    let new = [line("c", "ＦＲＥＥ ＣＯＩＮＳ", "secret"), line("d", "ｂｕｉｌｄ", "not_secret")];
    let new = eval_dataset(&tmp.join("new"), &new.concat());
    let train = |tag: &str| {
        let recipe = serde_json::json!({
            "format": 1, "features": tag, "positive": "secret", "linear": {"l2": 0.01},
            "text": {"max_terms": 1000, "min_texts": 1},
        });
        let model = tmp.join(format!("{tag}.json"));
        let out = tot_train(&tmp, &recipe, &dataset, &model, &[]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let bytes = std::fs::read(&model).expect("model");
        assert_eq!(serde_json::from_slice::<Value>(&bytes).expect("json")["meta"]["features"], tag);
        model.to_str().expect("utf-8 path").to_owned()
    };
    let all = eval_all(&train("tot-text-features-v2+unicode-16.0"), &new, "secret");
    assert_eq!(all["confusion"], serde_json::json!({"true_positives": 1, "false_positives": 0, "true_negatives": 1, "false_negatives": 0}));
    let ask = "{\"id\":\"q\",\"input\":\"ＦＲＥＥ\"}\n";
    let answer = tot_score(&[&train("tot-text-features-v1")], ask).expect("answers");
    assert!(answer[0]["undecided"].is_string(), "{answer:?}");
}

/// A dataset of records in `dir`: `flaky` when the rerun passed, whatever the minutes, which are missing
/// in the first three. The field `minutes` has a default if `with_default`.
fn record_dataset(dir: &std::path::Path, with_default: bool) -> String {
    use tot_core::dataset::{Limits, Manifest, parse_examples_with, version_id};
    let mut minutes = serde_json::json!({"name": "minutes", "type": "number"});
    if with_default {
        minutes["default"] = 1000.0.into();
    }
    let fields = serde_json::json!([{"name": "rerun_passed", "type": "bool", "default": false}, minutes]);
    let lines: String = (0..8)
        .map(|i| {
            let mut record = serde_json::json!({"rerun_passed": i % 2 == 0});
            if i > 2 {
                record["minutes"] = (1000 + i * 100).into();
            }
            format!(
                "{}\n",
                serde_json::json!({"id": format!("r{i}"), "record": record, "label": if i % 2 == 0 { "flaky" } else { "real" }})
            )
        })
        .collect();
    let mut manifest = serde_json::json!({
        "format": 1, "name": "reruns", "version": "1.0.0", "description": "Made for a test.", "labels": ["flaky", "real"],
        "provenance": {"source": "test", "synthetic": true, "license": "CC0-1.0", "labeled_by": "test", "created": "2026-12-25"},
        "schema": {"name": "reruns", "version": 1, "fields": fields},
        "examples": {"file": "examples.jsonl", "count": 8, "id": format!("sha256:{}", "0".repeat(64))},
    });
    let parsed = Manifest::parse(&manifest.to_string(), &Limits::default()).expect("manifest");
    let examples = parse_examples_with(lines.as_bytes(), &parsed.labels, parsed.schema.as_ref(), &Limits::default()).expect("examples");
    manifest["examples"]["id"] = version_id(&parsed, &examples).into();
    std::fs::create_dir_all(dir).expect("mkdir dataset");
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).expect("write manifest");
    std::fs::write(dir.join("examples.jsonl"), lines).expect("write examples");
    dir.to_str().expect("utf-8 path").to_owned()
}

/// A record model fits its schema, defaults in place of missing values, and features of very
/// different sizes don't keep it from finding the one that matters.
#[test]
fn train_makes_a_record_model() {
    let tmp = tot_testkit::Scratch::new("e2e-train-record");
    let dataset = record_dataset(&tmp.join("reruns"), true);
    let recipe: Value = serde_json::json!({"format": 1, "features": "tot-record:reruns/v1", "positive": "flaky", "linear": {"l2": 0.01}});
    let model = tmp.join("model.json");
    let out = tot_train(&tmp, &recipe, &dataset, &model, &[]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let all = eval_all(model.to_str().expect("utf-8 path"), &dataset, "flaky");
    assert_eq!(all["confusion"], serde_json::json!({"true_positives": 4, "false_positives": 0, "true_negatives": 4, "false_negatives": 0}));
}

/// The tree recipe gives the same model on every platform, pinned by its id. It learns more of its
/// examples than the linear one: 795 of the 800.
#[test]
fn train_gives_one_tree_model() {
    const ID: &str = "sha256:e70c25f28610e8476ac56caa60ae9797bdb149bb0f203c8991a4d711a5e7bc81";
    let tmp = tot_testkit::Scratch::new("e2e-train-trees");
    let dataset = committed_dataset("datasets/secret-vs-not");
    let recipe: Value = serde_json::from_str(&repo_file("models/recipes/secret-trees.json")).expect("recipe");
    let model = tmp.join("model.json");
    let out = tot_train(&tmp, &recipe, dataset.to_str().expect("utf-8 path"), &model, &[]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(said.contains(&format!("model id: {ID}\n")) && said.contains("795 right of the 800"), "{said}");
}

/// Trees take records with values missing and no default for them, which a linear model can't.
#[test]
fn train_makes_a_tree_model_of_records_with_values_missing() {
    let tmp = tot_testkit::Scratch::new("e2e-train-tree-records");
    let dataset = record_dataset(&tmp.join("reruns"), false);
    let trees = serde_json::json!({"rounds": 5, "depth": 2, "learning_rate": 0.5, "l2": 1.0, "min_weight": 0.1});
    let recipe: Value = serde_json::json!({"format": 1, "features": "tot-record:reruns/v1", "positive": "flaky", "trees": trees});
    let model = tmp.join("model.json");
    let out = tot_train(&tmp, &recipe, &dataset, &model, &[]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let all = eval_all(model.to_str().expect("utf-8 path"), &dataset, "flaky");
    assert_eq!(all["confusion"], serde_json::json!({"true_positives": 4, "false_positives": 0, "true_negatives": 4, "false_negatives": 0}));
}

/// Every recipe and dataset that don't belong together are refused, saying why, and nothing is
/// written.
#[test]
fn train_refuses_what_it_cannot_train() {
    let tmp = tot_testkit::Scratch::new("e2e-train-refuses");
    let model = tmp.join("model.json");
    let strings = eval_fixture();
    let records = record_dataset(&tmp.join("records"), false);
    let one = eval_dataset(&tmp.join("one"), "{\"id\":\"a\",\"input\":\"x\",\"label\":\"secret\"}\n");
    let recipe = |change: Value| {
        let mut r = serde_json::json!({"format": 1, "features": "tot-string-features-v2", "positive": "secret", "linear": {"l2": 0.01}});
        r.as_object_mut().expect("object").extend(change.as_object().expect("object").clone());
        r
    };
    let text = "tot-text-features-v1";
    let trees = |field: &str, value: Value| {
        let mut trees = serde_json::json!({"rounds": 5, "depth": 2, "learning_rate": 0.5, "l2": 1.0, "min_weight": 1.0});
        trees[field] = value;
        serde_json::json!({"linear": null, "trees": trees})
    };
    for (change, dataset, why) in [
        (serde_json::json!({"format": 2}), strings, "format 2"),
        (serde_json::json!({"seed": 1}), strings, "unknown field `seed`"),
        (serde_json::json!({"linear": {"l2": 0.0}}), strings, "linear.l2 must be from"),
        (serde_json::json!({"linear": null}), strings, "exactly one of linear and trees"),
        (serde_json::json!({"trees": trees("depth", 2.into())["trees"]}), strings, "exactly one of linear and trees"),
        (
            serde_json::json!({"linear": null, "trees": trees("depth", 2.into())["trees"], "features": text}),
            strings,
            "trees can't read text",
        ),
        (trees("rounds", 0.into()), strings, "trees.rounds must be from"),
        (trees("depth", 13.into()), strings, "trees.depth must be from"),
        (trees("learning_rate", 1.5.into()), strings, "trees.learning_rate must be from"),
        (trees("l2", 0.into()), strings, "trees.l2 must be from"),
        (trees("min_weight", (-1).into()), strings, "trees.min_weight must be from"),
        (serde_json::json!({"positive": "spam"}), strings, "not one of the dataset's labels"),
        (serde_json::json!({"dataset": "sha256:other"}), strings, "the recipe is for the dataset sha256:other"),
        (serde_json::json!({"features": "tot-string-features-v1"}), strings, "the recipe is for the features"),
        (serde_json::json!({"features": text}), strings, "how the vocabulary is chosen"),
        (
            serde_json::json!({"features": text, "text": {"max_terms": 40_000, "min_texts": 1}}),
            strings,
            "text.max_terms must be from 1 to 32768",
        ),
        (serde_json::json!({"features": text, "text": {"max_terms": 9, "min_texts": 99}}), strings, "no term is in 99 texts"),
        (serde_json::json!({"text": {"max_terms": 9, "min_texts": 1}}), strings, "the recipe has a vocabulary"),
        (serde_json::json!({}), &one, "need examples labeled \"secret\" and"),
        (serde_json::json!({"positive": "flaky"}), &records, "the recipe is for the features"),
        (
            serde_json::json!({"positive": "flaky", "features": text, "text": {"max_terms": 9, "min_texts": 1}}),
            &records,
            "the recipe is for the features",
        ),
        (serde_json::json!({"positive": "flaky", "features": "tot-record:reruns/v1"}), &records, "\"minutes\" has no default"),
    ] {
        let out = tot_train(&tmp, &recipe(change.clone()), dataset, &model, &[]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains(why), "{change}: {err}");
        assert!(!model.exists(), "{change}");
    }
}

/// A dataset that is not synthetic trains a model only with `--allow-real`, and only into a directory
/// outside every work tree.
#[test]
fn train_on_a_real_dataset_writes_only_outside_a_work_tree() {
    let tmp = scratch_outside_work_trees("train-real");
    let lines = format!("{}{}", real_lines(), "{\"id\":\"z\",\"input\":\"plain words\",\"label\":\"not_secret\"}\n");
    let real = eval_dataset_marked(&tmp.join("real"), &lines, false);
    let recipe: Value = serde_json::from_str(&repo_file("models/recipes/secret.json")).expect("recipe");
    let tree = tmp.join("tree");
    std::fs::create_dir_all(tree.join(".git")).expect("mkdir .git");
    std::fs::create_dir_all(tree.join("models")).expect("mkdir models");
    let (inside, outside) = (tree.join("models").join("m.json"), tmp.join("m.json"));
    for (model, more, why) in [(&outside, &[][..], "not marked synthetic"), (&inside, &["--allow-real"][..], "may hold words of it")] {
        let out = tot_train(&tmp, &recipe, &real, model, more);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains(why), "{err}");
        assert!(!model.exists());
    }
    let out = tot_train(&tmp, &recipe, &real, &outside, &["--allow-real"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_no_real_text(&out);
    assert!(outside.exists());
}

// `tot holdout` (docs/evals.md, "The time split").

/// 60 strings a day apart, newest first: a secret-looking one named `password` every other day.
fn timed_lines() -> String {
    let line = |day: i32| {
        let (label, name) = if day % 2 == 0 { ("secret", "password") } else { ("not_secret", "title") };
        let (time, kind) = (format!("2026-{:02}-{:02}", day / 28 + 1, day % 28 + 1), if day % 4 < 2 { "a" } else { "b" });
        let meta = serde_json::json!({"name": name, "time": time, "kind": kind});
        format!("{}\n", serde_json::json!({"id": format!("d{day}"), "input": "correct horse", "label": label, "meta": meta}))
    };
    (0..60).rev().map(line).collect()
}

/// `tot score` in the repository root, with `stdin` as its input: its output, or what it refused.
fn tot_score(args: &[&str], stdin: &str) -> Result<Vec<Value>, String> {
    use std::io::Write as _;
    let mut child = score_command(args).spawn().expect("tot score");
    let mut pipe = child.stdin.take().expect("piped");
    // It answers while it reads, so its answers are read while the inputs are sent: one after the other,
    // both pipes fill and neither side goes on.
    let out = std::thread::scope(|scope| {
        scope.spawn(move || {
            // One that refuses its arguments may be gone before it reads.
            let _ = pipe.write_all(stdin.as_bytes());
        });
        child.wait_with_output().expect("tot score")
    });
    if !out.status.success() {
        return Err(String::from_utf8(out.stderr).expect("utf-8"));
    }
    Ok(String::from_utf8(out.stdout).expect("utf-8").lines().map(|l| serde_json::from_str(l).expect("json")).collect())
}

fn score_command(args: &[&str]) -> std::process::Command {
    let mut command = tot();
    command.current_dir(repo_root()).arg("score").args(args);
    command.stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
    command
}

/// `tot score` decides as `tot eval` counts, on every kind of model, and names its reasons.
#[test]
fn score_decides_each_line_as_eval_does() {
    for (model, dataset, positive, schema) in [
        ("models/secret.json", "datasets/secret-vs-not", "secret", false),
        ("models/moderation.example.json", "datasets/moderation", "unwanted", false),
        (RECORD_MODEL, RECORD_DATASET, "real", true),
    ] {
        let dataset = committed_dataset(dataset).to_string_lossy().into_owned();
        let out = tot_eval(&[model, &dataset, "--positive", positive, "--format", "json"]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let report: Value = serde_json::from_slice(&out.stdout).expect("json");
        let examples = std::fs::read_to_string(repo_root().join(&dataset).join("examples.jsonl")).expect("examples");
        let args = if schema { vec![model, "--schema", &dataset] } else { vec![model] };
        let answers = tot_score(&args, &examples).expect("scores");
        assert_eq!(answers.len(), examples.lines().count(), "{model}");
        let mut flagged = [0_u64; 2];
        for (answer, line) in answers.iter().zip(examples.lines()) {
            let example: Value = serde_json::from_str(line).expect("json");
            assert_eq!(answer["input_id"], example["id"]);
            assert_eq!(answer["model"], report["model"], "{answer}");
            let (score, threshold) = (answer["score"].as_f64().expect("score"), answer["threshold"].as_f64().expect("threshold"));
            assert_eq!(answer["positive"], score >= threshold, "{answer}");
            assert_eq!(answer["probability"].as_f64().expect("probability") >= 0.5, score >= 0.0, "{answer}");
            let drivers = answer["drivers"].as_array().expect("drivers");
            assert!(drivers.len() <= 8 && drivers.iter().all(|d| d["feature"].is_string()), "{answer}");
            flagged[usize::from(example["label"] != positive)] += u64::from(score >= threshold);
        }
        let confusion = &report["all"]["confusion"];
        assert_eq!(
            [&confusion["true_positives"], &confusion["false_positives"]],
            [&Value::from(flagged[0]), &Value::from(flagged[1])],
            "{model}"
        );
    }
}

/// The input's context reaches a string model, `--drivers` bounds the reasons, a line needs no id, and
/// a text that the model can't score is answered, not refused.
#[test]
fn score_reads_context_and_says_when_it_cannot_tell() {
    let bare = tot_score(
        &["models/secret.json", "--drivers", "2"],
        "{\"input\":\"Zk3vQ9xT2mLp\"}\n{\"input\":\"Zk3vQ9xT2mLp\",\"meta\":{\"name\":\"api_key\"}}",
    )
    .expect("scores");
    assert_eq!((bare[0]["input_id"].as_str(), bare[1]["input_id"].as_str()), (Some("line 1"), Some("line 2")));
    assert!(bare[0]["score"].as_f64() < bare[1]["score"].as_f64(), "a secret's name raises the score: {bare:?}");
    assert_eq!(bare[0]["drivers"].as_array().map(Vec::len), Some(2));
    let unknown = tot_score(&["models/moderation.example.json"], "{\"id\":\"q\",\"input\":\"zzqx\"}\n").expect("answers");
    assert_eq!(unknown[0]["undecided"], "the text has no term of the model's vocabulary");
    assert!(unknown[0].get("positive").is_none() && unknown[0]["input_id"] == "q", "{unknown:?}");
    assert_eq!(tot_score(&["models/secret.json"], ""), Ok(Vec::new()));
}

/// What is wrong with a line is named with its number and never quoted: it can be a secret.
#[test]
fn score_refuses_without_quoting_the_input() {
    let schema = ["--schema", RECORD_DATASET];
    let text = ["models/secret.json"];
    let record = [RECORD_MODEL, schema[0], schema[1]];
    let long = format!("{{\"input\":\"SENTINEL{}\"}}", "x".repeat(1 << 20));
    for (args, line, why) in [
        (&text[..], "SENTINEL", "not JSON: column 1"),
        (&text, "{\"input\":7,\"id\":\"SENTINEL\"}", "not an input"),
        (&text, "{\"input\":\"a\",\"SENTINEL\":1}", "not an input"),
        (&text, "{\"id\":\"SENTINEL\"}", "there is no `input`"),
        (&text, &long, "longer than 1048576 bytes"),
        (&record, "{\"input\":\"SENTINEL\"}", "there is no `record`"),
        (&record, "{\"record\":{\"SENTINEL\":1}}", "a field that the schema does not"),
        (&record, "{\"record\":{\"flake_rate\":\"SENTINEL\"}}", "the value of `flake_rate`"),
        (&[RECORD_MODEL], "", "no --schema is given"),
        (&["models/secret.json", schema[0], schema[1]], "", "reads no records"),
        (&["models/secret.json", schema[0], "datasets/moderation"], "", "not one of records"),
    ] {
        let good = if args.len() > 1 { "" } else { "{\"input\":\"a\"}\n" };
        let err = tot_score(args, &format!("{good}{line}\n")).expect_err(why);
        assert!(err.contains(why) && !err.contains("SENTINEL"), "{why}: {err}");
        if !good.is_empty() && !line.is_empty() {
            assert!(err.contains("line 2"), "{err}");
        }
    }
}

/// Advice about `--schema` only where it helps: a missing file is just that.
#[test]
fn score_mentions_the_schema_only_when_the_model_does_not_read_text() {
    let err = tot_score(&["models/no-such-model.json"], "").expect_err("no such file");
    assert!(err.contains("no-such-model.json") && !err.contains("--schema"), "{err}");
}

/// A caller that allows only some kinds of model gets no answer from any other.
#[test]
fn score_refuses_a_model_of_another_kind() {
    const LINEAR: &str = "apps/tot/tests/models/secret-1.1.0.json";
    let line = "{\"input\":\"hunter2\"}\n";
    for kinds in [&["--kind", "linear"][..], &["--kind", "linear", "--kind", "trees"]] {
        let args = [&[LINEAR], kinds].concat();
        assert_eq!(tot_score(&args, line).expect("a linear model").len(), 1, "{kinds:?}");
    }
    let err = tot_score(&[LINEAR, "--kind", "trees"], line).expect_err("not trees");
    assert!(err.contains(LINEAR) && err.contains("is of kind linear, and only trees is allowed"), "{err}");
    let err = tot_score(&[LINEAR, "--kind", "language"], line).expect_err("no such kind");
    assert!(err.contains("invalid value 'language'"), "{err}");
}

/// Another program can keep it running: each line is answered before the next one is sent.
#[test]
fn score_answers_a_line_before_the_next() {
    use std::io::{BufRead as _, Write as _};
    let mut child = score_command(&["models/secret.json"]).spawn().expect("tot score");
    let mut stdin = child.stdin.take().expect("piped");
    let mut answers = std::io::BufReader::new(child.stdout.take().expect("piped")).lines();
    for id in ["first", "second"] {
        writeln!(stdin, "{{\"id\":\"{id}\",\"input\":\"hunter2\"}}").expect("sends");
        let answer: Value = serde_json::from_str(&answers.next().expect("an answer").expect("reads")).expect("json");
        assert_eq!(answer["input_id"], id);
    }
    drop(stdin);
    assert!(child.wait().expect("ends").success());
}

fn tot_holdout(args: &[&str]) -> std::process::Output {
    tot().current_dir(repo_root()).arg("holdout").args(args).output().expect("tot holdout")
}

/// Both kinds of model learn the older part and are right on the newest, beside the baseline; the
/// report is per slice too, and the same each time.
#[test]
fn holdout_compares_recipes_with_the_baseline_on_the_newest_examples() {
    let tmp = tot_testkit::Scratch::new("e2e-holdout");
    let dataset = eval_dataset(&tmp.join("timed"), &timed_lines());
    let (linear, trees) = ("models/recipes/secret.json", "models/recipes/secret-trees.json");
    let args = [&dataset, "--by", "time", "--recipe", linear, "--recipe", trees, "--slice", "kind", "--share", "0.25"];
    let out = tot_holdout(&args);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(said.contains("trained on the 45 older examples, scored on the 15 newest by \"time\""), "{said}");
    let all = said.split("\n\n").find(|part| part.starts_with("all: 15 held out")).expect("all");
    let first = |name: &str| all.lines().find(|l| l.ends_with(name)).and_then(|l| l.split_whitespace().next()).expect("a row");
    // The older 45 days hold 23 secrets, the newest 15 hold 7.
    assert_eq!([first("baseline"), first(linear), first(trees)], ["46.7%", "100.0%", "100.0%"], "{said}");
    assert!(said.contains("kind=\"a\": ") && said.contains("kind=\"b\": ") && said.contains("reliability"), "{said}");
    assert_eq!(out.stdout, tot_holdout(&args).stdout);
}

/// A dataset of one example a day, oldest first: its text, its `name` and whether it is a `secret`.
fn daily(dir: &std::path::Path, days: &[(&str, &str, bool)]) -> String {
    let line = |(day, (input, name, secret)): (usize, &(&str, &str, bool))| {
        let label = if *secret { "secret" } else { "not_secret" };
        let meta = serde_json::json!({"name": name, "time": format!("2026-{:02}-{:02}", day / 28 + 1, day % 28 + 1)});
        format!("{}\n", serde_json::json!({"id": format!("d{day}"), "input": input, "label": label, "meta": meta}))
    };
    eval_dataset(dir, &days.iter().enumerate().map(line).collect::<String>())
}

/// Nothing of the held-out part gets into the model: what tells the labels apart shows only there, so
/// an honest model answers as the baseline does. With `--agree` the same holds one part earlier.
#[test]
fn holdout_learns_nothing_from_what_it_holds_out() {
    let tmp = tot_testkit::Scratch::new("e2e-holdout-leaks");
    let blind = |i: usize| ("correct horse", "title", i.is_multiple_of(2));
    let telling = |i: usize| ("correct horse", if i.is_multiple_of(2) { "password" } else { "title" }, i.is_multiple_of(2));
    let recipe = "models/recipes/secret.json";
    let said = |days: &[(&str, &str, bool)], name: &str, more: &[&str]| {
        let dataset = daily(&tmp.join(name), days);
        let out = tot_holdout(&[&[&*dataset, "--by", "time", "--share", "0.5", "--recipe", recipe], more].concat());
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).into_owned()
    };
    let row = |said: &str, name: &str| -> Vec<String> {
        said.lines().find(|l| l.ends_with(name)).expect("a row").split_whitespace().map(str::to_owned).collect()
    };

    let days: Vec<_> = (0..40).map(blind).chain((0..40).map(telling)).collect();
    let held = said(&days, "held", &["--confidence", "0.5"]);
    assert_eq!(row(&held, recipe)[..4], ["50.0%", "+0.0", "0.0", "0.500"], "{held}");
    // Its probability is exactly the confidence asked for, which is enough.
    assert_eq!(row(&held, "baseline")[5..8], ["0.500", "100.0%", "50.0%"], "{held}");

    let days: Vec<_> = (0..40).map(blind).chain((0..120).map(telling)).collect();
    let nested = said(&days, "nested", &["--agree", "0.9"]);
    assert_eq!(row(&nested, recipe)[..1], ["100.0%"], "{nested}");
    assert_eq!(row(&nested, recipe)[5..7], ["none", "0.0%"], "{nested}");
    assert_eq!(row(&nested, "baseline")[5..7], ["none", "0.0%"], "{nested}");
}

/// `--agree` finds a confidence that still holds for the model trained again on more examples, whose
/// probabilities are not quite the same.
#[test]
fn holdout_chooses_a_confidence_that_holds() {
    let tmp = tot_testkit::Scratch::new("e2e-holdout-agree");
    // One label in 20 is wrong, and later one in 10: the same few probabilities, each a bit lower.
    let day = |i: usize| {
        (
            "correct horse",
            if i.is_multiple_of(2) { "password" } else { "title" },
            i.is_multiple_of(2) != (i % if i < 320 { 20 } else { 10 } == 3),
        )
    };
    let dataset = daily(&tmp.join("noisy"), &(0..336).map(day).collect::<Vec<_>>());
    let trees = "models/recipes/secret-trees.json";
    let out = tot_holdout(&[&dataset, "--by", "time", "--recipe", trees, "--agree", "0.8"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let said = String::from_utf8_lossy(&out.stdout);
    let row: Vec<&str> = said.lines().find(|l| l.ends_with(trees)).expect("a row").split_whitespace().collect();
    assert_eq!(row[5..7], ["0.000", "100.0%"], "{said}");
}

/// The whole report of a text model whose threshold is not 0, on texts it half knows, one it doesn't
/// know at all and one whose only word is in the held-out part alone.
#[test]
fn holdout_reports_a_text_model() {
    let tmp = tot_testkit::Scratch::new("e2e-holdout-text");
    let days = [
        ("free coins", "", true),
        ("free lunch", "", true),
        ("free coins now", "", true),
        ("build fails", "", false),
        ("build passes", "", false),
        ("free build", "", true),
        ("build plan", "", false),
        // Held out: `lion` is a word of these alone.
        ("free lion", "", true),
        ("build coins", "", false),
        ("lion", "", true),
        ("lion lion", "", false),
        ("build now", "", false),
        ("free", "", true),
    ];
    let dataset = daily(&tmp.join("texts"), &days);
    let recipe = tmp.join("recipe.json");
    let json = serde_json::json!({
        "format": 1, "features": "tot-text-features-v1", "positive": "secret", "linear": {"l2": 0.05},
        "text": {"max_terms": 1000, "min_texts": 1}, "margin_threshold": 0.8,
    });
    std::fs::write(&recipe, json.to_string()).expect("write recipe");
    let out = tot_holdout(&[
        &dataset,
        "--by",
        "time",
        "--share",
        "0.47",
        "--recipe",
        recipe.to_str().expect("utf-8 path"),
        "--confidence",
        "0.51",
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let said = String::from_utf8_lossy(&out.stdout);
    let report = said.split_once("\n\n").expect("a header").1.replace(recipe.to_str().expect("utf-8 path"), "RECIPE");
    assert_eq!(
        report,
        r#"all: 6 held out
   agrees       gain   noise     AUC   Brier  confident   covers  of those
    50.0%       +0.0     0.0   0.500   0.255      0.510   100.0%     50.0%  baseline
    83.3%      +33.3    65.3   0.833   0.197      0.510    50.0%    100.0%  RECIPE

reliability (p is the model's probability of "secret")
  RECIPE
    p 0.4 to 0.5  n     1  mean p 0.487  observed 0.000
    p 0.5 to 0.6  n     3  mean p 0.575  observed 0.333
    p 0.7 to 0.8  n     2  mean p 0.781  observed 1.000
"#
    );
}

/// The eval of decision models, on the made-up decisions: the model finds the planted rule, by more
/// than chance, and the owner-only kinds are reported apart.
#[test]
fn holdout_of_the_decisions_example_beats_the_baseline() {
    let recipe = "models/recipes/decision.example.json";
    let dataset = committed_dataset("datasets/decisions-example");
    let dataset = dataset.to_str().expect("utf-8 path");
    let out = tot_holdout(&[dataset, "--by", "time", "--recipe", recipe, "--slice", "owner_only", "--agree", "0.8"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let said = String::from_utf8_lossy(&out.stdout);
    let rows =
        |name: &str| -> Vec<Vec<&str>> { said.lines().filter(|l| l.ends_with(name)).map(|l| l.split_whitespace().collect()).collect() };
    let (base, model) = (rows("baseline"), rows(&format!("  {recipe}")));
    assert_eq!(base[0][..4], ["57.5%", "+0.0", "0.0", "0.500"], "{said}");
    assert_eq!(model[0][..8], ["78.8%", "+21.2", "14.5", "0.824", "0.166", "0.683", "57.5%", "82.6%"], "{said}");
    for slice in ["all: 80 held out", "owner_only=\"no\": 54 held out", "owner_only=\"yes\": 26 held out"] {
        assert!(said.contains(slice), "{said}");
    }
}

/// The recipes for a shell-command hook's questions, on the made-up ones: both find the planted rule,
/// which "always a false alarm" can't.
#[test]
fn holdout_of_the_shell_alert_example_finds_the_planted_rule() {
    let recipes = ["models/recipes/shell-alert.json", "models/recipes/shell-alert-trees.json"];
    let dataset = committed_dataset("datasets/shell-alert-example");
    let dataset = dataset.to_str().expect("utf-8 path");
    let out = tot_holdout(&[dataset, "--by", "time", "--recipe", recipes[0], "--recipe", recipes[1]]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let said = String::from_utf8_lossy(&out.stdout);
    let row = |name: &str| -> Vec<&str> {
        said.lines().find(|l| l.contains('%') && l.ends_with(name)).map(|l| l.split_whitespace().collect()).unwrap_or_default()
    };
    assert_eq!(row("baseline")[..4], ["78.3%", "+0.0", "0.0", "0.500"], "{said}");
    assert_eq!(row(recipes[0])[..5], ["80.0%", "+1.7", "4.6", "0.863", "0.120"], "{said}");
    assert_eq!(row(recipes[1])[..5], ["82.5%", "+4.2", "5.9", "0.880", "0.118"], "{said}");
}

/// No dataset in the repository is marked as real, read or not: `tot eval` refuses one only when it is
/// given one. The datasheet of the decisions names the id of what is there.
#[test]
fn every_committed_dataset_is_synthetic() {
    let mut found = 0;
    for entry in std::fs::read_dir(repo_root().join("datasets")).expect("read datasets/").flatten() {
        // `secret-real-text` holds only the list it is built from, elsewhere.
        let Ok(text) = std::fs::read_to_string(entry.path().join("manifest.json")) else {
            assert!(!entry.path().join("examples.jsonl").exists(), "{} has examples and no manifest", entry.path().display());
            continue;
        };
        let manifest: Value = serde_json::from_str(&text).expect("json");
        assert_eq!(manifest["provenance"]["synthetic"], true, "{}", entry.path().display());
        found += 1;
    }
    assert!(found >= 4, "{found} datasets");
    for name in ["decisions-example", "shell-alert-example"] {
        let manifest: Value = serde_json::from_str(&repo_file(&format!("datasets/{name}/manifest.json"))).expect("json");
        let id = manifest["examples"]["id"].as_str().expect("id");
        assert!(repo_file(&format!("datasets/{name}/DATASHEET.md")).contains(id), "{name}");
    }
}

#[test]
fn holdout_refuses_what_it_cannot_split_or_show() {
    let tmp = scratch_outside_work_trees("holdout-refuses");
    let timed = eval_dataset(&tmp.join("timed"), &timed_lines());
    let real = eval_dataset_marked(&tmp.join("real"), &real_lines(), false);
    let recipe = "models/recipes/secret.json";
    let other = tmp.join("other.json");
    std::fs::write(&other, repo_file(recipe).replace("\"positive\": \"secret\"", "\"positive\": \"not_secret\"")).expect("write recipe");
    let other = other.to_str().expect("utf-8 path");
    for (args, why) in [
        (&[&*timed, "--by", "when", "--recipe", recipe][..], "example \"d59\" has no \"when\" in its meta"),
        (&[&*timed, "--by", "time", "--recipe", recipe, "--share", "1"], "--share must be above 0 and below 1"),
        (&[&*timed, "--by", "time", "--recipe", recipe, "--agree", "90"], "--agree must be above 0 and at most 1"),
        (&[&*timed, "--by", "time", "--recipe", recipe, "--share", "0.99"], "examples labeled otherwise among the 1 older"),
        (&[&*timed, "--by", "time", "--recipe", recipe, "--slice", "kidn"], "no example has \"kidn\""),
        (&[&*timed, "--by", "kind", "--recipe", recipe, "--agree", "0.9"], "to choose a confidence"),
        (&[&*timed, "--by", "time", "--recipe", recipe, "--recipe", other], "don't all have the positive label"),
        (&[&*real, "--by", "source", "--recipe", recipe], "not marked synthetic"),
        (&[&*real, "--by", "source", "--recipe", recipe, "--allow-real", "--slice", "name"], "a context key's values"),
    ] {
        let out = tot_holdout(args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains(why), "{args:?}: {err}");
        assert_no_real_text(&out);
    }
}

// `tot plan`: which checks to run for a trust level and a budget (docs/policy.md). The committed
// example policy has one measured check and two placeholders; these are the example runs the docs show.

fn tot_plan(level: &str, budget: &str) -> std::process::Output {
    let policy = repo_root().join("models/policy.example.json");
    tot().arg("plan").arg(policy).args(["--level", level, "--budget-ns", budget]).output().expect("tot plan")
}

fn plan_lines(level: &str, budget: &str) -> Vec<String> {
    let out = tot_plan(level, budget);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).expect("utf-8").lines().map(str::to_owned).collect()
}

#[test]
fn plan_gives_a_stranger_every_check_and_a_maintainer_one() {
    let runs = |level: &str| -> Vec<String> {
        plan_lines(level, "1000000")
            .iter()
            .filter_map(|l| l.strip_prefix("run "))
            .map(|l| l.split(' ').next().unwrap_or_default().to_owned())
            .collect()
    };
    assert_eq!(runs("stranger"), ["secret", "moderation-placeholder", "trust-score-placeholder"]);
    assert_eq!(runs("vetted"), ["secret", "moderation-placeholder", "trust-score-placeholder"]);
    assert_eq!(runs("contributor"), ["secret", "moderation-placeholder"]);
    assert_eq!(runs("collaborator"), ["secret", "moderation-placeholder"]);
    assert_eq!(runs("maintainer"), ["secret"]);
    assert_eq!(runs("owner"), ["secret"]);
}

#[test]
fn plan_runs_the_required_checks_over_a_small_budget_and_says_so() {
    let lines = plan_lines("stranger", "50000");
    assert_eq!(lines[0], "level stranger, budget 50000 ns, 107284 ns spent");
    assert!(lines.contains(&"run secret (7284 ns): required at this level".to_owned()), "{lines:?}");
    assert!(lines.contains(&"run trust-score-placeholder (60000 ns): required at this level".to_owned()), "{lines:?}");
    assert!(lines.last().expect("a line").starts_with("over budget by 57284 ns"), "{lines:?}");
    // The advice is not a failure: nothing about the plan changes the exit status.
    assert!(tot_plan("stranger", "0").status.success());
}

#[test]
fn plan_refuses_an_unknown_level_and_a_bad_policy_without_a_panic() {
    let out = tot_plan("root", "1");
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("unknown level") && err.contains("stranger"), "{err}");
    assert!(!err.contains("panicked"), "{err}");

    let tmp = tot_testkit::Scratch::new("e2e-plan-bad");
    let bad = tmp.path().join("bad.json");
    std::fs::write(&bad, br#"{"version":1,"checks":[{"name":"a","cost_ns":1,"applies_through":"owner","promote":true}]}"#).expect("write");
    let out = tot().arg("plan").arg(&bad).args(["--level", "owner", "--budget-ns", "1"]).output().expect("tot plan");
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("not a policy") && !err.contains("panicked"), "{err}");
}

/// docs/policy.md shows the example runs; the block is exactly what the binary prints, both ways.
#[test]
fn the_policy_doc_shows_what_plan_prints() {
    let mut expected = Vec::new();
    for level in ["stranger", "vetted", "contributor", "collaborator", "maintainer", "owner"] {
        if !expected.is_empty() {
            expected.push(String::new());
        }
        expected.push(format!("$ tot plan models/policy.example.json --level {level} --budget-ns 50000"));
        expected.extend(plan_lines(level, "50000"));
    }
    let doc = repo_file("docs/policy.md");
    let block: Vec<String> = doc
        .split("```text\n$ tot plan ")
        .nth(1)
        .and_then(|rest| rest.split("\n```").next())
        .map(|b| format!("$ tot plan {b}").lines().map(str::to_owned).collect())
        .expect("docs/policy.md has the example block");
    assert_eq!(block, expected, "docs/policy.md example block differs from what `tot plan` prints");
}

const RECORD_MODEL: &str = "models/flaky-or-real.example.json";
const RECORD_DATASET: &str = "datasets/flaky-or-real-example";
/// The committed record dataset's id: a change to the canonical form of records or schemas moves it.
const RECORD_DATASET_ID: &str = "sha256:f28a1b321243136f3fc20d9f3056685417b630a3c977955044602808ce38cf5e";
const RECORD_MODEL_ID: &str = "sha256:c110f4a6b763e9af29ff509ceefc63617e555bde43e9b63bc40b8936aca13a57";

/// Records (#100) left the datasets of strings alone: the committed secret-vs-not dataset still
/// loads under the id it was published with, and its header has no schema.
#[test]
fn a_dataset_of_strings_keeps_its_published_id() {
    use tot_core::dataset::{Limits, header, load};
    let ds = load(
        &committed_dataset("datasets/secret-vs-not"),
        Some("sha256:2153a96a17568ce0d4918717114699c54b2be155044a43f75d08f23196d35896"),
        &Limits::default(),
    )
    .expect("loads under its published id");
    assert!(ds.manifest().schema.is_none());
    assert!(ds.examples().iter().all(|ex| ex.input.is_some() && ex.record.is_none()));
    assert!(!String::from_utf8(header(ds.manifest())).expect("utf-8").contains("schema"));
}

/// The committed dataset of records loads under its pinned id, carries its schema, and has a
/// missing value in every field that has no default.
#[test]
fn the_record_dataset_loads_under_its_pin() {
    use tot_core::dataset::{Limits, load};
    let ds = load(&committed_dataset(RECORD_DATASET), Some(RECORD_DATASET_ID), &Limits::default()).expect("loads under its pin");
    let schema = ds.manifest().schema.as_ref().expect("a schema");
    assert_eq!(schema.tag(), "tot-record:flaky_or_real/v1");
    assert_eq!(ds.manifest().labels, ["flake", "real"]);
    assert_eq!(ds.examples().len(), 24);
    assert!(ds.manifest().provenance.synthetic);
    for f in schema.fields() {
        let missing = ds.examples().iter().filter(|ex| ex.record.as_ref().is_some_and(|r| r.get(f.name()).is_none())).count();
        assert!(missing > 0, "field `{}` is never missing", f.name());
    }
    assert!(ds.examples().iter().any(|ex| ex.input.is_some()), "an input beside a record");
}

/// `tot eval` scores the committed record model on the committed record dataset.
#[test]
fn tot_eval_scores_a_record_model_on_records() {
    let out = tot_eval(&[RECORD_MODEL, &committed_dataset(RECORD_DATASET).to_string_lossy(), "--positive", "real"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).expect("utf-8");
    assert!(text.contains(&format!("model:      {RECORD_MODEL_ID}")), "{text}");
    assert!(text.contains(&format!("dataset:    {RECORD_DATASET_ID}")), "{text}");
    assert!(text.contains("all: 24 examples, 12 positive, 12 negative"), "{text}");
    assert!(text.contains("confusion:  TP 11  FP 2  TN 10  FN 1"), "{text}");
    // A string model is refused for records, and the record model for strings.
    let out = tot_eval(&["models/secret.json", &committed_dataset(RECORD_DATASET).to_string_lossy(), "--positive", "real"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("does not read the dataset's records (tot-record:flaky_or_real/v1)"), "{err}");
    let out = tot_eval(&[RECORD_MODEL, &committed_dataset("datasets/secret-vs-not").to_string_lossy(), "--positive", "secret"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("does not read tot's string features"), "{err}");
}

/// The issue's done-when: a model trained on schema v1 is refused for v2 records, with an error
/// that names the field that changed, by `tot eval` as by the library.
#[test]
fn a_record_model_of_v1_is_refused_for_v2_records_naming_the_field() {
    use tot_core::dataset::{Limits, Manifest, load, parse_examples_with, version_id};
    use tot_core::record::Schema;
    let ds = load(&committed_dataset(RECORD_DATASET), Some(RECORD_DATASET_ID), &Limits::default()).expect("loads");
    let v1 = ds.manifest().schema.clone().expect("schema");
    let v2_text = String::from_utf8(v1.canonical())
        .expect("utf-8")
        .replace(r#""version":1"#, r#""version":2"#)
        .replace(r#"["linux","macos","windows"]"#, r#"["linux","macos","windows","freebsd"]"#);
    let v2 = Schema::parse(&v2_text).expect("v2");

    let bytes = std::fs::read(repo_root().join(RECORD_MODEL)).expect("model");
    let id = tot_model::id_of(&bytes, &tot_model::Limits::default()).expect("checks");
    assert_eq!(id.as_str(), RECORD_MODEL_ID);
    let model = tot_model::load(&bytes, &id, &tot_model::Limits::default()).expect("loads");
    assert!(tot_model::record::fits(model.clone(), &v1).is_ok(), "the model fits the schema it was written for");
    let err = tot_model::record::fits(model, &v2).expect_err("v2 is another schema");
    assert_eq!(
        err.to_string(),
        "field `os` was changed: the model was trained on tot-record:flaky_or_real/v1, the records are tot-record:flaky_or_real/v2"
    );

    // The same dataset under v2, scored by `tot eval`.
    let tmp = tot_testkit::Scratch::new("e2e-record-v2");
    let (mut m, _) = ds.into_parts();
    m.schema = Some(v2);
    let lines = repo_file(&format!("{RECORD_DATASET}/examples.jsonl"));
    let examples = parse_examples_with(lines.as_bytes(), &m.labels, m.schema.as_ref(), &Limits::default()).expect("v1 records fit v2");
    m.examples.id = version_id(&m, &examples);
    let text = serde_json::to_string_pretty(&m).expect("manifest json");
    Manifest::parse(&text, &Limits::default()).expect("v2 manifest parses");
    std::fs::write(tmp.join("manifest.json"), text).expect("write manifest");
    std::fs::write(tmp.join("examples.jsonl"), lines).expect("write examples");
    let out = tot_eval(&[RECORD_MODEL, &tmp.path().to_string_lossy(), "--positive", "real"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("field `os` was changed"), "{err}");
}

/// `tot lanes` (#115) reads campaign directories and a branch map written here (synthetic, no real
/// record), names a malformed row by file and line without quoting it, and writes a dataset that
/// tot's reader loads.
#[test]
fn tot_lanes_writes_a_dataset_of_lane_outcomes() {
    let dir = tot_testkit::Scratch::new("e2e-lanes");
    let a = dir.join("acme__widgets");
    let b = dir.join("acme__gears");
    for d in [&a, &b] {
        std::fs::create_dir_all(d).expect("campaign dir");
    }
    std::fs::write(a.join("lanes.tsv"), "/w\twork/1\t1\tsrc/a.rs\tsonnet\tmerged\n/w\twork/2\t2\tdocs/b.md\topus\tmerged\nsecret-row\n")
        .expect("lanes");
    std::fs::write(a.join("reviews.tsv"), "2026-11-01T09:00:00Z\t11\tship\tabc1234\t-\n").expect("reviews");
    std::fs::write(b.join("lanes.tsv"), "/w\twork/3\t3\tsrc/c.rs\tlocal:sonnet\tabandoned\n").expect("lanes");
    std::fs::write(dir.join("prs.tsv"), "acme/widgets\twork/1\t11\tmerged\n").expect("prs");
    let out = dir.join("out");
    let run = |extra: &[&str]| {
        let mut args: Vec<std::ffi::OsString> = ["lanes", "--campaign"].map(Into::into).to_vec();
        args.extend([a.as_os_str().to_owned(), "--campaign".into(), b.as_os_str().to_owned(), "--prs".into(), dir.join("prs.tsv").into()]);
        args.extend(["--out".into(), out.as_os_str().to_owned()]);
        args.extend(extra.iter().map(Into::into));
        tot().args(args).output().expect("tot lanes")
    };
    let refused = run(&[]);
    let err = String::from_utf8_lossy(&refused.stderr);
    assert!(!refused.status.success() && err.contains("lanes.tsv:3: expected 6"), "{err}");
    assert!(!err.contains("secret-row") && !out.exists(), "nothing quoted, nothing written: {err}");
    let done = run(&["--skip-malformed"]);
    assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
    let text = String::from_utf8_lossy(&done.stdout);
    assert!(
        text.starts_with(
            "3 rows (1 merged_clean, 1 not_clean, 1 unknown written to unlabeled.jsonl, not in the dataset), 0 repeated branch rows left out, 1 malformed rows skipped"
        ),
        "{text}"
    );
    assert!(String::from_utf8_lossy(&done.stderr).contains("skipped "), "the skipped row is named");
    let limits = tot_core::dataset::Limits { require_synthetic: false, ..tot_core::dataset::Limits::default() };
    let ds = tot_core::dataset::load(&out, None, &limits).expect("loads");
    assert_eq!(ds.manifest().schema.as_ref().map(tot_core::record::Schema::tag).as_deref(), Some("tot-record:lane_outcome/v1"));
    assert!(!ds.manifest().provenance.synthetic);
    // `tot eval` counts every label but the positive one as negative: no unknown lane is in what it reads.
    assert_eq!(ds.manifest().labels, ["merged_clean", "not_clean"]);
    assert_eq!(ds.examples().len(), 2);
    assert_eq!(std::fs::read_to_string(out.join("unlabeled.jsonl")).expect("the unknown rows").lines().count(), 1);
}

/// The text model in docs/model-format.md#text-models is a real one: it loads, fits the text
/// features, scores a text by its terms and names them, and refuses what it cannot read
/// (docs/features.md#text).
#[test]
fn the_documented_text_model_loads_and_scores_by_its_terms() {
    use tot_model::Model as _;
    let doc = repo_file("docs/model-format.md");
    let section = &doc[doc.find("## Text models").expect("a Text models section")..];
    let start = section.find("```json\n").expect("an example") + "```json\n".len();
    let json = &section[start..start + section[start..].find("```").expect("closed")];
    let limits = tot_model::Limits::default();
    let pin = tot_model::id_of(json.as_bytes(), &limits).expect("the example is a valid model");
    let model = tot_model::text::fits(tot_model::load(json.as_bytes(), &pin, &limits).expect("loads")).expect("fits");
    let d = model.decide(b"FREE free stuff").expect("scores");
    assert!(d.positive(), "{}", d.margin());
    let names: Vec<&str> = d.drivers(2).iter().map(|dr| model.model().feature_name(dr.feature() as usize).expect("named")).collect();
    assert_eq!(names, ["w:free", "c:fre"]);
    assert!(matches!(model.decide(b"hello"), Err(tot_model::EvalError::NoKnownTerms)));
    assert!(matches!(model.decide(b"free \xff"), Err(tot_model::EvalError::NotUtf8 { valid_up_to: 5 })));
}
