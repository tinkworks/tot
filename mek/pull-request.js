// What mek (tinkworks/mek) checks on a pull request to tinkworks/tot, beside .github/workflows/ci.yml.
// Shadow only: mek posts these checks and nothing requires them; ci.yml's checks stay the required ones.
//
// For a branch in this repository, mek runs this file as the pull request leaves it, so a change to it
// is tried by its own pull request; for a fork's, as it is on the target branch. Either way it judges the
// files as they would be after the merge. A function that needs a machine runs on one of mek's, with mek's tools and no network. A call to a
// function mek doesn't have refuses the whole run, so call only what mek's docs/design.md ("What a
// pipeline can call") says is built.
//
// Only in ci.yml, because of what it runs on or signs:
// - `cross`: the loom tests. Its macOS and Windows lints run here too, with mek's tools.
// - `bit-exact`: the same bits on x86 and ARM, so it needs a machine of each.
// - `attest`: the signed statement on the pull request's head commit, against the base's allowlist.
//
// Only in ci.yml until mek builds the function:
// - `cargo deny`: `dependencyPolicy()`.
// - `cargo shear`: `unusedDependencies()`.
// - `scripts/check-unsafe.sh`: `checkUnsafe()`.
// - TLC on docs/verification/ModelSwap.tla: `verify({ check: "tla" })`.
// - the `semver` job: `publicApi()`.
// - what merging would release: `release({ changelog })`.
//
// `plan`'s config is ci-verdict.toml's `nothing` and `[check.rust]` `paths`, copied.
// scripts/ci/mek-pipeline.test.sh fails when they differ, and when `floor` or a test's name below is out
// of date.
const { rust } = await plan({
  // As in ci-verdict.toml: a changed file that no pattern covers fails the plan.
  strict: true,
  nothing: [
    "**/*.md",
    "*.md",
    ".bazel*",
    ".claude/**",
    ".editorconfig",
    ".githooks/**",
    ".github/CODEOWNERS",
    ".github/ISSUE_TEMPLATE/**",
    ".github/dependabot.yml",
    ".github/home-repository",
    ".github/labels.tsv",
    ".github/pull_request_template.md",
    ".github/workflows/**",
    ".shellcheckrc",
    "LICENSE*",
    "Makefile",
    "_typos.toml",
    "bacon.toml",
    "bazel/**",
    "changelog.d/**",
    "ci/Dockerfile",
    "ci/props-bugs.txt",
    "ci/vm/**",
    "docs/**",
    "fuzz/**",
    "lychee.toml",
    "mek/**",
    "repo-rules.toml",
    "scripts/**",
  ],
  check: {
    rust: {
      paths: [
        "**/Cargo.toml",
        "*.rs",
        ".cargo/**",
        ".config/nextest.toml",
        ".dockerignore",
        ".gitattributes",
        ".github/actions/**",
        ".github/workflows/ci.yml",
        ".github/workflows/release.yml",
        ".gitignore",
        ".template.toml",
        "AGENTS.md",
        "BUILD.bazel",
        "CONTRIBUTING.md",
        "Cargo.lock",
        "Cargo.toml",
        "MODULE.bazel",
        "README.md",
        "apps/**",
        "bench/**",
        "ci/attest-signers.txt",
        "ci/props-runs.txt",
        "ci/runtime-reads.txt",
        "ci/tools.sha256",
        "ci/tools.txt",
        "clippy.toml",
        "crates/**",
        "datasets/**",
        "deny.toml",
        "docs/benchmarks.md",
        "docs/model-format.md",
        "docs/policy.md",
        "docs/recipes/secret.md",
        "models/**",
        "rust-toolchain.toml",
        "rustfmt.toml",
        "scripts/ci/actionlint.sh",
        "scripts/ci/ci-setup.sh",
        "scripts/ci/flaky.sh",
        "scripts/ci/heldout.sh",
        "scripts/ci/pinned-binary.sh",
        "scripts/ci/props.sh",
        "scripts/ci/secret-speed.sh",
        "scripts/ci/stale-base.py",
        "scripts/ci/together.sh",
        "scripts/ci/tools.sh",
        "scripts/ci/vm-tools.sh",
        "scripts/cloud-env-setup.sh",
        "scripts/cross-clippy.sh",
        "scripts/leak-check.sh",
        "scripts/release/**",
        "scripts/stub-cc.sh",
        "scripts/verify.sh",
        "tools/**",
      ],
    },
  },
});

// mek builds from a tarball with no `.git`, so the tests that read `git ls-files` can't pass there.
// ci.yml runs them.
const readsGit = [
  "test(=license_is_one_choice_everywhere)",
  "test(=rules::tests::every_loom_file_is_covered_by_the_loom_check)",
  "test(=tests::commands_run_and_bad_ones_print_usage)",
  "test(=tests::every_tracked_path_has_a_rule)",
  "test(=tests::no_read_in_this_repository_can_be_skipped)",
  "test(=tests::rust_jobs_scripts_are_rust)",
  "test(=tests::trace_reports_a_logs_findings)",
];
const filter = `not (${readsGit.join(" | ")})`;

await Promise.all([
  // `static`, for every change as in ci.yml. Compiles nothing.
  repoRules(),
  lockRules({ when: rust }),
  format(),
  textLint(),
  // Not `shfmt`, which ci.yml doesn't run, nor `zizmor`: ci.yml fails from medium up, and mek has no
  // such option.
  shellLint({ tools: ["shellcheck", "actionlint"] }),
  shellTest({ paths: ["scripts/*.test.sh", "scripts/*/*.test.sh"] }),

  // `lint`, and `cross`'s two lints.
  clippy({
    when: rust,
    sets: [
      { name: "linux", profile: "ci" },
      // ring's build script compiles C, which mek has no compiler for on this target. A check never
      // links, so `true` stands in, as scripts/stub-cc.sh does for scripts/cross-clippy.sh.
      {
        name: "mac",
        profile: "ci",
        target: "aarch64-apple-darwin",
        features: "all",
        env: { CC_aarch64_apple_darwin: "true", AR_aarch64_apple_darwin: "true" },
      },
      { name: "windows", profile: "ci", target: "x86_64-pc-windows-msvc", features: "all" },
    ],
  }),
  // `lint`'s `cargo doc`: broken intra-doc links fail.
  docs({ when: rust, profile: "ci" }),
  // `test`, and `eval`: `tot gate` on the committed models is a test
  // (gate_passes_the_committed_models in apps/tot/tests/e2e.rs).
  test({ when: rust, profile: "ci", env: { PBT_FAILURE_DIR: "none", PBT_SEED: "20261212" }, filter }),
  // `coverage`, which ci.yml runs only after the merge. `floor` is the Makefile's COVERAGE_FLOOR.
  // No `profile`: mek's report looks for the binaries of the default one only.
  coverage({ when: rust, floor: 79, filter }),
]);
