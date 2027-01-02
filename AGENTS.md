# tot

This or that: small, fast decision models in Rust that classify, score, detect and choose among given
options. They never write free text.

Small decision models: datasets, model files, recipes, evals. It owns the secret-vs-not
dataset and models erk uses (#33). Thresholds: open (#13). First model ships; more open.

Never break:

- Never writes free text as an answer; never acts. A small open language model may read the input,
  and only picks among given options or scores them (`docs/decisions/0002-language-models.md`).
- A caller can name the model kinds it allows, and tot refuses any other.
- Every decision is explainable: features, score, threshold; with retrieval, also the past decisions
  used and their similarity.
- CPU inference and the daily path in Rust, no Python. Training may use other tools until a Rust
  trainer exists.
- Same input, same answer: everywhere for linear and tree models; for embeddings and language models
  on one machine and build, and the eval reports the differences between CPUs.
- Hosted mek's anti-abuse weights and thresholds never enter this repo.
- Evals are versioned and gate CI. Parsers never panic on bad input and are fuzzed.
- No secret or real user data in datasets, tests or logs.

Next:

- The moderation and trust models (milestones 4 and 5), trust evals and erk's use of the classifier (#12) are open.
- `bazel` job needs the owner's grotz secrets; repo settings are not set.

## Working rules

- Work on a branch and open a pull request: it squash-merges once the `ci` check is green and
  the review has no blocking finding. Never push to `main`.
- New dependencies go in root `[workspace.dependencies]` with `default-features = false` and only
  the features used; crates reference them with `{ workspace = true }`. Never add a crate that
  pulls `aws-lc-rs`/`aws-lc-sys` — TLS stays on `ring` (`cargo tree -i aws-lc-rs` must fail).
- One version of every crate (`deny.toml`, CI `static` job). If a bump would duplicate a crate
  another dependency uses, match its version, bump both together, and add a Dependabot `ignore`.
  A `skip` in `deny.toml` only for duplicates we can't control, with a reason.
- User-visible changes add a fragment, `changelog.d/<slug>.<kind>.md` (kinds and format in
  `changelog.d/README.md`); never edit `CHANGELOG.md` directly. The `Changelog` check fails a PR
  that changes shipped code without one, unless labeled `no-changelog`. `make release
  VERSION=X.Y.Z` folds them in and opens the release PR; merging it publishes.
- Time goes through `tot_core::clock::Clock`, sleeps in retry through `Sleeper`: tests use fakes,
  never real waits. Clippy checks it (`clippy.toml`).
- Tests that need real threads, sockets or processes follow `docs/timing-tests.md`: wait on the
  event (`tot_core::wait::until`) with wall time only as a generous cap, never assert absolute
  wall time unless timing is the feature. A failure only under load: first ask whether the code
  assumes prompt scheduling. Retries stay off; `make stress` reproduces load flakes.
- Keep integration tests in `apps/tot/tests/e2e.rs` (one binary). Prefer unit tests in-module.
- Parsers, codecs and state machines get tear property or model tests (`props`/`model` modules,
  fake clock only); a bug they find gets a named regression test (docs/development.md).
  TLA+, loom, Kani: docs/verification.md.
- Doctests are disabled.
- Tests leave nothing behind and read nothing from the host. Files go in an
  `tot_testkit::Scratch` (removed on drop, on panic too; `Scratch::short` for Unix sockets), never
  a hand-made temp dir (clippy disallows `std::env::temp_dir`) or a trailing `remove_dir_all`.
  A stand-in script ends in `exec`; a child that may start its own uses
  `tot_testkit::spawn_group` (group killed on drop). CI runs tests under `scripts/leak-check.sh`,
  which fails on a leftover `tot-test-*` dir or process.
- Platform code: gate the glue, never the logic. Logic builds on every host so Linux CI tests
  it; only thin FFI/OS glue sits behind `cfg`, with a stub elsewhere that returns a typed
  `Unavailable` error. A platform-only crate gates itself with
  `#![cfg(target_os = "…")]`; callers depend on it under `[target.'cfg(…)'.dependencies]`. Run
  `scripts/cross-clippy.sh <target>` when you touch `cfg`-gated code.
- Sizes from outside (network, files, CLI) use checked math (`usize` is 32 bits on some
  targets): a module that parses them sets `#![deny(clippy::arithmetic_side_effects)]` and
  uses `checked_*`/`try_from`; the `i686` workflow tests on 32 bits.
- Line coverage has a floor (`COVERAGE_FLOOR`, `make coverage`): raise it, never lower it.
- No `unsafe` outside the boundary crates ("Unsafe boundaries" below); the workspace forbids it.

## Layout

Parallel PRs conflict on shared append points and long lines, not on code. Shape files so two
changes touch different lines:

- One item per line, sorted where order doesn't matter (dependency lists, `mod` lines, enum
  variants, table rows). Don't grow a line that lists many items; give each its own line.
- No length-typed arrays (`[T; N]`) for registries: adding an entry shouldn't edit the length.
- A new entry goes in its own file where the tool allows it: changelog fragments in
  `changelog.d/`, a subcommand in `apps/tot/src/cmd/`.
- Tables that mirror code are checked against it: the README's command table
  (e2e `readme_command_table_matches_the_cli`).
- `merge=union` (`.gitattributes`) only for files of independent bullets whose order doesn't
  matter (`docs/benchmarks-pending.md`); never for anything with structure.

## Benchmarks and public docs

- `docs/benchmarks.md` is the one source of numbers. Each row: our value, the comparison tool's
  value where one exists, the date, the machine and the command that reproduces it. The README
  and other docs only quote rows from it, linking the row id.
- Compare like with like: same host, same day, both cold or both warm, median of at least 3
  runs. Name the tool (`hyperfine`, `bench/secret/run.py`, a script). A number from a shared or
  CI machine is labeled so.
- A change that moves a published number updates its row in the same PR. A performance PR with no
  row adds one, or says why the win isn't user-visible.
- Never publish an estimate or a number from memory: an unmeasured claim is a bullet in
  `docs/benchmarks-pending.md` until it is.
- Lead with what a user feels and link to the mechanism; state limits plainly.
- `cargo t` checks that every measured row has a date, a machine and a command, and that the
  README's row links resolve.

## CI

PRs get fast, change-scoped feedback; main is checked after the merge, with coalesced runs.
Require only the `ci` job. Main red: read the run summary's merge range, then bisect with
`scripts/ci/dispatch.sh ci <job> <sha>` and fix forward (docs/ci.md).
For one test, `one-unit test <crate>::<target> <test> --range <green>..<red>` finds the commit here.

## Build & validate

```bash
cargo c                      # check --all-targets
cargo t                      # nextest run (or: cargo test)
make coverage                # line coverage; fails below the floor
make stress                  # tests under a CPU/fork burner, oversubscribed (ARGS="-p crate")
cargo lint                   # clippy --all-targets -D warnings
cargo fmt --all
cargo deny check             # dependency policy (cargo binstall cargo-deny)
scripts/cross-clippy.sh x86_64-pc-windows-msvc   # lint another target's cfg arms (also aarch64-apple-darwin)
scripts/check-unsafe.sh      # unsafe only in listed boundary crates, with SAFETY lints
scripts/ci/repo-rules.sh origin/main   # repo-rules.toml
```

The workspace is built with the Rust in `rust-toolchain.toml` and promises an older one, `rust-version`. CI compiles it with
that one too (`cargo +1.99.1 check`): use nothing newer.

After any change: `cargo c && cargo lint && cargo t`. Before pushing: `scripts/prepush.sh`.

When few crates changed, a quicker check (`cargo install one-unit --version 0.3.7 --locked`):
`one-unit affected origin/main --ignore docs --ignore CHANGELOG.md --ignore changelog.d`.
It lints the changed crates and their users but tests only the changed ones, and tests read some of
`docs/`: `cargo t` still decides. Exit 125 is "can't tell", never "passed".

## Unsafe boundaries

The only crates allowed to use `unsafe` are the `allow` entries of the rule `unsafe` in
`repo-rules.toml`. Each must set the boundary lints (`// SAFETY:` on every block) and run its tests
under Miri. `scripts/check-unsafe.sh` checks the list and the lints.
Keep them thin: logic stays in safe crates. None yet; to add one, follow `docs/unsafe-boundaries.md`.

## Map

- `crates/tot-core` — building blocks (clock, retry, stats, wait, quota), `dataset`: the dataset format, loader, version id and property tests; `record`: typed record schemas.
- `crates/tot-model` — model format (docs/model-format.md), evaluator and `Model` trait (docs/explanations.md), `metrics`/`gate` (docs/evals.md), `features` and `record` (docs/features.md), `classify` (docs/classifier-api.md), `text` (TF-IDF text features, docs/features.md#text), `decision_log`, `policy` (trust level and budget to checks, docs/policy.md), `math`.
- `crates/tot-attest` — pre-push attestations: tree key, signed statement, signer allowlist, verify; the `tot-attest` binary (docs/attest.md).
- `crates/tot-testkit` — test support (dev-dependency only): `Scratch` directories removed on drop.
- `crates/tot-classify` — CI change classifier (rules in `ci-verdict.toml`), per-job inputs, and the audit of files tests read (`ci/runtime-reads.txt`).
- `tools/export` — offline Python exporter from XGBoost to the model format, and its parity golden (docs/exporters.md); never needed at run time.
- `tools/train`, `datasets/`, `models/` — training recipe (docs/recipes/secret.md; `tot train`: docs/training.md), synthetic datasets, and gated models.
- `apps/tot` — CLI (`eval`, `gate`); `examples/extract_features.rs` feeds recipes the exact features.
- `tools/datasets` — offline generators for committed datasets, and the builder of the real-text set that is never committed (`gen_secret_real_text.py`, its datasheet in `datasets/secret-real-text/`).
- `scripts/prepush.sh` — the pre-push gate: CI's commands for what changed (hook: `make hooks`).
- `fuzz/` — cargo-fuzz targets for the parsers: own workspace, pinned nightly (docs/fuzzing.md).
