# Development

The everyday commands are in the [README](../README.md#develop) and
[AGENTS.md](../AGENTS.md#build--validate). This page covers setups beyond one checkout.

## Working in several worktrees

People and coding agents often work several branches at once, one git worktree each. Every
worktree builds into its own `target/`, so disk use and cold builds grow with the number of
worktrees, and parallel `cargo` runs compete for the same cores.

### What one worktree costs

In a fresh worktree each step adds to the last: `cargo c`, then `cargo t` (test binaries built),
then `cargo build --release -p tot`, and the root `target/` (much of it `incremental/`) grows
with each. Measure the sizes and put them in [benchmarks.md](benchmarks.md).

The `dev` profile already keeps this down: `debug = "line-tables-only"` for our crates and no
debuginfo for dependencies (`Cargo.toml`, `[profile.dev]`). Keep those settings when you tune the
profile; full debuginfo would grow every worktree.

### Recommended setup

1. **One worktree per branch, one `target/` per worktree.** Create them with
   `make worktree NAME=<branch>`. It branches from `origin/main` (set `BASE` to change that), puts
   the worktree under `../tot.worktrees/` (set `TOT_WORKTREES` to change that), and prints
   the hints below that apply to your machine.
2. **Share registry dependencies with sccache.** `make tools`, then
   `export RUSTC_WRAPPER=sccache`. A new worktree then gets most dependencies from the cache
   instead of compiling them. sccache keys on absolute paths and can't cache incremental units, so
   it does not help our own crates; dependencies are most of a cold build anyway. (How much it
   saves is [not yet measured](benchmarks.md#not-yet-measured).)
3. **Reuse a finished worktree instead of creating one.** When a branch is merged,
   `make worktree NAME=<next-branch> REUSE=<finished>` checks the next branch out from `origin/main`
   in the same directory. Its warm `target/` stays, so the next build is incremental instead of
   cold. The worktree keeps its old directory name; it is not moved (see "Baked paths" below).
4. **Run few whole-workspace gates at once.** Each `make ci` or `cargo t` uses every core. Several
   at once overload the host and make test timeouts fire. Serialize them, for example with
   `flock /tmp/tot-gates.lock make ci`, or set `CARGO_BUILD_JOBS` lower in each worktree.
5. **Prune what grows.** `incremental/` is the largest part that a later build can do without:
   `rm -rf target/*/incremental` in a worktree you are not actively editing. On long-lived
   worktrees, `cargo sweep --time 7` (`cargo binstall cargo-sweep`) removes artifacts unused for a
   week, and `cargo clean -p <crate>` drops one crate's.
6. **macOS: keep Spotlight out of build output.** Spotlight indexes every file a build writes. Add
   the worktree directory to System Settings › Spotlight › Search Privacy before running many
   worktrees.

### What not to do

- **No shared `CARGO_TARGET_DIR` across worktrees.** Cargo locks the whole target directory, so
  parallel builds wait on each other. Workspace crates from two worktrees get the same metadata
  hash and overwrite each other. `cargo clean` in one worktree wipes them all.
- **Don't hard-link one `target/` into another.** Cargo rewrites some files in place, so a build
  in one worktree changes the other's.
- **Seeding a new `target/` from another worktree's** (copying or cloning it) only saves work for
  units cargo still considers fresh, and those carry the paths of the checkout that built them;
  see below.

### Baked paths

A binary that captures a path at compile time, with `env!("CARGO_MANIFEST_DIR")`, `file!()` or an
`OUT_DIR` path, keeps pointing at the checkout that built it. When a `target/` is reused in another
directory, a test or tool that cargo considers fresh then reads the other checkout's files: it can
pass on files your branch changed, and CI, which builds from scratch, disagrees.

So code that reads repository files resolves the path at run time:
`std::env::var_os("CARGO_MANIFEST_DIR")`, which cargo and nextest set for test processes and
`cargo run`, and cargo sets for build scripts. The `baked-manifest-dir` rule in `repo-rules.toml`
(CI's `static` job) fails on any `env!("CARGO_MANIFEST_DIR")`. If you do move a worktree, run
`cargo clean -p <crate>` for any crate whose build output still records a path.

## MSRV

The workspace is built and tested with the Rust in `rust-toolchain.toml`. It promises an older one, `rust-version` in
`Cargo.toml`: 1.99, because Rune pins 1.99.1 and an app on Rune must be able to use these crates. Use nothing newer.

- `clippy.toml`'s `msrv` is the same version, so clippy reports a newer part of the standard library.
- CI's `cross` job compiles the workspace with that one as its last step, and `tot-core` and `tot-model` alone too.
- The `msrv` rule in `repo-rules.toml`, which CI's `static` job checks, compares these with `rust-version`.

Resolver 3 picks dependency versions compatible with `rust-version`, so a wrong value silently changes resolution.
Dependabot proposes a newer toolchain; `MODULE.bazel` and `ci/Dockerfile` then move by hand in the same pull request (two
more rules compare them). The promise moves by hand, in all its places together, when Rune moves.

## Lints

`[workspace.lints]` in `Cargo.toml` is the baseline: clippy `pedantic` at warn, with the noisy
lints allowed by name, and `allow_attributes_without_reason` denied. Silence a lint at the site
with `#[expect(lint, reason = "...")]`, which also warns once the suppression is no longer needed.
`clippy.toml` holds thresholds and `disallowed-methods`: `std::thread::sleep`, `tokio::time::sleep` and
`Command::new` need a reasoned `expect`, because fixed sleeps and per-call spawns are where latency
hides without showing up in a CPU profile. Wait on the event, pace timed loops against deadlines
(`next = start + i * period`), and keep one long-lived child rather than spawning per call.
`Instant::now` and `SystemTime::now` need one too: read an injected `Clock`, so a test can move the time.

A template update brings `clippy.toml`, but not the code in `apps/` and `crates/`. When it bans a method,
`cargo lint` names your calls: change each to what the message says, or give it an `expect` with a reason.
Rustdoc lints deny broken and private intra-doc links; CI builds the docs with `-D warnings`.

## Tests on a loaded host

Unit tests use the fake `Clock` and `Sleeper` and never wait. Tests that need real threads,
processes or sockets run on shared CI runners and on laptops building several worktrees, so:

- Assert on absolute wall time only when timing is the feature.
- Wait on the event or the resource (a line logged, bytes received, a port accepting, CPU used),
  with a wall-clock cap only as the timeout.
- Bound durations relative to each other, not to a constant.
- When a timing test fails only under load, first ask whether the code assumes prompt scheduling.
  It is often a real bug (work scheduled from a fixed offset bunches up after a late wake-up), and
  loosening the bound would hide it.

`make stress` (`scripts/stress.sh`) runs the suite under a CPU and fork burner, so load-only
failures show up on purpose (docs/timing-tests.md). CI does not retry a failed test; should a
retry ever be configured, `scripts/ci/flaky.sh` lists every test that passed only on retry as a
warning on the PR and in the job summary. A heavy test joins a nextest test group (`.config/nextest.toml`)
with a reason; a slow test gets an override with a reason, never a global timeout bump.

### Which test runner

Use `cargo t` (nextest) in the inner loop as well as in CI. On this suite it is the faster runner,
quiet or loaded, when measured on the template's 4-CPU VM against `cargo test --workspace`. libtest spends less CPU (no process per test), but it runs one
binary after another, so each binary's few multi-second socket and process tests wait in line.
nextest at 2× cores threads was faster still, since many tests wait on sockets
and child processes; `--test-threads 8` is yours to pass, not a default, until other hosts are
measured.

A workspace of hundreds of sub-millisecond tests can turn this around, since there the process per
test dominates. Time both runners on your own suite before switching, and put the result in
[benchmarks.md](benchmarks.md).

`cargo test` stays the tool for what needs one process: `make props`, the first pass of
`make stress`, and the scheduled `properties` and `i686` workflows. Two things to know when you
read its results:

- **A test that fails under `cargo test` and passes under nextest** usually shares process-wide
  state with another test in its binary: a `static`, an environment variable, the current
  directory. nextest's process per test hides that, and pull requests run only nextest, so the
  first sign is often a scheduled libtest run after the merge. Treat it as a bug in the test or
  the code, not as a flake.
- **A SLOW report on a loaded host** is often process start and scheduling, not the test. Re-run
  the test alone (`cargo nextest run -E 'test(=<name>)'`) before adding a timeout override or a
  test group.


## Property and model tests

Code whose correctness is a rule over every input, or over every sequence of actions, gets a
[tear](https://github.com/anomalyco/tear) test (`tear-pbt`, a dev-dependency) next to its unit
tests, in a `props` (properties) or `model` (action sequences) module:

- **Properties**: parsers and codecs round-trip and never panic on garbage
  (`tot-core` `paginator`, `dataset`), a computation is total over its whole input range
  (`retry`), a report's identities hold in any row order (`tot-model` `metrics`). The full list is in
  [verification.md](verification.md#properties-checked).
- **Model tests**: a generated sequence of actions and fake-clock jumps against the real type,
  checking after every step only the facts the type exposes, never a shadow re-implementation
  (`circuitbreaker`, `ratelimit`). Bias the action generator toward edges: bursts, cancels
  mid-flight, exact boundaries, huge clock jumps, values past configured maxima. Use `.cover()` so
  a test fails if the generator never reaches the case it exists for.

Time comes only from `tot_core::clock::Fake`; no real sleeps. A failure prints the shrunk
counterexample and a replay line:

```bash
PBT_REPLAY=tpbt2_... cargo test -p tot-core circuitbreaker::tests::model
```

PR CI runs them at a fixed seed (`PBT_SEED` in `ci.yml`) and tear's default of 100 cases a test, so
a pull request draws the same cases every time. The nightly `Properties` workflow and `make props`
run `scripts/ci/props.sh`: a random seed, printed first and again with the command that repeats a
failure (`PBT_SEED=... PBT_MAX_RUNS=... scripts/ci/props.sh`; the same seed and budget draw the same
cases), and up to 50,000 cases a test (the workflow's "Runs per property"). A bug they find gets a
named minimal regression test beside the fix (see `a_cancelled_probe_frees_the_slot`). Local
failures are saved in `.tear-failures/` (ignored by git) and replayed first on the next run.

### How many cases

Where the nightly run's time goes, and what the cases buy, is measured in
[benchmarks.md](benchmarks.md#property-and-model-tests); the numbers are not repeated here.

- **Build the tests with the engine optimized.** The `props` profile (Cargo.toml) is `ci` with
  `tear-pbt`, `tear-pbt-core` and `serde_json` at `opt-level = 3`. It made the test that draws 4 KB
  of random bytes a case 2.7 times faster (P7, P8) and the cold compile 11 s slower (P5, P6). The
  other tests spend their time in our own code, which stays unoptimized: a case of C2 costs
  about the same before and after (135 s over 50,000 cases, 21 s over 10,000).
- **Cap the tests whose cases cost.** `ci/props-runs.txt` gives a test at most N cases; the rest run
  the whole budget. A test that costs about a millisecond a case or more runs 2,000 to 20,000, at
  least ten times the cases any deliberate bug needed to be found in it; a cheap test runs the whole
  budget, because it costs seconds. The tests run together, one run for each cap and one for the rest.
- **Time a new property before it merges.** Without a row it runs 50,000 cases: one text
  property that read 16 KB a case kept the nightly past its 30-minute limit, which cancels it, until
  it got a cheaper generator and a row (C7). `PBT_MAX_RUNS=1000` and the test's name give the cost of a case.
- **Make the generator cheap first.** Spend a case on what the property is about: fill a text up to
  a cap with characters that give no term, draw the values that are slow to print rarely (C1, C7).
- **Choose a number from bugs, not from a feeling.** `ci/props-bugs.txt` lists deliberate bugs, a
  one-line change in code a property covers, and `scripts/ci/props-bugs.sh cases` finds how many
  cases each takes (`nightly` checks the capped run still finds it). The bug never stays in the
  code. A new property that costs a millisecond a case gets a bug and a row in both files; to lower a
  cap, show the cases the bugs take, as the rows of the benchmarks section do.
- **`.cover()` needs cases.** A coverage check cannot decide on a few cases: a test that uses it
  runs a few hundred before it can pass or fail, so never cap one below 1,000.
- **A property sees only what it asserts.** A bug that breaks no stated rule needs a unit test,
  not more cases.
- **A property sees only what it generates.** The trace parser's passed 10,000 cases with a bug it
  was written to find (D17), because random parts almost never made a line that records a read. Start
  some cases inside the interesting shape, and `.cover()` it.

A model over real sockets (a `sockets` module) costs tens of milliseconds a case: name it with
`sockets` and give it a row of 1,000 in `ci/props-runs.txt`. (The nightly workflow once had a step
for it that matched no test, so it ran none; a row naming no test now fails the run, and CI's `test`
job before that: `scripts/ci/props.sh --check`.)

Each test binary runs after the one before it, not all at once under nextest: the whole run keeps four
CPUs busy (P9), so the CPU time is the limit and not the longest test.

Past what a test can reach, [verification.md](verification.md) places the formal checks: TLA+
for a design with crash exits, loom for a lock-free protocol, Kani for arithmetic on untrusted
input.

## AGENTS.md

Every coding agent reads AGENTS.md on every turn (CLAUDE.md includes it), so each byte costs
tokens all session, and its long multi-item lines were the most conflicted file in parallel work.
It keeps a fixed skeleton, in order: Working rules, Layout, Benchmarks and public docs, CI, Build &
validate, Unsafe boundaries, Map. The e2e test `agents_md_keeps_its_sections_and_size_budget`
holds the rules to 9,000 bytes and the Map to 3,000 (one line per crate). A rule that needs more
than a few lines links to a doc here instead; the budget doesn't rise.

## Which crate gates the build

As a workspace grows, one shared crate tends to absorb everything. Its compile then sits on every
build's critical path, and any edit to it rebuilds every dependent. Look before splitting
anything: the crate that gates the build is often not the one you'd guess.

### Measuring

```bash
cargo clean -p <each workspace crate> --profile ci   # what CI's cache restores: deps built, ours not
cargo test --no-run --locked --profile ci --workspace --timings
```

Open `target/cargo-timings/cargo-timing.html`. In the unit graph, find units that **start late
and end last**: everything after them waits. Also find units that **many others wait on**: in the
table, a unit whose end time is the start time of several others. `UNIT_DATA` in the same file has
each unit's start and duration if you'd rather script it.

To compare a change, use the method from #31:

- a fresh `CARGO_TARGET_DIR` per variant;
- a warm-up run before timing incremental builds;
- variants alternated, with medians of at least 3 runs;
- the host's load recorded.

Put the result in [benchmarks.md](benchmarks.md).

### What it shows here

- **Cold:** `ring`'s build script and its dependencies bound the build, and no workspace crate
  starts before they finish.
- **Warm:** with dependencies cached, as in CI, the build closes with the `tot` app's three large
  targets: the bin, its unit tests and `e2e`, in parallel. `tot-core` takes under a second.

So today the bottleneck is the app crate, not `tot-core`.

### Keeping `tot-core` splittable

`tot-core` stays cheap to split only while its top-level modules form a DAG. If `a` names
`crate::b` and `b` names `crate::a`, neither can move to its own crate until the cycle is broken,
and a cycle held together by a few shared types grows quickly. The unit test
`module_graph::top_level_modules_have_no_cycles` in `crates/tot-core/src/lib.rs` fails when one
forms. It reads any `crate::name` or `super::name` text (and each item of a `crate::{...}` group),
comments included, so a stale path in a comment counts too. It misses a module used only through a
re-export in `lib.rs`. To break a cycle, move the shared types it needs into a small leaf module
(later a leaf crate), so both sides depend on that instead of on each other.

To split a large crate:

1. Find the cycles (strongly connected components) and break them.
2. Move shared types to a leaf.
3. Split the rest into crates that can build in parallel.

## Cloud agents and fresh VMs

A fresh VM, container or cloud agent starts with no Rust toolchain. `scripts/cloud-env-setup.sh`
installs everything a session needs, and the versions match CI's:

- the system libraries: a C compiler for ring, `git` and `curl`;
- the toolchain from `rust-toolchain.toml`;
- every tool in `ci/tools.txt`, the file CI's install steps read:
  - nextest, deny, llvm-cov, typos, zizmor and the rest, through `cargo binstall`;
  - shellcheck and cargo-binstall itself, as release tarballs checked against
    `ci/tools.sha256`;
  - actionlint, the same way, through the script CI uses (`scripts/ci/actionlint.sh`).

It then warms the caches with `cargo fetch`, `cargo check --all-targets` and
`cargo nextest run --no-run`, so the first `cargo c` and `cargo t` don't start cold.

```bash
scripts/cloud-env-setup.sh            # everything, then warm the caches
scripts/cloud-env-setup.sh --plan     # what it would install, at which versions
scripts/cloud-env-setup.sh --no-warm  # tools only
```

It's safe to re-run: a tool already at its pinned version is skipped. A step that fails, such as
an unreachable host, prints a warning, and the rest still run. The summary names what failed,
and the script exits 0 so that a setup hook still boots; `--strict` exits 1 instead.

- **Cloud agents.** Paste `scripts/cloud-env-setup.sh` into the environment's setup script. It
  runs from the checkout's root. You can also build a VM snapshot after one run, so later
  sessions start warm.
- **Codespaces and VS Code.** `.devcontainer/devcontainer.json` runs the same script on create.
- **Bumping a tool.** Change its line in `ci/tools.txt`. For a tool the script downloads as a
  tarball (cargo-binstall, shellcheck), also add the new tarball's SHA-256 to
  `ci/tools.sha256`, for both x86_64 and aarch64; actionlint needs all four platforms. Bun's release publishes its sums in
  `SHASUMS256.txt`. `scripts/ci/repo-rules.sh origin/main` (CI's `static` job) fails when a hash
  is missing, or when the workflows' `BUN_VERSION` differs from `ci/tools.txt`.

## Small VMs: low-disk mode

A small VM or cloud agent (4 vCPU, 4 GiB of RAM, 10 GB of disk) can run out of disk or memory
under the default `dev` profile: incremental output is over a third of what a test build leaves
in `target/`, and every parallel rustc or linker takes its own
memory. Low-disk mode builds without incremental output or debuginfo, runs fewer jobs, and checks
free disk before a build starts. In a 4 GiB, 4 CPU, 10 GB box, `scripts/check.sh` passes from a
fresh clone with no manual cleanup.

Switch it on with `TOT_LOW_DISK=1`. Without the variable, `scripts/ci/ci-setup.sh host --prefix TOT_` (the
pinned ci-setup binary, `ci/tools.txt`) switches it on by
itself when the disk holding `target/` has less than 20 GB free (`TOT_LOW_DISK_FREE_GB`) or the
host has less than 8 GB of RAM (`TOT_LOW_DISK_RAM_GB`); `TOT_LOW_DISK=0` keeps it off. In a
container, RAM is its cgroup's memory limit when that is lower than the host's. In the mode:

- `CARGO_INCREMENTAL=0` and `CARGO_PROFILE_DEV_DEBUG=0`: no `incremental/` and no debuginfo;
- `CARGO_BUILD_JOBS`: one job per 1.5 GiB of RAM, at most the CPU count (2 on a 4 GiB VM); a
  value you set wins;
- before building, `target/*/incremental` and the output of other target triples (what
  `scripts/cross-clippy.sh` leaves) are deleted; other directories, such as `cargo llvm-cov`'s
  `target/llvm-cov-target`, are kept;
- a preflight fails with "N GB free, need M" before a build instead of an ENOSPC mid-link. It
  needs 3 GB in the mode and 6 GB otherwise; set `TOT_MIN_FREE_GB` to change that.

```bash
scripts/check.sh                       # fmt check, clippy, deny, tests, in the mode when it applies
scripts/check.sh --no-test             # without the tests
scripts/ci/ci-setup.sh host --prefix TOT_ status      # whether the mode is on, and why
eval "$(scripts/ci/ci-setup.sh host --prefix TOT_ env)" # the mode's variables in this shell, for plain cargo
scripts/ci/ci-setup.sh host --prefix TOT_ preflight [GB] # just the free-disk check
scripts/ci/ci-setup.sh host --prefix TOT_ prune       # just the pruning
```

`scripts/cloud-env-setup.sh` switches the mode on for the VM it sets up when it applies: it
exports `TOT_LOW_DISK=1` from `~/.profile` and `~/.bashrc`, and writes the settings to
`$CARGO_HOME/config.toml`, so a plain `cargo t` in a later session gets them too (it leaves a
config file it didn't write alone and prints the lines to add). Incremental builds are what make
an edit-rebuild loop fast, so on a machine with room, leave the mode off.
