# Verification

Which checker to aim at which kind of bug, and where it runs so that it costs no runner slot.
Formal tools pay for themselves in a Rust workspace only when they are aimed narrowly: one design,
one lock-free protocol, one piece of arithmetic on untrusted input. Aimed at a whole crate, they
either don't finish or need a proof project nobody maintains.

## The ladder

| Tool | Aim it at | Example here | Pull requests | Nightly |
| --- | --- | --- | --- | --- |
| Unit, property and model tests (tear) | every parser, codec and state machine | `props`/`model` modules ([development.md](development.md#property-and-model-tests)) | every Rust change, fixed seed | up to 50,000 cases a test, random seed ([how many](development.md#how-many-cases)) |
| Fuzzing (`cargo fuzz`) | parsers of network input | `fuzz/` ([fuzzing.md](fuzzing.md)) | 30 s per target, when a fuzzed parser changes | 10 min per target <!-- strip:fuzz --> |
| TLA+ (`tlala check`) | a design with several actors and crash exits, before its code | [`ModelSwap.tla`](verification/ModelSwap.tla): proposed model load/swap | safety config, when a spec changes | every config, liveness included |
| Lean 4 | two invariants on the current decision path | [`Decision.lean`](verification/Decision.lean): a decision carries a non-empty explanation; the verdict is `margin >= threshold` | `tlala prove` in `ci.yml` `static` (`scripts/verify.sh lean`) | — |
| loom | a lock-free protocol's atomic steps, in one dependency-free module | `tot_core::quota`: a request budget | when that module changes | every loom test |

Climb only as far as the bug needs. Tests and fuzzing cover what can be run; a TLA+ spec covers a design
that has no code yet; Lean covers the small invariants on the decision path that are stated over an
idealized model; loom covers interleavings no test run will hit; Kani covers every value of a
few bytes where a test samples some.

### Measured elsewhere

The table that set this placement comes from a spike in another project, kaeawc/simee (#2792,
#2793 and a comment on #2285), on 2026-12-08, on an Apple M3 Max. These are that project's
results, not this repository's (their timings are in those issues):

| Tool | Target | Result |
| --- | --- | --- |
| TLA+ (TLC 1.8.0) | a lease/lock/release design, before its code existed | 2 design gaps found, 1 rule shown load-bearing |
| loom 0.7 | a shared-memory seqlock, its exact orderings | passes; both removed-fence regressions caught |
| Kani 0.68 | a targeted harness on a header decoder's arithmetic | a real u64 overflow found |
| Kani | a whole-decoder harness (32 symbolic bytes, `String` errors, `format!`) | did not finish |

Time the examples here and put the result in [benchmarks.md](benchmarks.md).

## Placement

No check gets a per-PR job of its own. Each is a step inside a job that already runs, gated on the
paths it checks (`ci-verdict plan` and `ci-verdict kani` decide `rust`, `tla`, `lean`, `loom` and the
Kani crates), and the slow configurations run in the nightly `Properties` workflow's `formal` job:

| Check | Step in | Runs on a PR when | Pushes to main | Nightly (`properties.yml`) |
| --- | --- | --- | --- | --- |
| `tlala check`, `<Spec>.cfg` | `ci.yml` `static` | `docs/verification/`, `scripts/verify.sh`, the scripts that fetch it, `ci.yml` or the tool pins change | yes | every `*.cfg` |
| `tlala prove`, `*.lean` | `ci.yml` `static` | a proof, `scripts/verify.sh`, the scripts that fetch Lean and tlala, `ci.yml` or the tool pins change | yes | no |
| loom | `ci.yml` `cross` | a file with `cfg(loom)` tests, its crate's manifest, the lockfile, `scripts/verify.sh` or `ci.yml` changes | yes | yes |
| Kani | `ci.yml` `lint` | never | a source file of a crate with `cfg(kani)` harnesses changes: that crate's harnesses | every harness |

The same commands run locally. A missing tool prints what was skipped (CI passes `--require`),
but for `tla`, which downloads the pinned tlala and fails without it:

```bash
scripts/verify.sh tla                # tlala on each <Spec>.cfg (fetches the pinned tlala)
scripts/verify.sh tla-all            # every config, liveness included
scripts/verify.sh loom               # each crate's loom_tests, under --cfg loom
scripts/verify.sh kani [crate...]    # Kani harnesses (default: every crate with one)
scripts/verify.sh lean               # tlala prove on docs/verification/*.lean (needs `lean` on PATH)
git diff --name-only --no-renames origin/main... | "$(scripts/ci/pinned-binary.sh tinkworks/ci-verdict)" plan --paths -   # which checks it touches
```

There is no pre-push hook in this repository yet; run the line for what you changed.

## Properties checked

The tear property tests (`props` modules, fixed seed on PRs, up to 50,000 random-seed cases a test
nightly), by area:

| Area | Properties |
| --- | --- |
| Model (`tot_model::props`, `features::props`) | generated models load, round-trip through the canonical form and explain their margin; decisions are deterministic; an `f32` model reads inputs rounded to `f32`; random and mutated bytes never panic the loader; canonical numbers read back exactly; on arbitrary bytes and assembled pieces every feature is finite and non-negative, ratios and shares at most 1, the same bits twice, a `Candidate` agreeing with `extract`, and bytes past the caps changing only `len_truncated` and `utf8_valid` |
| Report (`tot_model::metrics::props`) | finite rows report deterministically and in any row order; confusion counts, ratios, calibration bins and costs keep their identities exactly; each slice column partitions the rows; non-finite margins, thresholds and costs, negative costs and duplicate slices are refused; a report file round-trips through its JSON and matches itself |
| Dataset (`tot_core::dataset::props`) | arbitrary bytes and assembled JSON lines never panic either parser; parsed examples keep unique non-empty ids, known labels and the configured bounds; the canonical form re-parses to the same examples under the same version id; the id is deterministic and covers the header, the inputs and the meta |
| Paginator, retry (`tot_core`) | a cursor round-trips and garbage never panics; walking the pages visits every item once; the base delay is total over its input range and capped |
| Attestations (`tot_attest`) | any change to the tree moves the key and order does not; a statement round-trips and a changed byte never reads back the same |
| CI classification (`tot_classify`) | a path set needs Rust iff any of its paths does; trace parsing never panics and keeps only repository paths; the reads scan never panics and stays inside the repository |

## TLA+: designs before code

A design with several actors that can crash, retry or time out has interleavings no test run
covers. Write a small spec of the design before the code, let `tlala check` search every interleaving of a
small model in seconds, and settle the design while it is still cheap to change.

[`docs/verification/ModelSwap.tla`](verification/ModelSwap.tla) is a design spec, not a model of
shipped code: tot loads one model per command today and has no live swap. It writes down the
proposed runtime state machine — each model version has a slot that moves `absent -> loading ->
loaded` (or back to `absent` on a failed load), only a `loaded` slot can be published as the
active model, and a decision reads only the complete active model — so the implementation has a
checked design to follow. The specs sit under `docs/` because they are design documents: a spec
change runs tlala and none of the Rust jobs.

| Config | Checks | Runs |
| --- | --- | --- |
| [`ModelSwap.cfg`](verification/ModelSwap.cfg) | the published model is loaded, never loading or failed; every decision read a loaded active model (or none); a new model can load and publish while the old one keeps serving | PRs |

Conventions: `<Spec>.cfg` is the safety config PRs run and stays at seconds; `<Spec>.<name>.cfg`
runs nightly. Bound an unbounded model with a `CONSTRAINT`, and leave deadlock checking on so a
stuck state is flagged. Check that a property has teeth: drop the guard it protects and watch it
fail.

[tlala](https://github.com/tinkworks/tlala) is pinned (`ci/tools.txt`, checksums in `ci/tools.sha256`). It is
one binary and needs no Java. It took TLC's place on 2026-12-29, after both gave the same verdict and number of
distinct states on `ModelSwap.cfg` (99).

## Lean: decision invariants

[`docs/verification/Decision.lean`](verification/Decision.lean) states the two properties of the
current decision path that must never break, over a small model of `tot_model`'s `Decision`:
a decision always has an explanation (the type requires a mandatory `Explanation` with a
non-empty `terms` list), and the verdict compares the raw margin with the threshold as stated
(`positive` is `margin >= threshold`; theorems give both directions). It is checked with
`scripts/verify.sh lean`, which runs `tlala prove`: unlike plain `lean`, it fails on `sorry`, on
an axiom beyond Lean's own three and on a proof `leanchecker` rejects. CI runs it with the Lean that
`scripts/ci/pinned-lean.sh` pins, when a proof or what checks it changes; TLA+ covers the proposed model-swap design and Lean covers these current decision
invariants. The exact `f64` arithmetic is pinned by `tot-model`'s golden and `bit_exact` tests.

## loom: lock-free protocols

Code that shares state through atomics, not a lock or a channel, is correct only under every
interleaving and every reordering the memory model allows. loom runs a test under each of them.

The pattern avoids a workspace-wide shim:

- The protocol's few atomic steps live in one module with no other dependencies, in a crate with
  few dependencies. `tot_core::quota` holds a request budget: a stop flag and a ticket counter
  that hands out exactly the configured number of tickets across all workers.
- The module takes its atomics from `loom` under `cfg(all(loom, test))` and from `std` otherwise.
  loom is a `[target.'cfg(loom)'.dev-dependencies]` entry, so ordinary builds never compile it.
- Its tests sit in a `loom_tests` module under `#[cfg(all(test, loom))]`.
  `RUSTFLAGS="--cfg loom"` changes every unit's flags, so it rebuilds the whole dependency tree of
  the crate under test (`scripts/verify.sh loom` uses `target/loom`, so the main build is kept):
  in `tot-core` that is serde, base64 and loom's own tree.

`quota`'s loom tests check that workers share exactly the budget and that a stop racing them never
overspends. `a_check_then_act_quota_is_caught` runs loom on the broken version, a load and a store
in place of `fetch_add`, and expects the failure: proof that the model would catch that regression.

`cargo deny` does not see loom's dependencies: `cfg(loom)` is no target's cfg, so the policy's
target list prunes them. Its Windows-only subtree (`generator`) would bring a second `windows-link`;
loom only ever runs on Linux here.

## Kani: arithmetic on untrusted input

Sizes, offsets and values from the network, files or the CLI go through checked math
(AGENTS.md). Kani proves, for every value of the bytes under test, that the math neither overflows
nor refuses valid input. The harness rule: build a valid input, or call the small function that
does the arithmetic, and make only the fields under test symbolic. Never push a whole symbolic
buffer through a parser and its UTF-8 checks, allocations and `format!` paths: it does not finish.
Here, a harness with just two symbolic bytes inside a four-byte host, run through
`percent_decode`, did not finish here: the solver ran out of memory.


`cfg(kani)` and `cfg(loom)` are declared in the workspace's `unexpected_cfgs` check, so clippy
stays clean.

Install Kani at the pinned version; `cargo kani setup` downloads its own nightly toolchain and
solver bundle:

```bash
cargo install --locked "kani-verifier@$(scripts/ci/tools.sh version kani-verifier)" && cargo kani setup
```

## Not worth it here

- **Lean 4**: a separate proof project, in another language, that nobody maintains beside the code.
- **Verus, Creusot, Prusti**: each needs its own toolchain or accepts only a subset of Rust, and
  Prusti has gone stale.
- **Miri where the `unsafe` is FFI or mmap**: it can't execute foreign calls. Miri stays on the
  boundary crates whose `unsafe` it can run ([unsafe-boundaries.md](unsafe-boundaries.md)).
