# tot

This or that: small, fast decision models in Rust that classify, score, detect and choose among given
options. They never write free text.

## Status

The eval harness (`tot eval`, `tot gate`), the dataset format, the string features and the first
model and dataset (`models/secret.json`, `datasets/secret-vs-not`) work. The repository was the
[rust-build](https://github.com/tinkworks/rust-build) template, cut down to the model and eval
parts. The plan is in the milestones and issues of this repository.

## What it is

tot is a runtime and an eval harness for small decision models. A model takes an input and answers
a question with a label or a score: is this a secret, is this spam, is this request low quality.
It runs on the CPU in Rust, with no Python at runtime. Training may use other tools until a Rust
trainer covers it.

Every decision can be explained: the features it saw, the score, and the threshold it was compared
to. A decision made with retrieval will also show the past decisions it used and their similarity.

tot never writes free text as an answer and never acts. A small open language model may read the
input, and only picks among given options or scores them
([decision 0002](docs/decisions/0002-language-models.md)). None is built yet: every model tot has is
linear or trees, and gives the same answer everywhere. A caller that wants no language model
[names the kinds it allows](docs/model-format.md#asking-for-a-kind), and tot refuses any other.

tot is the home of small decision models. Per the owner's decision in
[#33](https://github.com/tinkworks/tot/issues/33), tot owns the secret-vs-not dataset and the small
decision models trained on it: it ships each as a model file with its recipe (data, features,
training settings) and its eval report. The first is the secret-or-not classifier, trained on made-up
secrets and on harmless strings, made up and from public repositories. Models for other uses are not
covered by that decision; the [decision models](docs/decision-models.md) are covered by decision 0002.

erk uses the secret classifier: it loads the model file through tot's library and runs it, and does
not retrain it. Host scanners call `tot_model::classify` ([docs/classifier-api.md](docs/classifier-api.md), runnable example `apps/tot/examples/classify.rs`). erk keeps its own end-to-end evals. Who sets thresholds is open
([#13](https://github.com/tinkworks/tot/issues/13)).

## Where it sits

tot is one of the tinkworks projects around [mek](https://github.com/tinkworks/mek).

- **erk** (secrets scrubber) loads tot's secret classifier to tell a secret from a harmless
  string.
- **mek** (source host and issue tracker) uses tot to moderate requests and issues from strangers,
  to score trust, and to spot spam and low-quality AI-written content.
- **waaagh** (agent operator) may use it too.

## Policy

The code and the training method are open. For the hosted mek, the anti-abuse weights and
thresholds stay private and are released after a delay. Off-the-shelf models come first, until
tot's own are ready.

## Usage

`tot --help` lists the commands; `tot <command> --help` gives the flags.

### Commands

| Command | |
| --- | --- |
| `tot eval <model> <dataset> --positive <label>` | score a dataset with a string, text or record model and report precision, recall, ROC and PR curves, calibration and cost, per `--slice`; `--save` keeps the report next to the model, `--accept` records it as the baseline, `--min-recall` and `--max-fp-rate` fail below a target ([docs/evals.md](docs/evals.md)) |
| `tot gate [dir]` | the eval regression gate: re-evaluate every model with a baseline and fail when a metric is worse than its baseline by more than its tolerance, or the threshold or dataset changed without a new baseline ([docs/evals.md](docs/evals.md#the-regression-gate)) |
| `tot lanes --campaign <dir> --out <dir>` | a dataset of lane outcomes from orchestrate's lane and review records, made locally: one record per lane, labeled whether a lane on the cheaper model merged with no fix-first round ([docs/datasets.md](docs/datasets.md#lane-records)) |
| `tot plan <policy> --level <level> --budget-ns <n>` | which checks to run for a trust level and a cost budget, with the reason for each; required checks are never skipped and an overrun is said ([docs/policy.md](docs/policy.md)) |
| `tot runs [<a> <b>] --run-log <file>` | the runs that `tot train` and `tot eval` recorded with `--run-log`, as a Markdown table, or what differs between two of them ([docs/runs.md](docs/runs.md)) |
| `tot score <model> [inputs]` | a model's decision on each input with the reasons for it, one JSON object per line in and out, for programs in any language ([docs/explanations.md](docs/explanations.md#tot-score)) |
| `tot train <recipe> <dataset> --out <file>` | train a linear model over string, text or record features, or a tree model over string or record features, by a recipe file; the same recipe and dataset give the same model on every platform ([docs/training.md](docs/training.md)) |
| `tot holdout <dataset> --by <column> --recipe <recipe>` | train by recipes on the older examples of a dataset and compare their answers on the newest, with a baseline ([docs/evals.md](docs/evals.md#the-time-split)) |

## Develop

```bash
cargo c && cargo lint && cargo t
```

[docs/benchmarks.md](docs/benchmarks.md) holds tot's measurements: the runtime comparison ([R1](docs/benchmarks.md#runtimes-for-small-decision-models)) and the first shipped model ([S1](docs/benchmarks.md#the-secret-classifier), [S2](docs/benchmarks.md#the-secret-classifier), [S3](docs/benchmarks.md#the-secret-classifier)).

## Releases

Prebuilt `tot` archives are published to [GitHub Releases](https://github.com/tinkworks/tot/releases)
for Linux (x86_64 and aarch64, gnu and musl), macOS (x86_64 and aarch64) and Windows (x86_64),
with `SHA256SUMS`, CycloneDX SBOMs, and provenance/SBOM attestations. A multi-arch image is
published to `ghcr.io/tinkworks/tot`, and the Homebrew formula is pushed to
`tinkworks/homebrew-tap` (`brew install tinkworks/tap/tot`) when the tap token is configured. No
crate opts in to crates.io publishing yet; the release workflow's `crates` job is a no-op until
one does (see "crates.io (opt-in)" below).

A release is a reviewed PR. Each user-visible change lands with its own fragment in
[`changelog.d/`](changelog.d/README.md) (the `Changelog` check asks for one); then:

```bash
make release VERSION=0.2.0        # scripts/release/release.sh: opens the "Release v0.2.0" PR
```

`release.sh` refuses a dirty tree, an existing tag or a branch that is already on origin. It
branches `release/v0.2.0` from `origin/main`, sets the workspace version and internal pins,
refreshes the lockfiles without upgrading anything, folds the fragments and any `[Unreleased]`
entries into `## [0.2.0] - date` of [CHANGELOG.md](CHANGELOG.md) (deleting the fragments), and
opens the PR with that section as its body. Merging it publishes the new version when the
version rose, after `.github/workflows/release.yml` builds, smoke-tests and attests every target.

- **Dry run:** the release PR (`release/*`), a PR touching the release machinery, and
  `workflow_dispatch` run the full build, package, checksum and image smoke pipeline without
  publishing. Merge the release PR once the dry run passes.
- **Manual tag path:** `scripts/release/bump.sh X.Y.Z --push` commits the version bump and tag and
  pushes both, or push a `vX.Y.Z` tag at a commit whose version matches. A tag push is a release.
- **First release from 0.1.0:** the initial version is already `0.1.0`, so its release PR only
  folds the changelog and the version does not rise. Run the dry run with
  `gh workflow run release.yml --ref release/v0.1.0`, merge the PR, then push the `v0.1.0` tag at
  the merge commit (`git tag -a v0.1.0 <sha> -m "tot v0.1.0" && git push origin v0.1.0`). Later
  releases raise the version and trigger from the PR and merge themselves.
- **One-time setup:** `scripts/release/setup-github.sh` creates the `release` and `crates-io`
  environments, deployable only from `main` and tags `v*`. Add the secret
  `HOMEBREW_TAP_TOKEN` (a fine-grained PAT with Contents: read/write on
  `tinkworks/homebrew-tap`) to the `release` environment, or set the repository variable
  `HOMEBREW_TAP=false` to skip the tap. After the first publish, make the GHCR package public.
- **crates.io (opt-in):** every crate inherits `publish = false`; deleting a crate's
  `publish.workspace = true` line opts it in. Then add a trusted publisher for the crate
  (`tinkworks/tot`, workflow `release.yml`, environment `crates-io`), create the environment, and
  publish its first version once with a token (`scripts/release/first-publish.sh`); later releases
  package and publish through OIDC with no stored token.

## License

Licensed under the [Functional Source License, Version 1.1, ALv2 Future License](LICENSE-FSL.md)
(FSL-1.1-ALv2): the source is available, you may use it for anything except a competing service, and
each version becomes Apache-2.0 two years after its release. Unless you explicitly state otherwise,
any contribution intentionally submitted for inclusion in this project by you is licensed the same
way.
