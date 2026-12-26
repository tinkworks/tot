# Fuzzing

The parsers and the string, record and text feature extractors have coverage-guided fuzz targets (`cargo fuzz`, libFuzzer)
in `fuzz/`. A panic in one is a denial of service, and a fuzzer finds the inputs that hand-written
and property tests miss.

| Target          | Code                                            | Checks beyond "no panic"                         |
|-----------------|-------------------------------------------------|--------------------------------------------------|
| `cursor_decode` | `tot_core::paginator::decode`                    | a decoded cursor re-encodes to the same value    |
| `string_features` | `tot_model::features::extract`, on bytes cut into a value and four context fields, each up to twice its cap (inputs up to 20 KiB) | one finite, non-negative value per name, the same bits twice, and the same from a `Candidate` |
| `text_features` | `tot_model::text::terms_of` in every version, then `fits` and `TextModel::extract` and `decide` with a model whose vocabulary is the input's first 64 terms (inputs up to 20 KiB, past the 16 KiB limit) | an input is read or refused as not UTF-8, never anything else; every term it makes fits in a vocabulary; the vector is finite, non-negative, of norm 1, the same bits twice |
| `dataset_parse` | `tot_core::dataset::parse_examples`, `Manifest::parse` | parsed examples round-trip through the canonical form with the same version id |
| `record_parse` | `tot_core::dataset::parse_examples_with` under a fixed record schema, `Schema::parse`, then `tot_model::record::extract` | parsed records round-trip through the canonical form with the same version id, and give one value per feature name, finite or NaN; a parsed schema's canonical form parses to the same schema |
| `record_fits` | `Manifest::parse` and `dataset::verify` with a schema built from the input, `tot_model::record::fits` with a model of that schema, of an edit of it or with a name or meta value replaced, then `extract`, `margin` and `decide` | `fits` accepts a model exactly when its names, tag and field digests are the schema's and, if it is linear, every field has a default; a refusal names a field of one side; records built for the schema verify, and `margin` and `decide` agree |
| `model_parse` | `tot_model::id_of` + `load`, then `LoadedModel::margin` on a zero input | a file loads under the pin `id_of` computes from it, and scores finitely and deterministically |
| `policy_parse` | `tot_model::policy::Policy::parse`, then `plan` at every level | a parsed policy plans every level at budgets 0 and `u64::MAX` with a line for every check and none of the required ones skipped, and writes back to an equal policy |
| `report_parse` | `tot_model::metrics::file::ReportFile::parse` | a parsed file's JSON parses back to the same file |

`fuzz/` is its own workspace with its own `Cargo.lock`, on the nightly pinned in
`fuzz/rust-toolchain.toml`; the main workspace and its CI never build it.

## Running

```bash
cargo install cargo-fuzz --locked --version "$(scripts/ci/tools.sh version cargo-fuzz)"
cd fuzz
cargo fuzz run dataset_parse -- -max_total_time=60
```

The first run installs the pinned nightly. A crash writes `fuzz/artifacts/<target>/crash-*` and
prints the panic; replay it with `cargo fuzz run <target> fuzz/artifacts/<target>/crash-…`.

The `Fuzz` workflow runs each target for 10 minutes every night on main, from the corpus the last
run left (cached), and opens an issue per failing target with the input in base64 and the replay
command. A PR that changes `fuzz/` or a fuzzed parser runs each target for 30 seconds. Run it by hand with another
duration from the Actions tab (`seconds`).

## A crash

1. Replay it, find the cause, fix it.
2. Add the input as a named regression test in the crate (not only in the corpus): the test runs in
   every CI, the corpus only in the nightly fuzz job.
3. Add a changelog fragment for the fix if users could hit it.

## Adding a target

1. `fuzz/fuzz_targets/<name>.rs`: `fuzz_target!(|input: &str| { … })` (or `&[u8]` for binary
   formats). Call the parser, then assert what must hold for any input that parses (a round trip,
   a bound), not only that it returned.
2. A `[[bin]]` entry in `fuzz/Cargo.toml` and the target in `.github/workflows/fuzz.yml`'s matrix.
3. A row in the table above.

A parser that is pure and cheap is a good target. One that needs a socket or a runtime is better
served by a property test against a fake (`props`/`model` modules, docs/development.md).
