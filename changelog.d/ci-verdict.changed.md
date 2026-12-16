- CI planning, Kani, the required-check workflow audit and the explain-red issue now use ci-verdict
  0.4.3 (`plan`, `kani`, `explain`, `explain-issue`, `workflows`) from `ci-verdict.toml`, and
  `scripts/prepush.sh` asks its pinned binary for the CI Rust check. `scripts/ci/changes.sh`,
  `scripts/ci/explain-red*.sh` and `ci/paths.txt` are removed; `crates/tot-classify` reads the
  same config with ci-verdict as a library.
