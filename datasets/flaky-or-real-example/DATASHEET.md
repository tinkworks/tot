# flaky-or-real-example

An example of a [dataset of records](../../docs/datasets.md#records): 24 records of red tests, each
labeled `flake` (a rerun or history says the test fails by chance) or `real` (the change broke it).

- **Version:** 1.0.0, id `sha256:f28a1b321243136f3fc20d9f3056685417b630a3c977955044602808ce38cf5e`.
- **Schema:** `tot-record:flaky_or_real/v1` (in `manifest.json`): `rerun_passed`, `flake_rate`,
  `duration_ratio`, `touches_module`, `os`, `change_size`, `changed`.
- **Source:** hand-written for tot's docs and tests. No CI history, repository or person is behind
  any record; the paths are made up.
- **Use:** a fixture. 24 records are too few to train or measure a model;
  `models/flaky-or-real.example.json` is written by hand against it, and the end-to-end tests pin
  what `tot eval` reports for the pair.
- **Missing values:** every field is missing in at least one record, so the defaults and the trees'
  `missing` branches are exercised.
- **License:** CC0-1.0.
