# Datasets

A dataset is labeled examples with provenance and a version. The format and the loader are
`tot_core::dataset` (`crates/tot-core/src/dataset.rs`); this page is the specification.

## Decisions

| Question | Decision | Why |
| --- | --- | --- |
| On-disk format | A directory: `manifest.json` plus one JSON Lines file of examples | Text, diffable, streamable, no schema tooling. Manifest and data are separate so provenance can be read without the data. |
| Version identity | `sha256:<hex>` over a domain tag, the manifest's **canonical header** and the examples' **canonical form**, stored in the manifest | Same dataset, same id on every machine, whatever the whitespace or key order of the files. A pin covers the labels and provenance as well as the examples. The `version` string is only a label (but it is hashed, so it can't be edited under a pin). |
| Large datasets | In the repository only when small and synthetic; otherwise fetched and verified by the pinned id | A fetch can't be trusted, the hash can. The loader never touches the network. |
| Consumer's private data | Never enters this repository; a consuming project keeps its own datasets in the same format in its own storage | See [Private data](#private-data). |
| Examples in this repository | Synthetic only | AGENTS.md: no secret or real user data in datasets, tests or logs. |

These follow published practice: [JSON Lines](https://jsonlines.org/) for records; a content hash
per file in the metadata, as MLCommons Croissant's `sha256` on a `FileObject` does (checked
2026-12-15) and as DVC does for its tracked data; and a canonical serialization before hashing, the
idea of [RFC 8785](https://www.rfc-editor.org/rfc/rfc8785). We don't use Croissant or DVC
themselves: both are broader than tot needs, and the loader has to be a small, fuzzed parser with
no extra dependency. (The DVC page was not fetched in this session; the claim is from memory.)

## Layout

```
my-dataset/
  manifest.json
  examples.jsonl
```

### `manifest.json`

```json
{
  "format": 1,
  "name": "toy-spam",
  "version": "1.0.0",
  "description": "Synthetic two-class toy set.",
  "labels": ["ham", "spam"],
  "provenance": {
    "source": "hand-written for tests",
    "synthetic": true,
    "license": "CC0-1.0",
    "labeled_by": "author",
    "created": "2026-12-15"
  },
  "examples": {
    "file": "examples.jsonl",
    "count": 2,
    "id": "sha256:61aeb47b69ead47303a7f0fbbb1e9b4488d497e597ca587e86f159745fabede5"
  }
}
```

Unknown fields are refused, so a typo can't silently drop provenance. `labels` is the closed
label set, sorted and unique. `examples.file` is a plain file name beside the manifest (no `/`,
no `..`, no drive or `:`, no Windows device name such as `CON` or `NUL`, no trailing dot or space).
`provenance.synthetic` must be `true` for any dataset committed here: `load` and `verify` refuse
`false` with `Error::NotSynthetic` unless the caller sets `Limits::require_synthetic` to `false`,
which only a project loading its own [private data](#private-data) does.

### `examples.jsonl`

One JSON object per line, UTF-8, each line ending in `\n`:

```json
{"id":"s1","input":"win a free prize now","label":"spam"}
{"id":"s2","input":"lunch at noon?","label":"ham","meta":{"slice":"short"}}
```

`id` is unique and non-empty; `input` is text (features are derived by the model, not stored);
`label` is one of the manifest's labels; `meta` is an optional map of strings. Blank lines,
unknown fields, non-string values and duplicate ids are errors that name the line.

### Feature context

For a dataset of candidate strings (the secret classifier, [features.md](features.md)), four
`meta` keys are reserved for where the value was found (owner's decision on
[#6](https://github.com/tinkworks/tot/issues/6)):

| Key | Context field ([features.md](features.md#input-and-caps)) |
| --- | --- |
| `name` | the key or variable name the value is assigned to |
| `prefix` | the text on its line just before the value |
| `path` | the file's path |
| `surrounding` | the text around it |

```json
{"id":"c1","input":"AKIAZZZZEXAMPLE00001","label":"secret","meta":{"name":"aws_access_key_id","path":"config/.env"}}
```

A missing key is an empty context field. Use these keys for nothing else; any other `meta` key is
free. They are ordinary `meta` entries: the format, the canonical form and the version id are
unchanged, and they can be slice columns like any other ([evals.md](evals.md#slices)). `tot eval`
reads them ([evals.md](evals.md#tot-eval)).

## Version id

The id is the SHA-256 of three things, in order:

1. the domain tag `tot-dataset-v1` and `\n`;
2. the **canonical header**: one line of compact JSON with the fields `format`, `name`, `version`,
   `description`, `labels` (in order) and `provenance` (`source`, `synthetic`, `license`,
   `labeled_by`, `created`), ending in `\n`. It leaves out `examples`: the file name and count don't
   define the dataset (the count is checked separately), and the id can't contain itself. JSON has
   no raw newline in a string, so the header ends at its first `\n`;
3. the **canonical form** of the examples: each example as compact JSON, fields in the order `id`,
   `input`, `label`, `meta` (`meta` keys sorted, `meta` omitted when empty), one per line, each
   ending in `\n`, in file order.

Reformatting either file, reordering keys or dropping the final newline doesn't change the id;
changing the name, version, description, labels or any provenance field, or changing, adding,
removing or reordering an example, does. The empty dataset has the id of its header alone. Unit
tests pin the id of the example above and of its empty form, and check that editing each header
field changes the id, so the canonical form can't change unnoticed; a change to it is a new
manifest `format`.

Order is part of the identity on purpose: a split by position is then reproducible.

## Loading

```rust
use tot_core::dataset::{load, Limits};
let ds = load(dir, Some("sha256:ac1e…"), &Limits::default())?;
```

`load` reads the manifest, then the file it names, and fails unless:

1. both are regular files (a symlink is refused, not followed) within `Limits` (manifest 1 MiB,
   examples 64 MiB, line 1 MiB, 1 000 000 examples by default). A file is read at most one byte past
   its limit, never whole;
2. if a pin is given, it equals `examples.id` (checked before the examples are parsed);
3. `provenance.synthetic` is `true`, unless `Limits::require_synthetic` is off;
4. every line is a valid example (labels are looked up in a set, so a huge label list costs no more
   per line);
5. the hash described above equals `examples.id` and the count equals `examples.count`.

A `Dataset` has no public fields and only `load` and `verify` make one, so a value means these
checks passed; read it with `manifest()`, `examples()`, `id()` or `into_parts()`.

Pass a pin whenever the dataset came from somewhere you don't control: the manifest alone can be
swapped together with the data, the pin can't. The pin covers the labels and provenance too, not
only the examples. The symlink check is made before the open and on the open handle; swapping the
file in between needs write access to the dataset directory, which already decides its content. Errors are `dataset::Error`; nothing panics on bad
input, and `fuzz/fuzz_targets/dataset_parse.rs` ([fuzzing.md](fuzzing.md)) checks that.

## Where datasets live

- **Small and synthetic** (test fixtures, examples; well under a few MiB): committed in the
  repository, under `datasets/<name>/` when one is added.
- **Large**: kept in object storage or a release asset, fetched by the consuming code, and loaded
  with the pin recorded in the repository (the id, plus the URL in the manifest's `source`).
  Nothing is trusted until `load` passes. Fetching is not in the library.
- Evals cite a dataset by id, so an eval result names exactly the data it ran on.

### Committed datasets

- [`datasets/secret-vs-not/`](../datasets/secret-vs-not/DATASHEET.md), version 1.1.0: the
  synthetic secret-vs-not set for erk's classifier ([#9](https://github.com/tinkworks/tot/issues/9)),
  700 examples in 35 generator families, values up to 4 KiB long
  ([#108](https://github.com/tinkworks/tot/issues/108)), with a datasheet. Its generator,
  `tools/datasets/gen_secret_vs_not.py`, writes the files and the id.

## Private data

tot's code and format are open; a project that uses tot may hold data that can't be. Such a project
keeps its datasets in its own repository or storage, in this same format, and loads them with the
same `load` and its own pins. Nothing in this repository refers to them, and nothing about them
(labels, counts, ids) is logged by tot beyond what the caller logs. The hosted mek's anti-abuse
weights, thresholds and training data never enter this repository (AGENTS.md).

## Rules for datasets committed here

- `provenance.synthetic` is `true`; the examples are written or generated, never copied from users.
- No secret, token, address, name or message that came from a real person, even redacted.
- State the generator or author in `source`, and the license.
