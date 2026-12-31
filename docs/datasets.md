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
which only a project loading its own [private data](#private-data) does, or calls `load_real`,
which reads such a dataset only from outside every repository ([below](#datasets-built-locally)).

### `examples.jsonl`

One JSON object per line, UTF-8, each line ending in `\n`:

```json
{"id":"s1","input":"win a free prize now","label":"spam"}
{"id":"s2","input":"lunch at noon?","label":"ham","meta":{"slice":"short"}}
```

`id` is unique and non-empty; `input` is text (features are derived by the model, not stored);
`label` is one of the manifest's labels; `meta` is an optional map of strings. Blank lines,
unknown fields, non-string values and duplicate ids are errors that name the line. A dataset of
[records](#records) has a `record` in each example, and `input` is optional there.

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

## Records

A dataset of records ([#100](https://github.com/tinkworks/tot/issues/100)) holds named, typed
values instead of, or beside, a string: counts, durations, rates, flags, categories and sets of
paths. Its manifest has a `schema`, and every example a `record` that fits it:

```json
{
  "format": 1,
  "name": "flaky-or-real-example",
  "version": "1.0.0",
  "…": "…",
  "schema": {
    "name": "flaky_or_real",
    "version": 1,
    "fields": [
      {"name": "rerun_passed", "type": "bool"},
      {"name": "flake_rate", "type": "number", "default": 0.0},
      {"name": "os", "type": "category", "values": ["linux", "macos", "windows"], "encoding": "one_hot"},
      {"name": "change_size", "type": "category", "values": ["small", "medium", "large"], "encoding": "ordinal", "default": "small"},
      {"name": "changed", "type": "paths", "prefixes": ["crates/", "docs/", ".github/"], "max": 64}
    ]
  },
  "examples": {"file": "examples.jsonl", "count": 2, "id": "sha256:…"}
}
```

```json
{"id":"r1","record":{"changed":["crates/core/src/retry.rs"],"os":"linux","rerun_passed":false},"label":"real"}
{"id":"r2","input":"net::tests::reconnects","record":{"flake_rate":0.4,"rerun_passed":true},"label":"flake"}
```

The schema (`tot_core::record::Schema`):

| Key | Meaning |
| --- | --- |
| `name` | `[a-z][a-z0-9_]*`, at most 64 bytes |
| `version` | an integer from 1; any change to a field is a new version, so a model trained on the old one is refused ([features.md](features.md#records)) |
| `fields` | 1 to 64 fields, names unique, each `name` (as the schema's) and `type` |
| `type: "number"` | a finite number; an integer is read as an `f64` |
| `type: "bool"` | `true` or `false` |
| `type: "category"` | one of `values` (1 to 256 strings, each 1 to 256 bytes, none twice), with `encoding` `one_hot` or `ordinal` (the position in `values`, so their order is part of the field) |
| `type: "paths"` | a list of at most `max` (1 to 4096) paths, each 1 to 4096 bytes, matched against `prefixes` (1 to 256) |
| `default` | optional: what a missing value stands for, a value of the field's type |

Unknown keys, a key a type doesn't take (`max` on a number) and a missing one it needs (`encoding`
on a category) are refused with the field's name. In a record, a field left out or given `null` is
missing; a key that is not a field, a value of another type, a category outside its values, too
many paths and a key given twice are errors that name the line and the field. A record may leave
out every field. In a dataset without a schema a `record` is refused and `input` is required, as
before records existed.

A record's canonical form sorts its keys, leaves out missing fields, writes numbers the way
`serde_json` does (`2` and `2.0` are both `2.0`, `-0` is `0.0`) and a path list sorted without
duplicates: a path list is a set. How a record becomes a model's numbers, and how a missing value
reaches it, is [features.md](features.md#records).

## Lane records

`tot lanes` ([#115](https://github.com/tinkworks/tot/issues/115)) makes a [dataset of
records](#records) from waaagh orchestrate's campaign state: will a lane on the cheaper model
(Sonnet) merge with no fix-first review round? The records are the owner's and private: the tool
reads only the files named on its command line, makes no network call, writes the dataset where
`--out` says, with `synthetic: false`, and no such dataset enters this repository.

```bash
tot lanes --campaign <state>/<owner>__<repo> [--campaign ...] [--prs branches.tsv] --out <dir> [--skip-malformed]
```

It reads, per campaign directory (its name gives the repository, `__` read as `/`):

| File | Rows | What is used |
| --- | --- | --- |
| `lanes.tsv` | `worktree branch issues files agent status`, or the same with an ISO time first or last | one lane per branch |
| `reviews.tsv` | `iso pr verdict head note [session]` | each pull request's review history |
| `--prs` file | `repo branch pr merged\|closed\|open`, made locally | which pull request a lane's branch opened |

It writes `manifest.json` and `examples.jsonl` with the labeled lanes only, and the `unknown` ones
(below) to `unlabeled.jsonl` beside them, for a reader of the records; no tot command reads that
file. Why: `tot eval --positive merged_clean` counts every other label as negative, so an `unknown`
lane in `examples.jsonl` would be scored, and trained on, as a lane that needed a fix round. The
manifest's `labels` are `merged_clean` and `not_clean` only, so the reader refuses a row labeled
`unknown`. The summary line counts all three.

A branch with several rows (launched again) is one lane: its last row stands, and the summary
counts the others. If its rows disagree on the model, the lane is `unknown`. Rows with `-` for the
branch are each their own lane.

Blank lines and lines starting with `#` are skipped. Any other row that doesn't parse (a column
count, an issue list that isn't numbers, a verdict outside `ship`, `fix-first`, `rethink`,
`incomplete`, `fixing`, `repairing`, `repaired`, a time that isn't ISO 8601, a branch mapped
twice) refuses the input with its file and line; `--skip-malformed` skips it and prints the same.
Neither quotes the row.

**Record** (`lane_outcome` v1): `repository` (a category of the campaigns given), `issues` (how
many the lane names), `file_count`, and `files` (paths under the most common top-level parts, at
most 256). A `-` cell is missing, not zero. The schema's vocabularies come from the input, so two
runs over different campaigns are different schemas, and a model trained on one refuses the other
([features.md](features.md#records)).

**Not in the records:** the issue's size, labels and type, and the files the pull request changed
(the lane's `files` is what the lane was given). They are joined later, locally, from `gh issue
view --json labels,issueType` and `gh pr view --json files` into the same record; the tool doesn't
call `gh`.

**Label**, with the reason in `meta.why`:

- The model is read from the agent column, as the word `sonnet` or `opus` and not both. Anything
  else (`claude`, `local`, a number) is `unknown`: the records don't say which model ran. An Opus
  lane is `unknown` too: it says nothing about how Sonnet would have done.
- A Sonnet lane whose pull request merged is `merged_clean` if its review history had no fix round,
  `not_clean` if it had one, `unknown` if it has no review row. A fix round is a head whose latest
  verdict is `fix-first` or `rethink` (a `ship` on the same head after a `fix-first` reverses it;
  a row repeated exactly counts once), a `fix-first` or `rethink` with no head (`-`: nothing ties
  a later `ship` to it, so it stands) or any `fixing`, `repairing` or `repaired` row. A short head
  is the longer one it starts, when it fits only one commit of the pull request; one that fits two
  counts as no head.
- A pull request closed unmerged, or a lane `abandoned` or `closed`, is `not_clean`; an open one,
  an unfinished lane, and a `merged` or `done` lane with no pull request in the `--prs` map are
  `unknown`. `lanes.tsv` doesn't name the pull request, so without the map no merged lane is
  labeled.

`meta` also has the lane's `status`, `model`, `repository`, its time when the row has one, and the
pull request's number, state, first review time, distinct review rows and `fix_round`: the time
split of the eval reads `first_review` or `lane_time`.

## Version id

The id is the SHA-256 of three things, in order:

1. the domain tag `tot-dataset-v1` and `\n`;
2. the **canonical header**: one line of compact JSON with the fields `format`, `name`, `version`,
   `description`, `labels` (in order) and `provenance` (`source`, `synthetic`, `license`,
   `labeled_by`, `created`), then `schema` when there is one, ending in `\n`. The schema is
   written in its canonical form: `name`, `version`, `fields`, each field's `name`, `type`, then
   `values`, `encoding`, `prefixes`, `max` and `default` where given. A dataset without a schema
   has no `schema` key, so its header and id are those it had before records. It leaves out `examples`: the file name and count don't
   define the dataset (the count is checked separately), and the id can't contain itself. JSON has
   no raw newline in a string, so the header ends at its first `\n`;
3. the **canonical form** of the examples: each example as compact JSON, fields in the order `id`,
   `input`, `record`, `label`, `meta` (`input` and `record` omitted when absent, the record in its
   [canonical form](#records), `meta` keys sorted, `meta` omitted when empty), one per line, each
   ending in `\n`, in file order.

Reformatting either file, reordering keys or dropping the final newline doesn't change the id;
changing the name, version, description, labels or any provenance field, or changing, adding,
removing or reordering an example, does. The empty dataset has the id of its header alone. Unit
tests pin the id of the example above and of its empty form, and check that editing each header
field changes the id, so the canonical form can't change unnoticed; a change to it is a new
manifest `format`. Records kept `format` 1: they add keys that only a dataset of records has, and a
reader from before records refuses such a manifest (`unknown field schema`) instead of misreading
it. The ids of the committed datasets are pinned too: secret-vs-not's (which records left as it
was), the record fixture's in `tot-core`, and the committed record dataset's in the end-to-end
tests.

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
   per line), and with a schema its record fits it. For a dataset that is not synthetic, the error
   for a bad line never quotes it: a JSON syntax error names only its position and is kept; any
   other reason that could hold a value or key from the line says what kind of error it is and
   `details withheld: the dataset is not synthetic`;
5. the hash described above equals `examples.id` and the count equals `examples.count`.

A `Dataset` has no public fields and only `load`, `load_real` and `verify` make one, so a value means these
checks passed; read it with `manifest()`, `examples()`, `id()` or `into_parts()`.

Pass a pin whenever the dataset came from somewhere you don't control: the manifest alone can be
swapped together with the data, the pin can't. The pin covers the labels and provenance too, not
only the examples. The symlink check is made before the open and on the open handle; swapping the
file in between needs write access to the dataset directory, which already decides its content. Errors are `dataset::Error`; nothing panics on bad
input, and `fuzz/fuzz_targets/dataset_parse.rs`, `record_parse.rs` and `record_fits.rs`
([fuzzing.md](fuzzing.md)) check that.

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
  800 examples in 40 generator families, values up to 4 KiB long
  ([#108](https://github.com/tinkworks/tot/issues/108)), with a datasheet. Its generator,
  `tools/datasets/gen_secret_vs_not.py`, writes the files and the id.
- [`datasets/flaky-or-real-example/`](../datasets/flaky-or-real-example/DATASHEET.md), version
  1.0.0: 24 hand-written records of red tests labeled `flake` or `real`, the example of a
  [dataset of records](#records), with a missing value in every field. It is a fixture, not
  training data: the example model `models/flaky-or-real.example.json` is written by hand.
- [`datasets/moderation/`](../datasets/moderation/DATASHEET.md), version 1.0.0: 400 made-up issue
  and request bodies in 20 families, `ordinary` or `unwanted`
  ([#16](https://github.com/tinkworks/tot/issues/16)), with a datasheet. It is for evals, not
  training. Its generator is `tools/datasets/gen_moderation.py`.
- [`datasets/decisions-example/`](../datasets/decisions-example/DATASHEET.md), version 1.0.0: 400
  made-up questions of a coding assistant, `recommended` if the owner took the recommended option and
  `other` if not ([#144](https://github.com/tinkworks/tot/issues/144)), as records with their text. It
  has the schema of the private decisions dataset and none of its content. Its generator is
  `tools/datasets/gen_decisions_example.py`.
- [`datasets/shell-alert-example/`](../datasets/shell-alert-example/DATASHEET.md), version 1.0.0: 600
  made-up questions of a hook that checks shell commands, `real` if the owner said no and `false_alarm` if
  yes, as records without text. It has the schema that waaagh exports real answers in
  ([recipe](recipes/shell-alert.md)). Its generator is `tools/datasets/gen_shell_alert_example.py`.

### Datasets built locally

Real text is never committed; a dataset of it is built where it is used, from pinned public
sources, and only its script, test and datasheet are here. tot's tools read it only when asked, and
only from outside a repository:

```bash
tot eval MODEL <dir outside the repository> --positive LABEL --allow-real
cargo run -q -p tot --example extract_features -- --allow-real <dir outside the repository> > <file outside it>
```

Both go through `dataset::load_real` ([#168](https://github.com/tinkworks/tot/issues/168)). It
resolves the directory first (symbolic links, `.` and `..`) and reads the dataset from there. If
the resolved directory, or any directory above it, holds a `.git` entry (a directory, or the file
of a linked work tree or submodule) or a `.jj` entry (a jj workspace, which may have no `.git`), the
dataset is inside a repository, any repository and not only this one, and is read only if it is
synthetic: one that is not is refused with `Error::RealInRepository`, naming the repository's
directory. Other version control systems are not looked for. If that can't be decided, because the
directory doesn't resolve or an entry can't be looked up (for example, permission denied), it is
refused with `Error::Undecided`. Outside every repository it is read with
`Limits::require_synthetic` off. Without the flag both refuse a dataset that is not synthetic, as
before. `tot gate` has no such flag: it reads only datasets under the directory it gates, with
`Limits::require_synthetic` on.

A malformed `manifest.json` is reported by line and column, never quoted: a real dataset's manifest
is not ours to print.

A path doesn't show that a file has a second name inside a repository. So on Unix `load_real` also
refuses a dataset that is not synthetic, with `Error::RealHardLinked`, if its manifest or examples
file has more than one hard link when it is opened
([#173](https://github.com/tinkworks/tot/issues/173)). That also refuses links that have nothing to
do with a repository: `cp -l`, `rsync --link-dest`, a tool that replaces equal files with links, a
cache that hands out its files as links. The link count doesn't say where the other names are. Copy
the dataset and read the copy, which has files of its own:

```bash
cp -R OLD NEW   # NEW outside every repository; not `cp -al`, which links again
```

Limits: on Windows links are not counted, a link made after the files are opened is not noticed, and
neither is an ordinary copy inside a repository. A work tree that has no `.git` entry of its own
(`git --work-tree`, `core.worktree`) is not found either: its files carry no mark. Keep a real dataset
out of any directory a repository works on. `load` looks at neither links nor repositories.

- [`secret-real-text`](../datasets/secret-real-text/DATASHEET.md), version 3.1.0: the strings
  erk's entropy detector flags in the owner's public repositories (tinkworks/spectra,
  auto-mobile-oss/simee and those of the account `kaeawc`) and in others' under MIT or Apache-2.0,
  all at pinned commits, labeled `not_secret`, and synthetic secrets planted in the same documents, labeled `secret`
  ([#125](https://github.com/tinkworks/tot/issues/125), [#169](https://github.com/tinkworks/tot/issues/169)).
  `tools/datasets/gen_secret_real_text.py` builds it outside the repository and refuses to write
  inside it. Its sources are a list, `datasets/secret-real-text/sources.tsv` (repository, commit,
  license, use), and the script checks with GitHub that each one it reads is public, not a fork and
  under the listed license before fetching any. The list also pins the repositories erk's held-out
  set may use; a file they also have, or a value with a long run of letters and digits they also
  have, whole or inside a longer run, is left to them.

## Private data

tot's code and format are open; a project that uses tot may hold data that can't be. Such a project
keeps its datasets in its own repository or storage, in this same format, and loads them with the
same `load` and its own pins. Nothing in this repository refers to them, and nothing about them
(labels, counts, ids) is logged by tot beyond what the caller logs. The hosted mek's anti-abuse
weights, thresholds and training data never enter this repository (AGENTS.md).

The owner's decisions are such data. The datasets built from their session logs, for the
[decision models](decision-models.md), and the weights trained on them stay on the owner's machine
([decision 0002](decisions/0002-language-models.md)). That a language model may now read a question's
text changes nothing here: this repository gets the code, the schema and synthetic examples, their
text included.

## Rules for datasets committed here

- `provenance.synthetic` is `true`; the examples are written or generated, never copied from users.
- No secret, token, address, name or message that came from a real person, even redacted.
- State the generator or author in `source`, and the license.
