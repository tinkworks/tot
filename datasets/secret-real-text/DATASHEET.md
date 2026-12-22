# Datasheet: `secret-real-text` 1.0.0

| | |
| --- | --- |
| Dataset | `secret-real-text` |
| Version | `1.0.0` |
| Version id | `sha256:0fd92b517e5de4550912d05a49104029fb388205a729975894d7fc08a5a80431` (the build at the pins below) |
| Files | `manifest.json`, `examples.jsonl` (2,668 examples, 2.6 MiB), **built locally, not in this repository** |
| Labels | `not_secret` (1,113), `secret` (1,555) |
| License | FSL-1.1-ALv2, the license of the source repository (`LICENSE-FSL.md` in spectra) |
| Provenance | Real public text (`synthetic: false`) and synthetic planted secrets; built by `tools/datasets/gen_secret_real_text.py` |
| Issue | [#125](https://github.com/tinkworks/tot/issues/125), part of [#13](https://github.com/tinkworks/tot/issues/13) |

## What it is

The strings erk's entropy detector flags in real public text, labeled `not_secret`, with the
context erk gives tot's classifier, and synthetic secrets planted in the same documents, labeled
`secret`, so both labels see real surroundings. [`secret-vs-not`](../secret-vs-not/DATASHEET.md)
is synthetic from one generator; this set is the negatives as they occur.

Each example is one value (`input`) and these `meta` keys:

| Key | What it holds |
| --- | --- |
| `prefix` | the last line of the context before the value (after its last `\n` or `\r`), as tot's `classify` derives it from erk's `Context` |
| `surrounding` | the context before, `\n`, the context after (the `\n` only when both are non-empty), as tot's `classify` joins them |
| `before_bytes`, `after_bytes` | how many bytes each side has (up to 256), so the two sides can be split again |
| `truncated_before`, `truncated_after` | `true` when the document had more bytes on that side, as in erk's `Context` |
| `source` | the family: for `not_secret`, the kind of document; for `secret`, the planted line's family (below) |
| `doc_kind` | the kind of document the value is in, for both labels: `history`, `doc`, `lockfile`, `checksum`, `sri` or `ci_log` |
| `repo`, `commit`, `file` | where: the repository, the commit (the diff's commit for `history`, else the pinned commit) and the file (in a diff, the diffed file) |
| `length` | the value's length bucket, as in `secret-vs-not` |

`name` and `path` are left empty on purpose: erk's `Context` passes neither, so a model trained here
sees what it will see in erk. Slice by `file` or `doc_kind` instead.

## Sources and the split with erk's held-out set

One repository, at one commit, and two of its Actions runs on that commit:

| Repository | Commit | Actions runs (logs) | License |
| --- | --- | --- | --- |
| [tinkworks/spectra](https://github.com/tinkworks/spectra) | `26da687c955c4c0b6796439262fd5a02eef7ac4b` | `51102234517` (CI), `51102234614` (Rust) | FSL-1.1-ALv2 |

erk is built at `31e3aac901e5e497c63a7127ebd89d9e2555534a` and run as `erk scan --json --state-dir
<empty> -` over each document, with no classifier configured.

**The split.** No file of spectra may feed erk's held-out set (erk#120, "A held-out entropy set for
tot's classifier"); every other public tinkworks repository is left to it. This set reads none of
them, nor `tot` (its history holds `secret-vs-not`'s generated values, which are training data
already), `erk`, `pgmem` or `pgmig`. A repository added here later is taken from erk's side, so
add one only after checking erk#120 does not use it, and list it in the table above.

Why only spectra: the same rules over the other 31 public tinkworks repositories (all but spectra,
tot, erk, pgmem and pgmig), at their `main` on 2026-12-22, history and files only, keep 72
negatives in all, 36 of them from mek; spectra keeps 1,113. Leaving all 31 to erk costs this set
about 6% and leaves erk's held-out set every repository but one.

### Documents read

| Kind | Documents | Bytes | What |
| --- | --: | --: | --- |
| `history` | 957 | 97,625,294 | `git log -p` of the pinned commit, one document per commit: `commit <sha>`, the message indented four spaces, the patch; no author, committer or date line |
| `doc` | 1,662 | 1,863,680 | tracked `.md`, `.markdown`, `.mdx`, `.rst`, `.adoc` and `.txt` files at the pinned commit |
| `lockfile` | 2 | 213,604 | tracked lockfiles (`Cargo.lock`, `go.sum`, `package-lock.json`, …) |
| `checksum` | 0 | 0 | `*.sha256`, `SHA256SUMS`, `checksums.txt` and the like: spectra tracks none |
| `sri` | 0 | 0 | HTML with `integrity=` attributes: spectra tracks none |
| `ci_log` | 32 | 6,069,787 | each job's log of the two pinned runs (the archive's top-level `N_job.txt` files) |

The lockfiles and the CI logs gave no entropy finding.

## Counts

From the build of 2026-12-22 on a shared 4-CPU Linux cloud VM (Python 3, git, erk built by the
script), run twice, the second time from an empty `--work` (a new clone, log download and erk
build), with the same bytes:

```bash
python3 -I tools/datasets/gen_secret_real_text.py --work ~/tot-real-text-work ~/secret-real-text
```

| `source` | Label | Examples | What |
| --- | --- | --: | --- |
| `history` | `not_secret` | 1,112 | a value flagged in `git log -p` |
| `doc` | `not_secret` | 1 | a value flagged in a tracked doc |
| `neutral_literal` | `secret` | 731 | a random token in a literal with no secret word: `const BODY: &str = "…";` (Rust), `const body = "…";` (JS), `BODY = "…"` (Python), `"value": "…",`, `value: …` (YAML), `value = "…"` (TOML), `export UPSTREAM_REF=…` |
| `key_literal` | `secret` | 433 | a random token called a key where no erk context detector looks: `const API_KEY: &str = "…";`, `const sessionKey = "…";`, `SIGNING_KEY = "…"`, `The deploy key is … for now.`, ``Use `…` as the key.`` |
| `password_text` | `secret` | 226 | a password with symbols in prose: `pw …`, `log in with … and change it` |
| `command_line` | `secret` | 165 | a token on a command line: `curl -H "X-Auth: …"`, `curl "…?key=…"` |
| `password_command` | `secret` | 0 | a password on a shell command line (`mysql -p…`, `sshpass -p …`): planted only in shell files and CI logs, and none was kept |

The 1,113 negatives are 714 distinct values (475 when a leading `+` or `-` is left off: a value on a
changed line of a diff often comes once with each) from 256 files and 33 commits; by length, 468 are under
64 bytes, 516 are 64 to 255 and 129 are 256 to 1,023. The 1,555 positives are 1,555 distinct
values from 804 files (one more is in a commit message) and 31 commits; 1,401 are under 64 bytes
and 154 are 64 to 255.

Entropy findings dropped, never written (the first rule that applies, in this order):

| Rule | Dropped | Why |
| --- | --: | --- |
| `too_large` | 0 | the document is over erk's 64 MiB input limit |
| `other_detector` | 4 | a format, context or known-secret finding of erk overlaps the value or its context |
| `private_key` | 0 | the value is in a PEM `PRIVATE KEY` block, or a line of one is in its context (erk's `private-key-block` misses short keys) |
| `may_be_live` | 51 | a word of its line calls it a secret or a key (tot's secret, qualifier and key words); named on stderr by repository and file only |
| `near_may_be_live` | 1 | its context holds a value dropped as `may_be_live` |
| `person` | 3 | its context or file names a person (below) |
| `not_utf8` | 42 | the 256-byte cut splits a UTF-8 character, or the context is not UTF-8 (`meta` must be text) |
| `duplicate` | 656 | the same value with the same surrounding text was written already: a value on an unchanged line shows again in later diffs |

The 51 values that may be live are in 11 files, every one a test file or under `testdata`, by its
path. Their values were not read.

**Positives.** For each finding a document kept before de-duplication, the script plants one
secret in a copy of that document: a line from the family's templates in the syntax at a line start
the stream picks (in a diff's hunk, that file's syntax with `+` and the line's indent; elsewhere in a
commit, prose indented four spaces; in a CI log, shell after the line's timestamp). The value is a SHA-512 stream of the seed
`tot-secret-real-text-v1`, the document and the index: alphanumeric or base64url tokens of 20 to
64 bytes (never 40), or passwords of 12 to 24 bytes of letters, digits and `!#$%&*?@^~` with one
of those symbols put at each of two stream-chosen places. Lines planted in one
copy are at least 1,024 bytes apart, so no context holds two. A planted secret is kept only when erk
reports exactly its bytes as `high-entropy`, and the rules above pass over its context. Of 1,769
planted, 1,555 were kept; dropped: 149 not flagged (124 of them passwords in prose), 50 near
a person, 7 near a value that may be live, 6 near another detector's finding and 2 near a private
key.

## Why it holds no live secret and nothing about a person

- A value any other erk detector flags is dropped with every finding whose context holds it. A
  value on a line that calls it a secret or a key is dropped, and so is every finding within 256
  bytes of it; the script names the repository and file on stderr (`--review` lists them), never
  the value. Values in or next to a private key block are dropped. Run it with `--erk-state-dir`
  pointing at your known-secret store to drop matches of your own secrets too; the build above had
  none.
- `git log -p` is read with no author, committer or date line. A finding is dropped when its context
  or its file path holds an email address (but at the reserved `example.com`, `.example`, `.test`,
  `.invalid` or `localhost` domains), a home directory (`/home/<name>`, `/Users/<name>`,
  `C:\Users\<name>`, but `user`, `username`, `runner` and `example`), or a name or login from the
  repository's history: every author and committer name and each of its parts of three letters or
  more, `Co-authored-by` and similar trailer names, and the login of each noreply address and the
  local part of each other address, of three characters or more (bots and GitHub's own committer
  aside). These are read into memory, compared and never written.
- The planted secrets are pseudo-random stream bytes, never a key anyone issued; no value has a
  provider prefix or the 40-byte shape scanners key on, and URLs and hosts in the templates use
  `.invalid`. They carry no `ZZZZ`/`example` marker: a model would learn the marker. That is safe
  under [#71](https://github.com/tinkworks/tot/issues/71)'s decision because nothing of this set is
  committed: like the long look-alikes #71 says to generate at test time, it is generated where it
  is used.

## What it is not

- **Not 2,000 negatives.** #125 asks for 2,000; the permitted sources give 1,113 (714 distinct
  values, 475 without the diff marker). The gap and the options are [#169](https://github.com/tinkworks/tot/issues/169).
- **Narrow.** One repository; 498 of the negatives come from one test file
  (`cmd/spectra/contract_network_diagnose_test.go`, since deleted: 238 distinct base64 lines, most of
  64 characters and most once with `+` and once with `-` in front, 3 commits, most with `CERTIFICATE` in their context), 115 from one expected-output file and 92 from one JSON test file. Weigh or slice by
  `file` before reading a rate off it.
- **Lengths differ by label.** 129 negatives are 256 bytes or longer and no positive is: a model can
  learn length here, and that would be wrong.
- **As erk's whole-input scan reads a diff.** In `git log -p` the `+`, `-` or space of a diff line
  is in the text, and on a line that starts with a base64 value the marker is part of the token erk
  reports (`-MIIB…`). erk's `--diff` mode strips markers; this set is `erk scan --json`.
- **Read by tot's tools only when asked.** It is `synthetic: false`: `tot eval` and the
  `extract_features` example read it with `--allow-real`, from outside every git work tree, and
  refuse it without ([datasets.md](../../docs/datasets.md#datasets-built-locally)). `tot gate`
  always refuses it.
- **No threshold.** The operating point is [#13](https://github.com/tinkworks/tot/issues/13).

## Rebuilding it

```bash
python3 -I tools/datasets/gen_secret_real_text.py --work DIR OUT [--review] [--erk-state-dir STORE]
```

`--work` caches the clones, the run logs and the erk build (137 MB here); `--work` and `OUT` must
both be outside this repository. It needs git, cargo (it builds erk at the pinned commit with `--locked`), network
access to github.com and `gh` signed in (GitHub answers 403 to an unauthenticated request for a
public repository's run logs).
GitHub keeps a public repository's Actions logs for at most 90 days, so the pinned runs (2026-12-22)
are gone by 2027-03-22 at the latest; then the script stops with a message, and a rebuild needs new
pins and a new version. The script checks the SHA-256 of
the logs' text against its pin.

`scripts/ci/secret-real-text.test.sh` tests the cut, each rule, and that two builds of a small
local repository with a stand-in erk write the same bytes; it needs no network.

## Changing it

The pins, the rules, the templates and the seed are constants at the top of the script. Any change
to one of them, or a new erk, is a new version: bump `VERSION` and `CREATED`, rebuild, and update
this datasheet's id and every count from the script's output.
