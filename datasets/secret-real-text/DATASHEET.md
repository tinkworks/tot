# Datasheet: `secret-real-text` 2.0.0

| | |
| --- | --- |
| Dataset | `secret-real-text` |
| Version | `2.0.0` |
| Version id | `sha256:53e8462b1acd25361044a73946cd9a3d0e0460989262125ba61b273a8e6caa06` (the build at the pins in [`sources.tsv`](sources.tsv)) |
| Files | `manifest.json`, `examples.jsonl` (2,361 examples), **built locally, not in this repository** |
| Labels | `not_secret` (1,176), `secret` (1,185) |
| License | each example's `meta.license`: the license of the repository it comes from (below) |
| Provenance | Real public text (`synthetic: false`) and synthetic planted secrets; built by `tools/datasets/gen_secret_real_text.py` |
| Issue | [#125](https://github.com/tinkworks/tot/issues/125) and [#169](https://github.com/tinkworks/tot/issues/169), part of [#13](https://github.com/tinkworks/tot/issues/13) |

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
| `repo`, `commit`, `file` | where: the repository (`owner/name`), the commit (the diff's commit for `history`, else the pinned commit) and the file (in a diff, the diffed file) |
| `license` | the license of `repo` as the list gives it: an SPDX id, or `none (owner's own)` |
| `length` | the value's length bucket, as in `secret-vs-not` |

`name` and `path` are left empty on purpose: erk's `Context` passes neither, so a model trained here
sees what it will see in erk. Slice by `file`, `repo` or `doc_kind` instead.

## Sources

The sources are the rows of [`sources.tsv`](sources.tsv): repository, full commit, license and use,
one per line. The owner decided on 2026-12-22 (#169) to take real negatives from tinkworks/spectra,
auto-mobile-oss/simee and the owner's other public repositories first; repositories of others
under MIT or Apache-2.0 are a later step, not in this version.

| Use | Rows | What |
| --- | --: | --- |
| `read` | 116 | tinkworks/spectra (FSL-1.1-ALv2), auto-mobile-oss/simee (Apache-2.0), and 114 public repositories of the account `kaeawc` that are not forks: 27 MIT, 6 Apache-2.0, 81 with no license (`none (owner's own)`) |
| `left out` | 20 | repositories of `kaeawc` that are mostly someone else's copied code, each with its reason in the list (below) |
| `erk` | 31 | the public tinkworks repositories erk's held-out set may use: compared, never read (below) |

The account had 150 public repositories that are not forks on 2026-12-22. Nine of them are empty
(no commit to pin) and are not in the list. Some others are not in the list either, for a reason
this datasheet does not give.

**Licenses.** Many of the account's repositories have no license file. They are the owner's own,
and the owner allowed them (#169), so the list says `none (owner's own)` for them; the script
refuses that value for any other account. Before it fetches anything, the script asks GitHub
(`gh api repos/OWNER/NAME`) about every `read` row and stops unless GitHub says the repository is
public (`private: false`, `visibility: public`), not a fork, no larger than the size bound, and
under the listed license: `license.spdx_id` equal to it, `null` for `none (owner's own)`, and
`NOASSERTION` for FSL-1.1-ALv2, which GitHub does not recognize. It asks about every `erk` row too,
and stops unless that one is public and within the size bound. For that one the script also
checks after the fetch that `LICENSE-FSL.md` at the pinned commit names it. GitHub reports the
license of the default branch, not of the pinned commit.

**Left out as copied code.** A repository is left out when most of what it holds is someone else's,
judged from its history and tree at the pinned commit: most added lines by other authors (5:
android-market-api, an export from Google Code; styleguide, another organization's; pypirc;
scala-logo; instacrop), most added lines in copied library files (9: abusing-require.js,
play-angular-require, learning-play, play-sqlite, sol, http-game, play-form-examples, play-ci,
play-encryption), most bytes a copied library, course handout or another project's output (5:
sublime.js, the Ace editor; functional-programming and asynctasklab, course handouts;
android-maps-example, a Google library and build output; scala-slides, a vendor's library and its
demo's output), or a license GitHub does not recognize, in another copyright holder's name (1:
play-cake-pattern). Each row gives its share.

**Bounds.** Each repository gets the same caps, so one large repository cannot take the build's
time or disk, or its content: GitHub's reported size and the fetched objects at most 192 MiB
(`MAX_REPO_KIB`), one fetch at most 600 s (`FETCH_SECONDS`), and at most 1,000 examples of each
label (`MAX_PER_REPO`, chosen by a hash of value and surrounding, the same ones on every run). Over a
size or time bound the build stops rather than skip, so the output never depends on the network.
The largest read repository, kaeawc/android-mcp-sdk (134,691 KiB by GitHub), took 33 s to fetch with a
plain `git fetch` on the build machine below. No repository reached the example cap in this build.

**The split with erk's held-out set.** No repository feeds both this set and erk's held-out set
(erk#120). The `erk` rows pin the 31 public tinkworks repositories other than spectra, tot, erk,
pgmem and pgmig at their `main` on 2026-12-22. This set never reads them as sources, and leaves out
a finding (`shared_with_erk`) when the file it is in, or a file its 256-byte context reaches into,
is a blob anywhere in those repositories' history, or when its value holds a run of 16 or more
letters and digits that also appears in that history. tot (its history holds `secret-vs-not`'s
generated values), erk, pgmem and pgmig are read by neither side.

erk is built at `31e3aac901e5e497c63a7127ebd89d9e2555534a` and run as `erk scan --json --state-dir
<empty> -` over each document, with no classifier configured.

### Documents read

| Kind | Documents | Bytes | What |
| --- | --: | --: | --- |
| `history` | 8,652 | 632,482,224 | `git log -p` of each pinned commit, one document per commit: `commit <sha>`, the message indented four spaces, the patch; no author, committer or date line |
| `doc` | 3,943 | 14,561,748 | tracked `.md`, `.markdown`, `.mdx`, `.rst`, `.adoc` and `.txt` files at the pinned commit |
| `lockfile` | 39 | 3,023,791 | tracked lockfiles (`Cargo.lock`, `go.sum`, `package-lock.json`, …) |
| `checksum` | 1 | 582 | `*.sha256`, `SHA256SUMS`, `checksums.txt` and the like |
| `sri` | 0 | 0 | HTML with `integrity=` attributes: none tracked |
| `ci_log` | 32 | 6,069,787 | each job's log of spectra's two pinned Actions runs, `51102234517` (CI) and `51102234614` (Rust), on its pinned commit |

## Counts

From the build of 2026-12-22 on a shared 4-CPU Linux cloud VM (Python 3.12, git 2.34, erk built
by the script), 447 s with a warm `--work`; run a second time from an empty `--work` (new clones,
log download and erk build, 735 s), with the same bytes:

```bash
python3 -I tools/datasets/gen_secret_real_text.py --work ~/tot-real-text-work ~/secret-real-text
```

**Not 2,000 negatives.** #125 asks for at least 2,000; this build keeps 1,176, and the rules were
not loosened to get more. 103 of the 116 repositories read gave no entropy finding at all.

By repository (every repository that kept an example; distinct values are counted without the `+`,
`-` or space a diff line puts before a value, which is part of erk's token):

| Repository | `not_secret` | Distinct values | `secret` |
| --- | --: | --: | --: |
| tinkworks/spectra | 895 | 466 | 916 |
| auto-mobile-oss/simee | 250 | 126 | 238 |
| kaeawc/krit | 12 | 8 | 5 |
| kaeawc/android-build | 11 | 5 | 7 |
| kaeawc/golang-build | 4 | 4 | 4 |
| kaeawc/android-mcp-sdk | 2 | 1 | 2 |
| kaeawc/scala-days | 2 | 1 | 2 |
| kaeawc/spectra-android | 0 | 0 | 7 |
| kaeawc/auto-mobile-emulator | 0 | 0 | 4 |
| All | 1,176 | 609 | 1,185 |

spectra gives 76% of the negatives and simee 21%: weigh or slice by `repo` before reading a rate
off the set.

By family:

| `source` | Label | Examples | What |
| --- | --- | --: | --- |
| `history` | `not_secret` | 1,167 | a value flagged in `git log -p` |
| `doc` | `not_secret` | 5 | a value flagged in a tracked doc |
| `lockfile` | `not_secret` | 4 | a value flagged in a tracked lockfile |
| `key_literal` | `secret` | 472 | a random token called a key where no erk context detector looks: `const API_KEY: &str = "…";`, `const sessionKey = "…";`, `SIGNING_KEY = "…"`, `The deploy key is … for now.`, ``Use `…` as the key.`` |
| `neutral_literal` | `secret` | 390 | a random token in a literal with no secret word: `const BODY: &str = "…";` (Rust), `const body = "…";` (JS), `BODY = "…"` (Python), `"value": "…",`, `value: …` (YAML), `value = "…"` (TOML), `export UPSTREAM_REF=…` |
| `password_text` | `secret` | 188 | a password with symbols in prose: `pw …`, `log in with … and change it` |
| `command_line` | `secret` | 133 | a token on a command line: `curl -H "X-Auth: …"`, `curl "…?key=…"` |
| `password_command` | `secret` | 2 | a password on a shell command line (`mysql -p…`, `sshpass -p …`): planted only in shell files and CI logs |

The 1,185 positives are 1,185 distinct values.

Entropy findings dropped, never written (the first rule that applies, in this order), by repository:

| Rule | spectra | simee | android-mcp-sdk | krit | other `kaeawc` | All | Why |
| --- | --: | --: | --: | --: | --: | --: | --- |
| `too_large` | 0 | 0 | 0 | 0 | 2 (grit) | 2 | the document is over erk's 64 MiB input limit |
| `other_detector` | 4 | 3 | 0 | 2 | 0 | 9 | a format, context or known-secret finding of erk overlaps the value or its context |
| `private_key` | 0 | 1 | 0 | 9 | 0 | 10 | the value is in a PEM `PRIVATE KEY` block, or a line of one is in its context (erk's `private-key-block` misses short keys) |
| `may_be_live` | 736 | 19 | 3,722 | 9 | 8 | 4,494 | a word of its line, or of one of the two lines before it, calls it a secret or a key (tot's secret, qualifier and key words); named on stderr by repository and file only |
| `near_may_be_live` | 7 | 0 | 0 | 0 | 0 | 7 | its context holds a value that may be live |
| `shared_with_erk` | 0 | 0 | 0 | 0 | 0 | 0 | its file or value is also on erk's side (above) |
| `vendored` | 0 | 0 | 0 | 0 | 0 | 0 | its file is a vendored library, a minified file or a source map (`vendor/`, `third_party/`, `node_modules/`, `*.min.js`, `*.js.map`, …) |
| `person` | 3 | 2 | 0 | 1 | 2 | 8 | its context or file names a person (below) |
| `not_utf8` | 42 | 0 | 0 | 0 | 0 | 42 | the 256-byte cut splits a UTF-8 character, or the context is not UTF-8 (`meta` must be text) |
| `duplicate` | 183 | 12 | 0 | 0 | 12 | 207 | the same value with the same surrounding text was written already: a value on an unchanged line shows again in later diffs |
| `repo_cap` | 0 | 0 | 0 | 0 | 0 | 0 | over the repository's 1,000 examples of the label |

The "other `kaeawc`" column is golang-build (1 `may_be_live`, 1 `person`), airport-map (2
`may_be_live`), spectra-protocol (5 `may_be_live`), mcpcheck (1 `person`), grit (2 `too_large`),
spectra-android (8 `duplicate`) and auto-mobile-emulator (4 `duplicate`).

**The line before.** In 1.0.0 a value was "may be live" only when its own line named a secret, so
a secret named on one line and given on the next (`"--token",`, then the value) was kept as a
harmless example. Now the two lines before count too. On spectra alone this drops 218 of 1.0.0's
1,113 negatives (`may_be_live` 51 → 736), mostly in JSON test cases whose line before says `auth`.
In android-mcp-sdk, 3,722 of the values that may be live are in one file, an IDE's chat history
(`.idea/ChatHistory_schema_v2.xml`).

The script found 4,503 values that may be live, in 99 places (a file in a commit); all are
dropped, and their values were not read. By path, all but 7 of the 90 files are tests, test data,
fixtures, contract cases, examples or that chat history.

**Positives.** For each finding a document kept before de-duplication, the script plants one
secret in a copy of that document: a line from the family's templates in the syntax at a line start
the stream picks (in a diff's hunk, that file's syntax with `+` and the line's indent; elsewhere in a
commit, prose indented four spaces; in a CI log, shell after the line's timestamp). The value is a SHA-512 stream of the seed
`tot-secret-real-text-v1`, the document and the index: alphanumeric or base64url tokens of 20 to
64 bytes (never 40), or passwords of 12 to 24 bytes of letters, digits and `!#$%&*?@^~` with one
of those symbols put at each of two stream-chosen places. Lines planted in one
copy are at least 1,024 bytes apart, so no context holds two. A planted secret is kept only when erk
reports exactly its bytes as `high-entropy`, and the rules above pass over its context. Of 1,383
planted, 1,185 were kept; dropped: 126 not flagged (110 of them passwords in prose), 1 flagged
as another span, 37 near a person, 13 near a value that may be live, 9 in or near a file erk's side
also has, 6 near a private key, 4 near another detector's finding and 2 in a vendored file.

## Why it holds no live secret and nothing about a person

- A value any other erk detector flags is dropped with every finding whose context holds it. A
  value on a line, or two lines after one, that calls it a secret or a key is dropped, and so is
  every finding within 256 bytes of it; the script names the repository and file on stderr
  (`--review` lists them), never the value. Values in or next to a private key block are dropped.
  Run it with `--erk-state-dir` pointing at your known-secret store to drop matches of your own
  secrets too; the build above had none.
- `git log -p` is read with no author, committer or date line. A finding is dropped when its context
  or its file path holds an email address (but at the reserved `example.com`, `.example`, `.test`,
  `.invalid` or `localhost` domains), a home directory (`/home/<name>`, `/Users/<name>`,
  `C:\Users\<name>`, but `user`, `username`, `runner` and `example`), or a name or login from the
  repository's own history: every author and committer name and each of its parts of three letters
  or more, `Co-authored-by` and similar trailer names, and the login of each noreply address and the
  local part of each other address, of three characters or more (bots and GitHub's own committer
  aside). These are read into memory, compared and never written.
- The planted secrets are pseudo-random stream bytes, never a key anyone issued; no value has a
  provider prefix or the 40-byte shape scanners key on, and URLs and hosts in the templates use
  `.invalid`. They carry no `ZZZZ`/`example` marker: a model would learn the marker. That is safe
  under [#71](https://github.com/tinkworks/tot/issues/71)'s decision because nothing of this set is
  committed: like the long look-alikes #71 says to generate at test time, it is generated where it
  is used.

## What it is not

- **Not 2,000 negatives** (above). The next step of #169, other people's MIT and Apache-2.0
  repositories, is not in this version.
- **Narrow.** Two repositories give 97% of the negatives, and spectra's are concentrated: all 498 of
  1.0.0's negatives from one deleted test file of certificate lines
  (`cmd/spectra/contract_network_diagnose_test.go`) are still here, and 112 more come from one
  expected-output file. Weigh or slice by
  `repo` and `file`.
- **Lengths differ by label.** 131 negatives are 256 bytes or longer (up to 512)
  and no positive is longer than 64: a model can learn
  length here, and that would be wrong.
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

`--work` caches the clones, the run logs and the erk build (487 MB from empty here); `--work` and
`OUT` must both be outside this repository. It needs git, cargo (it builds erk at the pinned commit
with `--locked`), network access to github.com and `gh` signed in (for the repository check, and
because GitHub answers 403 to an unauthenticated request for a public repository's run logs).
GitHub keeps a public repository's Actions logs for at most 90 days, so the pinned runs (2026-12-22)
are gone by 2027-03-22 at the latest; then the script stops with a message, and a rebuild needs new
pins and a new version. The script checks the SHA-256 of the logs' text against its pin. A
repository that becomes private, a fork, larger than the bound or differently licensed also stops
the build, until the list changes.

`scripts/ci/secret-real-text.test.sh` tests the cut, each rule, the list, the GitHub check, the
split with erk's side, the bounds, and that two builds of a small local repository with a stand-in
erk write the same bytes; it needs no network.

## Changing it

The list is [`sources.tsv`](sources.tsv); the rules, bounds, templates and seed are constants at the
top of the script. Any change to one of them, or a new erk, is a new version: bump `VERSION` and
`CREATED`, rebuild, and update this datasheet's id and every count from the script's output.
