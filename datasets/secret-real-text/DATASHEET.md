# Datasheet: `secret-real-text` 3.1.0

| | |
| --- | --- |
| Dataset | `secret-real-text` |
| Version | `3.1.0` |
| Version id | `sha256:08f3b3d6708c0e7e699f58a0f3c06b2cfe5b5c15d400507be2275f8272ac95d8` (the build at the pins in [`sources.tsv`](sources.tsv)) |
| Files | `manifest.json`, `examples.jsonl` (5,174 examples), **built locally, not in this repository** |
| Labels | `not_secret` (3,263), `secret` (1,911) |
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
auto-mobile-oss/simee and the owner's other public repositories first, then from repositories of others
under MIT or Apache-2.0, which 3.0.0 adds.

| Use | Rows | What |
| --- | --: | --- |
| `read` | 116 | tinkworks/spectra (FSL-1.1-ALv2), auto-mobile-oss/simee (Apache-2.0), and 114 public repositories of the account `kaeawc` that are not forks: 27 MIT, 6 Apache-2.0, 81 with no license (`none (owner's own)`) |
| `read` | 58 | repositories of others: 28 MIT, 30 Apache-2.0 (below) |
| `left out` | 20 | repositories of `kaeawc` that are mostly someone else's copied code, each with its reason in the list (below) |
| `left out` | 20 | repositories of others: 2 whose license may not cover all they hold, and 18 that gave no example |
| `erk` | 31 | the public tinkworks repositories erk's held-out set may use: compared, never read (below) |

The list is all this set reads: a repository of the account that is not in it is not read.

**Licenses.** Many of the account's repositories have no license file. They are the owner's own,
and the owner allowed them (#169), so the list says `none (owner's own)` for them; the script
refuses that value for any other account. Before it fetches anything, the script asks GitHub
(`gh api repos/OWNER/NAME`) about every `read` row and stops unless GitHub says the repository is
public (`private: false`, `visibility: public`), not a fork, no larger than the size bound, and
under the listed license: `license.spdx_id` equal to it, `null` for `none (owner's own)`, and
`NOASSERTION` for FSL-1.1-ALv2, which GitHub does not recognize. For that license the script also
checks after the fetch that `LICENSE-FSL.md` at the pinned commit names it. It asks about every `erk`
row too, and stops unless that one is public and within the size bound. GitHub reports the
license of the default branch, not of the pinned commit.

**Others' repositories.** For each of 13 languages (C, C#, Go, Java, JavaScript, Kotlin, PHP, Python, Ruby,
Rust, Shell, Swift, TypeScript) and each of the two licenses, the three repositories with the most stars
in GitHub's search on 2026-12-25 that are public, not forks, between 1 and 30 MiB by GitHub's count and
have at most 5,000 commits, each at its default branch's commit that day. No one picked them by what they
hold, but for two left out by hand. Many give nothing: erk's detector flags no string there, or a rule
below drops it. The script refuses any other license for them.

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
time or disk, or its content: GitHub's reported size at most 384 MiB (`MAX_REPORTED_KIB`), the fetched
objects at most 192 MiB (`MAX_REPO_KIB`), one fetch at most 600 s (`FETCH_SECONDS`), and of each label at most 4 examples of one
value (`MAX_PER_VALUE`, a diff's marker aside), then 20 of one file (`MAX_PER_FILE`), then 200 in all
(`MAX_PER_REPO`), chosen by a hash of value and surrounding, the same ones on every run. Without them one
test file of spectra gave 42% of 2.0.0's negatives, and one repository of others would give 45,000. Over a
size or time bound the build stops rather than skip, so the output never depends on the network.
GitHub's size is of the repository today, not of the pinned commit: simee's was 265,665 KiB on 2026-12-29,
over the 192 MiB both bounds had until 3.1.0, and its pinned commit is 85,749 KiB fetched.
kaeawc/android-mcp-sdk (134,691 KiB by GitHub) took 33 s to fetch with a
plain `git fetch` on a shared 4-CPU Linux cloud VM on 2026-12-22.

**The split with erk's held-out set.** No repository feeds both this set and erk's held-out set
(erk#120). The `erk` rows pin the 31 public tinkworks repositories other than spectra, tot, erk,
pgmem and pgmig at their `main` on 2026-12-22. This set never reads them as sources, and leaves out
a finding (`shared_with_erk`) when the file it is in, or a file its 256-byte context reaches into,
is a blob anywhere in those repositories' history, or when a run of 16 or more letters and
digits in its value is also in one of those blobs, whole or as a piece of a longer run (until 3.1.0 only
whole: one negative held 59 characters of a public tool checksum that four of those repositories have in
full). A value that only partly overlaps a run there is kept: 81 negatives
share 16 characters or more that way, 78 of them 16 to 23 and 3 of them 40 or more. tot (its history holds `secret-vs-not`'s
generated values), erk, pgmem and pgmig are read by neither side.

erk is built at `31e3aac901e5e497c63a7127ebd89d9e2555534a` and run as `erk scan --json --state-dir
<empty> -` over each document, with no classifier configured.

### Documents read

| Kind | Documents | Bytes | What |
| --- | --: | --: | --- |
| `history` | 120,702 | 2,404,213,746 | `git log -p` of each pinned commit, one document per commit: `commit <sha>`, the message indented four spaces, the patch; no author, committer or date line |
| `doc` | 8,130 | 52,095,496 | tracked `.md`, `.markdown`, `.mdx`, `.rst`, `.adoc` and `.txt` files at the pinned commit |
| `lockfile` | 97 | 7,698,854 | tracked lockfiles (`Cargo.lock`, `go.sum`, `package-lock.json`, …) |
| `checksum` | 3 | 29,661 | `*.sha256`, `SHA256SUMS`, `checksums.txt` and the like |
| `sri` | 1 | 25,965 | HTML with `integrity=` attributes |
| `ci_log` | 32 | 6,069,787 | each job's log of spectra's two pinned Actions runs, `51102234517` (CI) and `51102234614` (Rust), on its pinned commit |

## Counts

From the build of 2026-12-29 on a shared Apple Silicon Mac (Python 3.11, erk built by the script), which reused
the scans of a build of 3.0.0 from the same day, at the pins this command reads:

```bash
python3 -I tools/datasets/gen_secret_real_text.py --work ~/tot-real-text-work ~/secret-real-text
```

#125 asks for at least 2,000 negatives: this version has 3,263, of 65 repositories. 109 of the owner's 116
repositories gave none.

**Against 3.0.0**, built again the same day with the same bytes as before: 3,263 negatives, as before, and
1,911 positives for 1,912. The new match leaves out 5 more findings, 2 of simee and 3 of `kaeawc`'s (which
named a person, so they were dropped before too). One of simee's 200 negatives went, another that its cap had
left out took its place, and the secret planted for that one was dropped (near a person).

By repository (those with 20 negatives or more; distinct values are counted without the `+`,
`-` or space a diff line puts before a value, which is part of erk's token):

| Repository | `not_secret` | Distinct values | `secret` |
| --- | --: | --: | --: |
| auto-mobile-oss/simee | 200 | 121 | 178 |
| tinkworks/spectra | 200 | 165 | 171 |
| MonitorControl/MonitorControl | 200 | 92 | 128 |
| pengchujin/aerial-tv | 200 | 168 | 128 |
| BCUninstaller/Bulk-Crap-Uninstaller | 200 | 146 | 127 |
| guzzle/guzzle | 200 | 105 | 106 |
| microsoft/markitdown | 200 | 192 | 91 |
| YiiGuxing/TranslationPlugin | 194 | 175 | 71 |
| postalserver/postal | 167 | 138 | 83 |
| usestrix/strix | 162 | 80 | 108 |
| hiyouga/LlamaFactory | 138 | 87 | 50 |
| alibaba/p3c | 129 | 60 | 97 |
| ytti/oxidized | 125 | 38 | 81 |
| huginn/huginn | 123 | 100 | 45 |
| jackwener/OpenCLI | 82 | 50 | 54 |
| caddyserver/caddy | 67 | 56 | 6 |
| gin-gonic/gin | 63 | 26 | 12 |
| TheAlgorithms/Python | 60 | 58 | 9 |
| googleapis/google-api-php-client | 58 | 42 | 43 |
| allinurl/goaccess | 46 | 39 | 22 |
| microsoft/playwright-mcp | 44 | 20 | 24 |
| JuliusBrussee/caveman | 35 | 28 | 29 |
| rtk-ai/rtk | 35 | 27 | 27 |
| msitarzewski/agency-agents | 27 | 22 | 18 |
| elastic/elasticsearch-rails | 22 | 9 | 19 |
| alibaba/easyexcel | 22 | 11 | 10 |
| onevcat/Kingfisher | 20 | 19 | 13 |
| 38 more | 244 | | 161 |
| All | 3,263 | 2,175 | 1,911 |

No repository gives more than 6.2% of the negatives. Others' repositories give 87% of them.

By family:

| `source` | Label | Examples | What |
| --- | --- | --: | --- |
| `history` | `not_secret` | 3,224 | a value flagged in `git log -p` |
| `doc` | `not_secret` | 35 | a value flagged in a tracked doc |
| `lockfile` | `not_secret` | 4 | a value flagged in a tracked lockfile |
| `key_literal` | `secret` | 729 | a random token called a key where no erk context detector looks: `const API_KEY: &str = "…";`, `const sessionKey = "…";`, `SIGNING_KEY = "…"`, `The deploy key is … for now.`, ``Use `…` as the key.`` |
| `neutral_literal` | `secret` | 471 | a random token in a literal with no secret word: `const BODY: &str = "…";` (Rust), `const body = "…";` (JS), `BODY = "…"` (Python), `"value": "…",`, `value: …` (YAML), `value = "…"` (TOML), `export UPSTREAM_REF=…` |
| `password_text` | `secret` | 415 | a password with symbols in prose: `pw …`, `log in with … and change it` |
| `command_line` | `secret` | 294 | a token on a command line: `curl -H "X-Auth: …"`, `curl "…?key=…"` |
| `password_command` | `secret` | 2 | a password on a shell command line (`mysql -p…`, `sshpass -p …`): planted only in shell files and CI logs |

The 1,911 positives are 1,911 distinct values.

Entropy findings dropped, never written (the first rule that applies, in this order), by repository:

| Rule | spectra | simee | `kaeawc` | Others | All | Why |
| --- | --: | --: | --: | --: | --: | --- |
| `too_large` | 0 | 0 | 2 | 2 | 4 | the document is over erk's 64 MiB input limit |
| `other_detector` | 4 | 3 | 2 | 250 | 259 | a format, context or known-secret finding of erk overlaps the value or its context |
| `private_key` | 0 | 1 | 9 | 231 | 241 | the value is in a PEM `PRIVATE KEY` block, or a line of one is in its context (erk's `private-key-block` misses short keys) |
| `may_be_live` | 736 | 19 | 3,739 | 6,875 | 11,369 | a word of its line, or of one of the two lines before it, calls it a secret or a key (tot's secret, qualifier and key words); named on stderr by repository and file only |
| `near_may_be_live` | 7 | 0 | 0 | 973 | 980 | its context holds a value that may be live |
| `shared_with_erk` | 0 | 2 | 3 | 1 | 6 | its file or value is also on erk's side (above) |
| `vendored` | 0 | 0 | 0 | 2,319 | 2,319 | its file is a vendored library, a minified file or a source map (`vendor/`, `third_party/`, `node_modules/`, `*.min.js`, `*.js.map`, …) |
| `person` | 3 | 2 | 0 | 3,192 | 3,197 | its context or file names a person (below) |
| `not_utf8` | 42 | 0 | 0 | 802 | 844 | the 256-byte cut splits a UTF-8 character, or the context is not UTF-8 (`meta` must be text) |
| `duplicate` | 183 | 12 | 12 | 30,268 | 30,475 | the same value with the same surrounding text was written already: a value on an unchanged line shows again in later diffs |
| `value_cap` | 88 | 40 | 0 | 9,121 | 9,249 | over 4 examples of one value in the repository |
| `file_cap` | 520 | 2 | 0 | 61,016 | 61,538 | over 20 examples of one file |
| `repo_cap` | 87 | 6 | 0 | 425 | 518 | over the repository's 200 examples of the label |

**The line before.** In 1.0.0 a value was "may be live" only when its own line named a secret, so
a secret named on one line and given on the next (`"--token",`, then the value) was kept as a
harmless example. Now the two lines before count too. On spectra alone this drops 218 of 1.0.0's
1,113 negatives (`may_be_live` 51 → 736), mostly in JSON test cases whose line before says `auth`.

The script found 11,708 values that may be live; all are dropped, and their values were not read.
`--review` lists where they are: that is for the owner ([#125](https://github.com/tinkworks/tot/issues/125)), not for
this file.

**Positives.** For each negative a document gives, after the limits, the script plants one
secret in a copy of that document: a line from the family's templates in the syntax at a line start
the stream picks (in a diff's hunk, that file's syntax with `+` and the line's indent; elsewhere in a
commit, prose indented four spaces; in a CI log, shell after the line's timestamp). The value is a SHA-512 stream of the seed
`tot-secret-real-text-v1`, the document and the index: alphanumeric or base64url tokens of 20 to
64 bytes (never 40), or passwords of 12 to 24 bytes of letters, digits and `!#$%&*?@^~` with one
of those symbols put at each of two stream-chosen places. Lines planted in one
copy are at least 1,024 bytes apart, so no context holds two. A planted secret is kept only when erk
reports exactly its bytes as `high-entropy`, and the rules above pass over its context. Of 3,263
planted, 1,911 were kept; dropped: 495 not flagged, 416 near a person, 183 near a value that may be live,
160 whose context is not UTF-8, 68 near another detector's finding, 11 in a vendored file, 8 near a private
key, 7 in or near a file erk's side also has and 4 flagged as another span.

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

- **Mostly diffs.** 3,224 of the negatives are from `git log -p`; docs and lockfiles give 39.
- **Certificates.** 603 negatives are lines of 64 base64 characters, most of them of certificates in
  tests. A line of a private key looks the same, so a model must not learn to drop them
  ([the recipe](../../docs/recipes/secret.md#private-keys)).
- **Popular repositories.** Others' are the most starred ones, 1 to 30 MiB: not what a small or a private
  repository holds.
- **More negatives than positives**: 3,263 and 1,911. Weigh the labels, or read rates by label.
- **Lengths differ by label.** 99 negatives are 256 bytes or longer (up to 4,364) and no
  positive is longer than 64: a model can learn length here, and that would be wrong.
- **As erk's whole-input scan reads a diff.** In `git log -p` the `+`, `-` or space of a diff line
  is in the text, and on a line that starts with a base64 value the marker is part of the token erk
  reports (`-MIIB…`). erk's `--diff` mode strips markers; this set is `erk scan --json`.
- **Read by tot's tools only when asked.** It is `synthetic: false`: `tot eval` and the
  `extract_features` example read it with `--allow-real`, from outside every repository, and
  refuse it without ([datasets.md](../../docs/datasets.md#datasets-built-locally)). `tot gate`
  always refuses it.
- **No threshold.** The operating point is [#13](https://github.com/tinkworks/tot/issues/13).

## Rebuilding it

```bash
python3 -I tools/datasets/gen_secret_real_text.py --work DIR OUT [--sources FILE] [--review] [--erk-state-dir STORE]
```

`--work` caches the clones, the run logs and the erk build (1.8 GB here, with the clones of `unseen.tsv`); `--work` and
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

`--sources` builds from another list. [`unseen.tsv`](unseen.tsv) is one: 52 repositories no model is trained
on, to test one on ([the recipe](../../docs/recipes/secret.md#on-real-text)). [`fresh.tsv`](fresh.tsv) is another, of 104:
used once, when string features version 4 and its model were finished.

## Changing it

The list is [`sources.tsv`](sources.tsv); the rules, bounds, templates and seed are constants at the
top of the script. Any change to one of them, or a new erk, is a new version: bump `VERSION` and
`CREATED`, rebuild, and update this datasheet's id and every count from the script's output.
