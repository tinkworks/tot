# String features

The secret classifier ([#10](https://github.com/tinkworks/tot/issues/10), for erk) reads numbers,
not text. `tot_model::features` (`crates/tot-model/src/features.rs`) turns a candidate string and
where it was found into a fixed, named, versioned feature vector that a `LoadedModel`
([model-format.md](model-format.md)) takes as its input and that an explanation
([explanations.md](explanations.md)) lists by name. Datasets store the text, not the features
([datasets.md](datasets.md)): the features are derived here, the same way at training and at run
time.

```rust
use tot_model::features::{Context, extract, fits};

let model = fits(loaded)?;             // Err(Unfit) unless the model reads this feature set
let ctx = Context::new().name(b"AWS_ACCESS_KEY_ID").prefix(b"aws_access_key_id = \"").path(b".env");
let decision = model.evaluate(&extract(b"AKIAIOSFODNN7EXAMPLE", &ctx))?;
```

`fits` is the only way to get a `StringModel`, and a `StringModel` scores only `Features`, which
only `extract` makes, so a model trained on other features, or on another version of these, cannot
score them. It also implements `Model` with a `Candidate` (the value and its context, copied up to
the caps) as its input. A bare `LoadedModel` still takes any `&[f64]` of the right length; that is
for models that are not string models.

## Input and caps

The value and each context field are bytes: valid UTF-8 or not, any length. Each is cut to its cap
before it is read, so the work is linear in at most about 10 KiB plus one 8 KiB table, whatever
the caller passes.

| Field | What it is | Read |
| --- | --- | --- |
| value | the candidate string | the first 4096 bytes (`MAX_VALUE`); `len_truncated` says it was cut |
| `name` | the key or variable name it is assigned to (`api_key`, `"password"`) | the first 256 bytes |
| `prefix` | the text on its line just before it (`Authorization: Bearer `) | the last 256 bytes |
| `path` | the file's path, `/` or `\` separated | the last 1024 bytes |
| `surrounding` | the text around it, a few lines either side | the first 4096 bytes |

Every feature of the value describes the bytes read, not the bytes passed. A value cut inside a
UTF-8 character still counts as valid UTF-8.

### Context in a dataset

A dataset example ([datasets.md](datasets.md#feature-context)) carries the value in `input` and
the context in four reserved `meta` keys with the field names above: `name`, `prefix`, `path` and
`surrounding`. A missing key is an empty field, so an example with no `meta` is scored on the
value alone. Each is read as its UTF-8 bytes and cut to the cap above. `tot eval`
([evals.md](evals.md#tot-eval)) builds the `Context` this way; a training recipe must too, so a
model sees the same features at training and at run time.

## The features (version 4)

Every value is finite and at least 0; flags are 0 or 1; ratios and shares are at most 1. A ratio
whose denominator is 0 is 0.

| Names | Meaning |
| --- | --- |
| `len_bytes`, `len_truncated` | bytes read; 1 if the value was longer than the cap |
| `count_*`, `ratio_*` for `upper`, `lower`, `digit`, `symbol`, `space`, `control`, `non_ascii` | bytes of each class, and their share of `len_bytes`. `symbol` is printable ASCII punctuation, `space` is `\t \n \v \f \r` and space, `control` the other bytes below `0x20` and `0x7f`, `non_ascii` every byte from `0x80` |
| `class_kinds` | how many of upper, lower, digit and symbol occur (0 to 4) |
| `utf8_valid` | 1 if the bytes read are UTF-8 |
| `entropy_bytes`, `entropy_bytes_share` | Shannon entropy over the bytes, in bits per byte, and its share of `log2(min(n, 256))` |
| `entropy_hex`, `entropy_hex_share` | the same over the hex digits only, case-folded, of `log2(min(n, 16))` |
| `entropy_base64`, `entropy_base64_share` | the same over the bytes in `A-Za-z0-9+/-_` only, of `log2(min(n, 64))` |
| `bigram_distinct_ratio` | distinct adjacent byte pairs over all pairs (`len_bytes - 1`) |
| `bigram_repeat_ratio` | pairs of the same byte (`aa`) over all pairs |
| `bigram_sequential_ratio` | pairs of letters or digits next to each other in ASCII, either way (`ab`, `cb`, `12`), over all pairs |
| `bigram_class_change_ratio` | pairs whose two bytes are of different classes over all pairs |
| `vowel_ratio` | `aeiou` (either case) over letters |
| `name_present` | the name is not empty |
| `name_secret_word`, `prefix_secret_word`, `surrounding_secret_word` | a word of the name, the prefix or the surrounding text calls the value a secret ([Words](#words)) |
| `name_key_word` | a word of the name is `key` or `keys` (a key, secret or not: `primary_key`), or a qualifier or secret word run together with one (`privkey`) |
| `name_benign_word` | a word of the name calls it something not secret: a digest, an id, an example |
| `prefix_assignment` | the prefix ends in `=`, `:` or `=>`, then optional blanks and quotes |
| `prefix_auth_scheme` | the prefix ends in `Bearer`, `Basic` or `Token` and a blank |
| `prefix_quote` | the prefix ends in `"`, `'` or `` ` `` |
| `path_present` | the path is not empty |
| `file_env`, `file_lock`, `file_key`, `file_config`, `file_code`, `file_doc` | what the file is, by its name: the first that applies, in this order, or none. `env` is a file that holds secrets by design: `.env`, `.env.*`, `*.env`, `.envrc`, the credential stores `.npmrc`, `.netrc` (`_netrc`), `.pgpass`, `.pypirc`, `.git-credentials`, `.aws/credentials` and `.kube/config`, and Terraform state (`*.tfstate`, `*.tfstate.backup`). A `.pub` file is never a key file (`id_rsa.pub`) |
| `file_test_path` | a word of the path, split like a name (`FooTest.java` is `Foo` `Test` `java`), marks test or example data (`tests`, `fixtures`, `examples`, `testdata`, …) |
| `provider_prefix` | the value starts with a known provider's key prefix (`AKIA`, `ghp_`, `rk_test_`, `xoxb-`, `xoxs-`, `ya29.`, `sk_live_`, …) and is longer than it. `sk-`, which also starts words (`sk-learn`), needs at least 32 bytes after it, all base64url, with a digit, an upper-case and a lower-case letter, and no hyphen runs |
| `format_hex` | every byte is a hex digit |
| `format_base64`, `format_base64url` | a body over `A-Za-z0-9` and `+/` (or `-_`), then up to two `=`; padded, the length is a multiple of 4, unpadded, the body's length is not one more than one |
| `format_jwt` | three unpadded base64url parts joined by `.`, each of a length base64 can have; the header starts with `eyJ` and decodes to a JSON object, the payload has at least 3 bytes (`e30` is `{}`), the signature may be empty |
| `format_uuid` | 8-4-4-4-12 hex digits |
| `format_pem`, `format_pem_private` | the value holds `-----BEGIN <label>-----` with a label that is not empty or blank; that label contains `PRIVATE` |
| `value_word_ratio`, `value_word_longest` | how much of the value reads as words, as a share of its bytes, and its longest word: a run of 3 or more letters, cut at case changes, with a vowel (`y` is one here) and at most 4 consonants in a row |
| `value_part_longest_ratio` | the longest part between any of ``-_./:@+=,``, as a share of the bytes |
| `value_separator_ratio` | the share of the bytes that are one of `-_./:` |
| `value_named_digest` | the value is a digest that is named and as long as its name says, in hex or base64: MD5, SHA-1, SHA-2 or go.sum's `h1`, named at its start (`sha512-…`) or at the end of the prefix (`"sha256": "`). A name alone is not enough: a token after `sha256:` is still a token |
| `value_url_password` | the value holds a URL with a password (`postgres://user:pw@host`), or is where the prefix's URL has one (`postgres://user:`). A port is not one |
| `value_letters_per_token` | how many letters a token of the value's letters has: 1 for letters that make no token of the list, more for words and names ([Letter tokens](#letter-tokens)). 0 with no letters |

The `value_*` features skip one `+` or `-` at the start of the value, the mark of a diff's line. The first 54
features are version 2 and the first 60 version 3, unchanged.

The order is `NAMES` in the code. The word, file and prefix lists are sorted constants beside it,
one entry a line.

### Entropy

`H = -sum(p * ln p) / ln 2` over the symbols that occur, in symbol order, with `p = count / n`. `ln`
is `tot_model::math::ln`, fdlibm's `e_log.c` built from `+`, `-`, `*`, `/` and bit operations,
within 1 ulp of the exact value, like tot's `exp` ([evals.md](evals.md)): the platform's `ln`
differs between math libraries in the last bit. One symbol gives exactly 0 (`ln 1` is exactly 0);
`aabb` gives exactly 1. The share divides by the most `n` symbols over the charset can have, so a
short token is not penalized for being short (as erk's entropy detector,
[tinkworks/erk#50](https://github.com/tinkworks/erk/pull/50), reads it), and is capped
at 1 against rounding.

### Bigrams

The bigram features measure against the value itself, not against a table of how common each pair
is in text or code. A rarity table would need a corpus, its provenance and license, and its own
version, and it would stand for one language; the dataset that could supply one is
[#9](https://github.com/tinkworks/tot/issues/9). The four ratios need no data and separate what the
entropy alone confuses: random tokens have nearly all pairs distinct and change class often;
alphabets and counters (`abcdef…`, `0123…`) have high entropy but sequential pairs; padding and
repeats lower the distinct ratio; words and identifiers change class rarely and have vowels. A
rarity table can come in a later version, trained from #9. (Version 4 has one, of longer pieces and made
from other text: the next section.)

### Letter tokens

Words and names are made of the pieces that text is made of, and random letters are not. The value's runs
of ASCII letters are cut into tokens by byte pair encoding: a run starts as one token a letter, the two
neighbors that together are the earliest token of a fixed list become one (the first such pair, if there are
more), and so on until no two neighbors make a token. `getElementName` is `get`, `Element` without its
`E`, `ame` and the two capitals alone:
14 letters in 5 tokens, 2.8 a token. `qXzKwVjJ` is 8 tokens, 1 a token.

Digits and symbols are no part of it: they end a run, and other features count them. The first 256 bytes of the
value are cut (`MAX_TOKENIZED`), and a run of more than 32 letters as runs of 32 (`MAX_LETTER_RUN`), since the time is
quadratic in a run. How many letters a token of random text has depends on its case and its length, so the feature is
no rule by itself. The trees have those numbers too.

The list is `crates/tot-model/src/features/letter_tokens.txt`: 2,000 tokens of 2 to 10 letters, 11 KB. It is learned
from the source of Rust 1.99.1's standard library, without other people's crates, and from the Rust project's books (both
`MIT OR Apache-2.0`), and holds pieces of words that are frequent there, in no text's order. Counts are integers and ties go
by byte order, so the same text gives the same list:

```bash
rustup component add --toolchain 1.99.1 rust-src rust-docs
python3 -I tools/features/gen_letter_tokens.py "$(rustc +1.99.1 --print sysroot)" crates/tot-model/src/features/letter_tokens.txt
```

The script refuses text whose runs of letters are not those it was made from. CI does not run it, as it has no `rust-docs`.
Another Rust version is no reason to make the list again: another list is another version of the features.

### Words

A name or text is cut into words at every byte that is not an ASCII letter or digit and at case
changes (`apiKey` is `api` `Key`; `APIKey` is `API` `Key`; `sha256Hash` is `sha256` `Hash`). A
word is looked up ignoring ASCII case, as it is and without trailing digits (`Key2` is `Key`).

A word is a secret word if it is one (`password`, `token`, `secret`, …), or if it is a qualifier
(`access`, `api`, `private`, `priv`, `client`, …) or a secret word run together with a secret or
key word (`SECRETKEY`, `accesstoken`, `privkey`). A pair of adjacent words joined is looked up the
same way (`api` `Key2` is `apikey`, `private_key` is `privatekey`). Otherwise whole words only:
`tokenizer`, `bypass`, `keyboard`, `monkey` and `author` match nothing, and `primary_key` and
`public_key` are keys, not secrets. Words longer than 32 bytes match nothing. A secret word right
after `max` or right before `ttl`, `count` or `limit` does not count: `max_tokens`, `TOKEN_TTL`
and `token_count` are settings, not secrets.

## Versions

`VERSION` is 4. A model trained on these features names them as its `feature_names`, in order, and
records `"features": "tot-string-features-v4"` (`META_KEY`, `TAG`) in its `meta`; `fits(model)`
checks both, since a feature can change meaning without changing its name. A model of version 2 or 3
fits too: a version only adds features at the end, and the model reads the 54 or 60 before them (`names_of`). A
test compares those with the bits that each version had. Any change to a name,
the order, a list, a cap, an alphabet, a threshold or a computation is a new version, and a model
trained on the old one no longer fits.

Two tests hold this. `the_spec_is_pinned` hashes one canonical description of every input that sets
a value: the tag, the names in order, the caps, every word, file and prefix list, the hash of the letter tokens, the alphabets
and the thresholds; its failure says to bump the version. `features::bit_exact` pins the
computations on its twenty fixed inputs: it compares every value, bit for bit, with
`crates/tot-model/tests/golden/feature-bits.txt`, whose hash is pinned too, and CI runs it on
x86 and ARM Linux, 32-bit x86 and macOS arm64, with the model margins
([ci.md](ci.md)). The cases reach the list rules and the matcher branches named in the module,
including a PEM label of only tabs, a word of exactly 32 bytes and a camel-case test path with no
`test` segment. The one branch no input can tell apart — a JWT header decoding to a JSON value
that is not an object, which the `eyJ` start already forces to begin `{"` — is pinned by a unit
test on `json_object` itself, and the word-list lookups by one against a linear scan. The module
docs say how to regenerate both pins for a deliberate change.

## Tests

- Unit tests (`features/tests.rs`): values worked out by hand for each group.
- Property tests (`features/props.rs`): arbitrary bytes in every field, and values assembled from
  pieces that reach the word, file and format rules, never panic, give one finite, non-negative
  value per name (ratios and shares at most 1), and the same bits twice; bytes past the cap change
  nothing but `len_truncated` and `utf8_valid`. Values made of tokens of the list, whole, reversed and in capitals, are
  cut as a plain search of the list for each join cuts them (`features/plain.rs`).
- The `string_features` fuzz target ([fuzzing.md](fuzzing.md)).

## Records

Models that read structured inputs, not text (test selection #102, flaky-or-real triage, culprit
ranking #112, release timing, reviewer ranking and the others blocked on
[#100](https://github.com/tinkworks/tot/issues/100)), read a record: named, typed values under a
versioned schema ([datasets.md](datasets.md#records) specifies both). `tot_model::record`
(`crates/tot-model/src/record.rs`) turns a record into the model's numbers, the same way at
training and at run time:

```rust
use tot_model::record::{Record, Value, extract, fits};

let model = fits(loaded, &schema)?;    // Err(Unfit) unless the model was trained on this schema and version
let record = Record::new().with("rerun_passed", Value::Bool(true)).with("os", Value::Category("linux".into()));
let decision = model.evaluate(&extract(&schema, &record)?)?;   // or model.decide(&record)
```

`extract` checks the record against the schema first ([datasets.md](datasets.md#records)) and
names the field that doesn't fit. A `RecordModel` scores only `Features` extracted under its own
schema (`EvalError::OtherSchema` otherwise), and implements `Model` with a `Record` as its input.

### The features

Each field gives its features in schema order; their names are the model's `feature_names`
(`record::feature_names`):

| Field | Features | Value |
| --- | --- | --- |
| `number` | `<field>` | the number |
| `bool` | `<field>` | 1 or 0 |
| `category`, `ordinal` | `<field>` | the value's position in `values`, from 0 |
| `category`, `one_hot` | `<field>=<value>` for each value | 1 for the record's value, 0 for the others |
| `paths` | `<field>:<prefix>` for each prefix | 1 if a path of the set starts with the prefix (bytes, so end a directory's prefix in `/`), 0 if none does |

A field name can't hold `=` or `:`, so a feature's name says which field it is.

### Missing values

A field the record leaves out reads as its schema `default` when the field has one. When it has
none it reads as NaN, in every feature of the field: a tree sends NaN down each split's `missing`
side ([model-format.md](model-format.md#evaluation)), which the trainer chose. A linear model has
no rule for a missing value, so `fits` refuses a linear model for a schema with a field that has no
default (`Unfit::NoDefault`, naming the field). An empty path set is not missing: every prefix
reads 0.

### Versions

A model trained on a schema records in its `meta` (`record::meta`):

| Key | Value |
| --- | --- |
| `features` | `tot-record:<schema name>/v<version>` (`Schema::tag`) |
| `record_fields` | one digest per field, in order, comma-separated: the first 12 hex digits of the SHA-256 of the field's canonical JSON (`Schema::field_digests`) |

`features` is the key the string features use, so a string model never fits a schema and a record
model never fits the string features. `fits(model, schema)` reads the model's fields from its
feature names and `record_fields`, and refuses, in this order: a model with no record schema
(`NotRecord`); the first field of the given schema that the model lacks (`added`) or has written
differently (`changed`: type, values or their order, encoding, prefixes, max, default), then one
the schema lacks (`removed`), then one at another position (`moved`), each an `Unfit::Field` whose
message names the field and both tags:

```text
field `os` was changed: the model was trained on tot-record:flaky_or_real/v1, the records are tot-record:flaky_or_real/v2
```

Then the same fields under another name or version (`Unfit::Version`), and feature names that
don't follow from the schema (`Unfit::Name`). Any change to a field is a new `version`; the
digests catch an edit that kept the version too. A model's `meta` value is at most 1024 bytes, so
the digests are short and a schema has at most 64 fields (64 × 13 bytes). A model that needs more
fields should store the digests another way, not raise the `meta` limit. A schema's full identity,
for datasets, is its `id`, the SHA-256 of `tot-record-schema-v1`, `\n` and its canonical form.

### Trust signals (#19)

They stay out of this change. #19 asks for the list of signals a trust score may use and the ones
it must never use; that list is the owner's decision and doesn't exist yet, so there is nothing to
port. When it is decided, it should be a record schema: its counts, ages and rates are `number`
fields and its levels `ordinal` categories, and its "never a feature" rule is a check over a
schema's field names, which this format makes possible because every feature is named and
versioned. The hosted mek's weights and thresholds still never enter this repository.

### Tests

- `tot-core` `record` (unit and property tests): schemas and records parse or are refused with the
  field named, round-trip through their canonical forms, and the schema id is pinned.
- `tot-core` `dataset`: a dataset of records loads under a pinned id, its records are normalized
  before hashing (a property test: equal datasets have equal ids, one changed value another), and
  a dataset without a schema keeps its header.
- `tot-model` `record/tests.rs`: features worked out by hand, missing values as default or NaN, a
  tree's `missing` branch, every refusal of `fits`, and a property test that any fitting record gives
  one value per name, NaN exactly where a field is missing without a default.
- End-to-end: the committed record dataset loads under its pin, `tot eval` scores the committed
  record model on it, and the model is refused for the same records under a v2 schema with the
  field named; secret-vs-not keeps its published id.
- The `record_parse` and `record_fits` fuzz targets ([fuzzing.md](fuzzing.md)).

## Text

Models that read prose (the spam model of [#15](https://github.com/tinkworks/tot/issues/15): issue
and request bodies) read a text as a TF-IDF vector over its words and character n-grams.
`tot_model::text` (`crates/tot-model/src/text.rs`) defines it, [#128](https://github.com/tinkworks/tot/issues/128).
The vocabulary and the IDF weights are in the model file (a format-2 model,
[model-format.md](model-format.md#text-models)), so a trainer chooses them and nothing but Rust
runs to score a text:

```rust
use tot_model::text::fits;

let model = fits(loaded)?;                       // Err(Unfit) unless the model reads these features
let decision = model.evaluate(body.as_bytes())?; // Err(NotUtf8) or Err(NoKnownTerms): not scored
let drivers = decision.drivers(8);               // the terms that moved the score, by name
```

There are two versions, and a model names its own by tag: version 1, `tot-text-features-v1`, and
[version 2](#version-2), `tot-text-features-v2+unicode-16.0`, which adds one step to version 1's
normalization. Every rule below is fixed by the version: the model file supplies only the vocabulary,
the IDFs and the weights.

### Reading

- **A byte limit.** The first 16,384 bytes (`MAX_TEXT`) are read; the rest is not, whatever it
  holds. If the limit cuts a character, the part of it that was read is dropped. `truncated()` says
  bytes were left.
- **UTF-8 or nothing.** The part read must be UTF-8. If it is not, the text is refused
  (`EvalError::NotUtf8`, with the first bad byte's offset), never scored with its bad bytes
  replaced.

### Normalization

Each code point, in order:

1. Removed: U+00AD (soft hyphen), U+200B, U+200C, U+200D (zero-width space, non-joiner, joiner),
   U+2060 (word joiner) and U+FEFF (byte order mark). `fr\u{200b}ee` is `free`.
2. Read as a space: the ASCII space, every control (U+0000 to U+001F and U+007F to U+009F, so tab,
   CR and LF too), and Unicode's other `White_Space` code points, fixed as a list: U+0085, U+00A0,
   U+1680, U+2000 to U+200A, U+2028, U+2029, U+202F, U+205F and U+3000.
3. ASCII letters `A` to `Z` become `a` to `z`.
4. Every other code point stays as it is.

Version 1 has no Unicode normalization (no NFC or NFKC) and no Unicode case mapping: `Été` stays
`Été` and fullwidth `ＦＲＥＥ` is not `free`. Both need Unicode's tables, which change between
Unicode versions, so a term could change without a new feature version. Version 2 has both, with the
Unicode version in its tag.

### Version 2

After the four steps above, each line is put in NFKC
([UAX #15](https://www.unicode.org/reports/tr15/)), then case-folded (Unicode's full case folding,
without the Turkic rules), then put in NFKC again, as folding can leave a letter and a mark that
compose. Fullwidth `ＦＲＥＥ`, mathematical bold `𝐅𝐫𝐞𝐞` and circled `ⓕⓡⓔⓔ` are `free`, `É` is `é`
whether it is one code point or two, and `Straße` is `strasse`
([#167](https://github.com/tinkworks/tot/issues/167)).

- **One Unicode version.** The tables are Unicode 16.0's, and the tag says so. They come from
  `unicode-normalization` 0.1.24 and `caseless` 0.2.2, both pinned exactly: later releases of the first
  have the tables of 17.0 and 18.0, and the second has 16.0's only. Tables of another version are
  another tag. Tests fail if either crate's Unicode version is not the tag's, and if any code point's
  normalization changes.
- **Unassigned code points stay as they are.** Unicode 16.0 has no mapping for a code point it does not
  assign. A later version may add one, so a text with such a code point can have other terms under a
  later tag, but never under this one. Refusing the text instead would refuse any that holds a character
  newer than the tables.
- **What sees the result.** URLs, hosts, words, n-grams and their caps: `ｈｔｔｐｓ：／／ｓｈｏｐ．ｅｘａｍｐｌｅ`
  is a URL on `shop.example`. Code fences are found before it, as in version 1, since Markdown does not read
  fullwidth backticks as a fence.
- **Not covered:** letters of another script that look the same (Cyrillic `е` in `frее`). That needs
  the confusables of UTS #39, a separate and larger step.

**Compared with version 1**, on the only prose set in the repository, `datasets/moderation`, with ten
models per version, each scored on sentences it was not trained on (2026-12-25, threshold 0, the
recipe `models/recipes/text.example.json`). "Disguised" is every held-out text, ordinary or unwanted,
rewritten by the script; the training texts are as written.

| Held-out texts | Unwanted caught, of 160: v1 | v2 | Ordinary flagged, of 240: v1 | v2 | No known term: v1 | v2 |
| --- | --- | --- | --- | --- | --- | --- |
| As written | 110 | 110 | 3 | 3 | 0 | 0 |
| All capitals | 110 | 110 | 3 | 3 | 0 | 0 |
| Disguised in fullwidth letters | 0 | 110 | 0 | 3 | 400 | 0 |
| Disguised in mathematical bold | 0 | 110 | 2 | 3 | 177 | 0 |

```bash
python3 -I tools/datasets/compare_text_features.py target/release/tot /tmp/compare
```

As written, the versions differ in the terms of 4 of the 400 texts, two in Russian (capitals) and two in
Chinese (a fullwidth comma becomes `,`, which separates words), so that row says only that version 2 costs
nothing there. The disguised rows show what it is for, not how often spammers do this: the
set is made up and has no such text. Version 2 is slower ([X3](benchmarks.md#text-features)). Which
version the spam model uses is decided when it is trained
([#15](https://github.com/tinkworks/tot/issues/15)); the example recipe stays on version 1.

### Markdown, URLs and code blocks

The text is read line by line (lines end at LF, CR or both).

- **Code fences.** A line with at most 3 spaces, then at least 3 backticks or at least 3 tildes,
  is a fence line, whatever follows (an info string such as `rust`), except that a line of
  backticks with another backtick after them is inline code, not a fence (CommonMark 4.5). Each
  fence line counts one `m:code_fence` and is replaced by a space, its info string with it. The
  lines between fences are text like any other.
- **URLs.** After normalization, `http://`, `https://` or `www.` starts a URL unless the code point
  before it is an ASCII letter or digit (`foohttp://` is not one). The URL runs to a space, the end
  of the line, or one of `"` `'` `(` `)` `<` `>` `[` `]` `` ` `` `{` `}`, so a Markdown link's
  `)` ends it. Each URL counts one `m:url` and is replaced by a space; its words and characters are
  not terms of the text. Its host is a term `h:<host>`: after a leading `http://` or `https://` and
  any `user@`, before the first `/`, `?`, `#` or `:`, with a leading `www.` and trailing ASCII
  punctuation removed, if it is 1 to 253 bytes. `https://User@WWW.Example.com.:8080/p` gives `h:example.com`.
- **Other Markdown** (`#`, `*`, `_`, `>`, list markers, link brackets, inline backticks) is not
  parsed. Its characters separate words and appear in n-grams like any other punctuation.

What is left, every run of spaces as one space, with one space added before and after, is the
**normalized text**. A text with nothing left has none.

### Terms

Each term is a string with a prefix that says its kind, and is a feature name in the model:

| Term | What it is |
| --- | --- |
| `w:<word>` | a maximal run of ASCII letters and digits and of non-ASCII code points that are not spaces, in the normalized text, of 1 to 64 bytes (`MAX_WORD`); a longer run is no word term |
| `c:<gram>` | every run of 3, 4 and 5 consecutive code points of the normalized text (`NGRAM_MIN`, `NGRAM_MAX`), spaces included: `ab` is ` ab `, so `c: ab`, `c:ab ` and `c: ab ` |
| `h:<host>` | a URL's host, as above |
| `m:url`, `m:code_fence` | one per URL and one per code fence line |

`tot_model::text::terms_of` lists every term of a text in a version with its count (`terms` is the
same for version 1): what a trainer builds a vocabulary and document frequencies from. `fits` refuses
a model with a feature name its version cannot produce (an upper-case ASCII letter, a 6-code-point
n-gram, an unknown prefix; in version 2, one that is not normalized), since it would never match.

### The vector

For each vocabulary term `i` the text has `tf_i` times, in vocabulary order (the model's feature
order):

1. `x_i = (1 + ln tf_i) * idf_i`: sublinear term frequency, so a term repeated 100 times weighs
   about 5.6 times one seen once, not 100. A term the text lacks is 0.
2. `s = x_i * x_i` summed in increasing `i`, from 0.
3. `x_i / sqrt(s)` is the input: an L2 norm of 1.

`ln` is `tot_model::math::ln` ([Entropy](#entropy)); `sqrt` and `/` are IEEE 754 basic
operations, correctly rounded on every platform, and nothing is fused, so the vector is the same
bits everywhere. A text with no vocabulary term has an all-zero vector; `TextModel::evaluate` refuses
it (`EvalError::NoKnownTerms`): its score would be the bias alone, which says nothing about the
text. `TextFeatures::matched` gives the number of vocabulary terms a text has.

The IDFs come from the trainer, which computes them as it likes (sklearn's smoothed
`ln((1 + n) / (1 + df)) + 1` is a fine choice); the loader takes any IDF from 1e-6 to 1e6.

### Cost

The work is linear in the bytes read: at most 16,384 bytes give at most about 50,000 n-gram terms,
each one lookup in the vocabulary, by a 16-byte key that for nearly every term is the term itself.
In version 2 a code point can become up to 18 (U+FDFA, 3 bytes), so the worst text gives about 300,000.
The vocabulary is at most 32,768 terms ([model-format.md](model-format.md#what-the-loader-refuses)),
and a decision holds one contribution per term. A hostile model file cannot be made for slow lookups:
where a term is kept depends on random numbers made when the model is loaded, which never change a
score, and on average over them a lookup meets at most about one other term.
[X1 and X3](benchmarks.md#text-features) give the time for a 2 KiB body.

### Evaluation

`tot eval` and `tot gate` score a dataset's `input`s with a text model, chosen by its `features` tag
([evals.md](evals.md#tot-eval)).

### Training

`tot train` trains a text model on the vectors this code gives ([training.md](training.md)).
`apps/tot/examples/extract_text_features.rs` prints what a trainer reads, from the same code:
`terms <dataset> [<tag>]` every term of every text with its count (version 1's without a tag), and `vectors <model.json> <dataset>`
each text's vector under a model file's vocabulary and IDFs, for a trainer elsewhere. A text that is
not UTF-8 stops the run, naming the example; a vector with `matched` 0 has to be dropped, as the model
refuses to score it. No text model is in the repository yet ([#15](https://github.com/tinkworks/tot/issues/15)).

### Versions and tests

A text model records its version's tag in its `meta` (`"features": "tot-text-features-v1"`), like the
string features; `fits` checks it and that the model reads its input at `f64`. Any change to a rule above
is a new version. `the_spec_is_pinned` hashes every cap, prefix and list; its failure says to bump
the version. For version 2, `version_2_gives_every_code_point_the_same_normalization` hashes what each
code point becomes, on every platform with the other `bit_exact` tests, and
`both_tables_are_those_of_the_unicode_version_in_the_tag` checks the two crates.

- Unit tests (`text/tests.rs`): terms and values worked out by hand for each rule, every refusal
  of `fits` and of the loader, and drivers named by terms.
- Property tests (`text/props.rs`): on arbitrary bytes and on texts assembled from pieces that
  reach every rule, the tokenizer never panics, refuses only text that is not UTF-8, makes only
  terms `fits` accepts, and gives a vector that is finite, non-negative, of norm 1 or all zeros,
  and the same bits twice; bytes past the limit change nothing.
- `text::bit_exact` pins the vectors and margins of a toy model on six texts, bit for bit, in
  `crates/tot-model/tests/golden/text-bits.txt`; CI runs it on x86 and ARM with the other
  `bit_exact` tests.
- The `text_features` fuzz target ([fuzzing.md](fuzzing.md)).

## Embeddings

Not built yet ([#155](https://github.com/tinkworks/tot/issues/155)). Every feature set above is
computed by rules, with the same bits everywhere. An embedding comes from a model that reads the text,
which [decision 0002](decisions/0002-language-models.md) allows: it runs in Rust, gives the same
vector on one machine and build, and its features are named by the hash of the model that made them
and a version that covers its tokenizer too. The feature sets above don't change.

## Not here

The command that loads a dataset and a model and reports the metrics is `tot eval`
([evals.md](evals.md#tot-eval)); it scores a string model on a dataset of strings and a record
model on a dataset of records. The dataset is
[#9](https://github.com/tinkworks/tot/issues/9) and the threshold policy
[#13](https://github.com/tinkworks/tot/issues/13).
