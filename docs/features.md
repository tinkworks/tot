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

## The features (version 2)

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
rarity table can come in a later version, trained from #9.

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

`VERSION` is 2. A model trained on these features names them as its `feature_names`, in order, and
records `"features": "tot-string-features-v2"` (`META_KEY`, `TAG`) in its `meta`; `fits(model)`
checks both, since a feature can change meaning without changing its name. Any change to a name,
the order, a list, a cap, an alphabet, a threshold or a computation is a new version, and a model
trained on the old one no longer fits.

Two tests hold this. `the_spec_is_pinned` hashes one canonical description of every input that sets
a value: the tag, the names in order, the caps, every word, file and prefix list, the alphabets
and the thresholds; its failure says to bump the version. `features::bit_exact` pins the
computations on its fifteen fixed inputs: it compares every value, bit for bit, with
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
  nothing but `len_truncated` and `utf8_valid`.
- The `string_features` fuzz target ([fuzzing.md](fuzzing.md)).

## Not here

The command that loads a dataset and a model and reports the metrics is `tot eval`
([evals.md](evals.md#tot-eval)). The dataset is
[#9](https://github.com/tinkworks/tot/issues/9) and the threshold policy
[#13](https://github.com/tinkworks/tot/issues/13).
