- `tot_model::features` turns a candidate string and its context (the key or variable name, the
  text before it, the file path, the surrounding text) into a fixed, named, versioned feature
  vector for the secret classifier: length, character classes, entropy over bytes, hex and base64,
  bigram ratios, secret-like names, file kinds, known provider prefixes, and hex, base64, JWT,
  UUID and PEM shapes. Any bytes are accepted, input is capped, and the same input gives the same
  bits on every platform. `tot_model::math::ln` is tot's own logarithm. See `docs/features.md`.
- `tot_model::features::fits` checks that a model reads this feature set and returns a
  `StringModel`, which scores only extracted features (or a `Candidate`: the value and its
  context), so a model trained on other features cannot score them.
