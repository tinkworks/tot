- The secret classifier no longer scores long tokens as not secrets: random and JWT-shaped
  tokens of 1 to 4 KiB now score 0.99 to 1.00 on average, where erk's default policy suppressed
  them from about 800 bytes, and short random tokens in a quoted literal with no secret word
  score 0.67 to 0.88 (0.25 to 0.41 before). The `secret-vs-not` dataset (1.1.0) has long secrets,
  short quoted tokens, quoted hex and long non-secrets (lockfile and SRI hashes, base64 data,
  UUID lists, data URIs), and `tot eval --slice length` reports recall by length. Every value
  now depends on the generator's seed, so `--seed` writes a held-out set that shares no value
  with it.
