- The secret classifier no longer scores long tokens as not secrets: random and JWT-shaped
  tokens of 1 to 4 KiB now score 0.93 to 0.99 on average, where erk's default policy suppressed
  them from about 800 bytes. The `secret-vs-not` dataset (1.1.0) has long secrets and long
  non-secrets (lockfile and SRI hashes, base64 data, UUID lists, data URIs), and
  `tot eval --slice length` reports recall by length.
