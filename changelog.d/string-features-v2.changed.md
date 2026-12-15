- String features are version 2 (`tot-string-features-v2`): an `sk-` value now needs a
  mixed-case body with a digit and no hyphen runs to count as a provider prefix, so slugs like
  `sk-scikit-learn-2024-04-01-release-notes` no longer match; `.pgpass`, `.kube/config` and
  `*.tfstate.backup` count as env files; `rk_test_`, `ya29.` and `xoxs-` are known prefixes;
  and names like `max_tokens` and `TOKEN_TTL` no longer count as secret words. Models trained
  on version 1 features no longer fit.
