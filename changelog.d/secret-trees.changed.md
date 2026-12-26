- `models/secret.json` is now a tree model, trained on strings from public repositories as well as synthetic
  examples (`docs/recipes/secret.md`). On 52 repositories it was not trained on, it keeps 85% of the harmless
  strings that erk flags, at erk's threshold, where the linear model kept 97%. It keeps lines of private keys
  in a diff, and random tokens of 65 to 512 bytes, of which the linear model suppressed over half. Its id is new, and a decision takes about 5 µs instead of 1.4 µs. An older tot library
  refuses it: update tot along with the model.
