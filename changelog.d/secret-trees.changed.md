- `models/secret.json` is now a tree model, trained on strings from public repositories as well as synthetic
  examples (`docs/recipes/secret.md`). Of harmless strings from real text that erk flags, models trained this
  way keep 74.6% at erk's threshold, where the linear model kept 88.8%, and they find 99.2% of the secrets
  (99.7% before). Its id is new, and a decision takes about 5 µs instead of 1.4 µs. An older tot library
  refuses it: update tot along with the model.
- `tot_model::classify::Classifier` reads tree models too, and gives each feature's share of the margin.
  `ClassifyError::UnsupportedModel` is gone.
