- `tot_model::classify`: the pure, sync `Classifier::classify(candidate, context) -> Decision`
  library seam for host scanners, with the bounded `Context::around` helper, calibrated score and
  confidence, explanation terms summing to the raw margin, static errors, docs and a runnable
  example (`apps/tot/examples/classify.rs`).
