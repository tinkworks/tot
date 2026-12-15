- tot has its own model format: one JSON file per linear model or tree ensemble, refused unless it
  matches a recorded `sha256:` id, and evaluated to the same raw margin on every platform with an
  explanation (each feature's contribution, or each tree's path). A required `input_precision`
  (`"f32"` or `"f64"`) says whether inputs are rounded to `f32` first, as XGBoost does. See
  `docs/model-format.md`.
- JSON numbers now read back to exactly the `f64` they were written from, everywhere in tot (some,
  such as `9.482750634371179e-48`, used to read back slightly off). A unique job whose arguments
  hold such a number gets a different unique key after the upgrade, so one duplicate of a job
  enqueued before it can get through.
