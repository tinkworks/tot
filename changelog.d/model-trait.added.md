- Every tot model now answers through one `Model` trait: typed features in, a `Decision` out. A
  decision always carries its explanation (each feature's contribution, or each tree's path), its
  margin is that explanation's exact sum, and `drivers(k)` ranks the features that drove it, 8 by
  default. See `docs/explanations.md`.
