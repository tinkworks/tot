- `tot train` also trains tree models, by gradient boosting, over string or record features, with
  missing values. On held-out synthetic strings a tree model flags 6 of 400 harmless ones where the
  shipped linear model flags 16, and finds 383 of 400 secrets instead of 384 (docs/training.md).
