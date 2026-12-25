- `tot train <recipe> <dataset> --out <file>` trains a linear model over string, text or record
  features and writes it in tot's model format, with no Python. The same recipe and dataset give the
  same bytes on every platform. Trained on the secret dataset, it finds 385 of 400 secrets where the
  shipped model finds 386, with as many false positives (docs/training.md).
