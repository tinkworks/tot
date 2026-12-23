- `tot eval --allow-real` and the `extract_features` example's `--allow-real` read a dataset
  marked `synthetic: false`, such as one built locally from real text, but only from outside every
  git work tree and jj workspace; a link or `..` into one is refused too, and on Unix so is a file
  with another hard link. Errors for a bad line of such a dataset never quote it, an example the
  model can't score is named by its line, `--slice` on a context key and `--save`/`--accept` are
  refused with it, and `tot gate` still refuses it.
