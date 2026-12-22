- `tot eval --allow-real` and the `extract_features` example's `--allow-real` read a dataset
  marked `synthetic: false`, such as one built locally from real text, but only from outside every
  git work tree; a link or `..` into one is refused too. Errors for a bad line of such a dataset
  never quote it, `--slice` on a context key and `--save`/`--accept` are refused with it, and
  `tot gate` still refuses it.
