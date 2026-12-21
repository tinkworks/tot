- `tot lanes` makes a dataset of lane outcomes from orchestrate's lane and review records, locally:
  one record per lane (repository, issue count, files), labeled whether a Sonnet lane merged with
  no fix-first round. Lanes the records can't label (`unknown`) go to `unlabeled.jsonl`, not into
  the dataset, so `tot eval` never counts one as a negative.
