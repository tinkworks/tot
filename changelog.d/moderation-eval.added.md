- A moderation eval: `datasets/moderation`, 400 made-up issues and requests (spam, abuse, and
  ordinary ones that are terse, misspelled, angry or in a second language), with a report per slice.
- `tot eval` and `tot gate` score text models (`tot-text-features-v1`), not only string and record
  models.
- The false-positive rate is in the text report of `tot eval` and is a metric of `tot gate`
  (`false_positive_rate`, tolerance 0.01 unless `tolerances.json` says otherwise).
