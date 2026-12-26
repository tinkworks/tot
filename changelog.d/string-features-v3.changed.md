- The string features are version 3, `tot-string-features-v3`: six more, on how much of a value reads as words, its
  parts and separators, whether it is a digest that is named as one, and whether it is a password in a URL
  (`docs/features.md`). Models of version 2 still load and give the same scores: `features::names_of` gives the
  names of either version. `Features::values` has 60 values, and `extract_features --features` picks the version.
