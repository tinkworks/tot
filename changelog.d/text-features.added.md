- Text features for prose models: `tot_model::text` turns a text into a TF-IDF vector over
  words, character n-grams of 3 to 5 code points, URL hosts and code fences, with the vocabulary
  and IDF weights read from a format-2 model file. A text that is not UTF-8, or that has no
  vocabulary term, is refused instead of scored, and a decision names the terms that moved it.
