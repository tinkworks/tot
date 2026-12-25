- `tools/train/text/train.py` trains a text model: it picks the vocabulary and IDFs from the terms that
  `extract_text_features` prints, and fits a logistic regression on the vectors Rust computes, so
  training and scoring never differ. It needs only Python's standard library, and the same rows give
  the same bytes everywhere. No text model ships yet.
