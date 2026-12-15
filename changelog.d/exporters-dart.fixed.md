- The LightGBM exporter refuses `dart` models under every spelling of the parameter (`boosting`,
  `boosting_type`, `boost`), reading it from the saved model file, where it used to be missed. It
  also exports a split at the zero band's upper edge that defaults right, and the parity tests now
  cover LightGBM's `zero_as_missing` splits.
