- XGBoost and LightGBM models can be exported to tot's model format, offline, with
  `tools/export/tot_export.py`. Each export records the library version and the training dataset's
  id, and a model is refused when the format can't represent it exactly (categorical splits,
  multiclass, DART, linear trees and others). Parity tests check that tot reaches the same leaves and
  decisions as each library. See `docs/exporters.md`.
