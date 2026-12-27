- The LightGBM exporter (`tools/export/tot_export.py lightgbm`): LightGBM has an advisory with no
  fixed release, and no shipped model used it. Models exported before still load and score the same;
  the XGBoost exporter stays.
