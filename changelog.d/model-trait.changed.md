- `tot_model::Model` is now the trait; a loaded model file is a `LoadedModel`, and `evaluate`
  returns a `Decision`, whose margin, threshold and explanation are read through methods.
