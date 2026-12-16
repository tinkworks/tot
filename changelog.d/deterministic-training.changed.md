- The secret classifier's trainer now uses a port of tot's platform-independent fdlibm `exp`, so
  the committed model reproduces bit for bit on every platform; `models/secret.json` is
  retrained with the same metrics and a new id (`sha256:a9045641…`), and CI's `static` job checks
  the dataset and model still match their generators.
