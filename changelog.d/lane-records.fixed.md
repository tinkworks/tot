- `tot lanes` reads lane rows with the time after the status, writes a branch with several rows as
  one lane (`unknown` when they disagree on the model), and no longer lets a short commit hash that
  fits two commits reverse a `fix-first`.
