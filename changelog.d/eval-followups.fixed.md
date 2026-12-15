- `tot eval` refuses a negative `--fp-cost` or `--fn-cost` with a message saying the costs must
  be 0 or more, instead of clap's "unexpected argument '-1'".
- A failed atomic write (for example `tot eval --out` naming a directory) no longer leaves its
  temp file behind.
