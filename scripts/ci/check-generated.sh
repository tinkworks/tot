#!/usr/bin/env bash
# Regenerates the committed generated artifacts into a scratch directory and fails on any byte
# difference:
#   - datasets/secret-vs-not by tools/datasets/gen_secret_vs_not.py
#   - models/secret.json by tools/train/secret/train.py from extract_features rows
# Run from the repository root (CI's static job runs it; also `make generated`). Needs python3
# and the Rust toolchain; writes nothing in the checkout.
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1

tmp=$(mktemp -d) || exit 1
trap 'rm -rf "$tmp"' EXIT

python3 -I tools/datasets/gen_secret_vs_not.py "$tmp/dataset" >/dev/null
for file in manifest.json examples.jsonl; do
  cmp -s "datasets/secret-vs-not/$file" "$tmp/dataset/$file" || {
    echo "datasets/secret-vs-not/$file does not match tools/datasets/gen_secret_vs_not.py" >&2
    exit 1
  }
done

cargo run --quiet --locked -p tot --example extract_features -- datasets/secret-vs-not >"$tmp/features.jsonl"
python3 -I tools/train/secret/train.py "$tmp/features.jsonl" "$tmp/secret.json" >/dev/null
cmp -s models/secret.json "$tmp/secret.json" || {
  echo "models/secret.json does not match tools/train/secret/train.py on datasets/secret-vs-not" >&2
  exit 1
}

echo "generated artifacts: ok"
