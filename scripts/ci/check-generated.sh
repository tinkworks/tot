#!/usr/bin/env bash
# Regenerates the committed generated artifacts into a scratch directory and fails on any byte
# difference:
#   - datasets/secret-vs-not by tools/datasets/gen_secret_vs_not.py
#   - datasets/moderation by tools/datasets/gen_moderation.py
#   - datasets/decisions-example by tools/datasets/gen_decisions_example.py
#   - datasets/shell-alert-example by tools/datasets/gen_shell_alert_example.py
#   - apps/tot/tests/models/secret-1.1.0.json, the linear secret model, by tools/train/secret/train.py
#     from extract_features rows (models/secret.json is trained on real text: docs/recipes/secret.md)
# Run from the repository root (CI's static job runs it; also `make generated`). Needs python3
# and the Rust toolchain; writes nothing in the checkout.
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1

tmp=$(mktemp -d) || exit 1
trap 'rm -rf "$tmp"' EXIT

# check_dataset NAME GENERATOR
check_dataset() {
  local file
  python3 -I "$2" "$tmp/$1" >/dev/null
  for file in manifest.json examples.jsonl; do
    cmp -s "datasets/$1/$file" "$tmp/$1/$file" || {
      echo "datasets/$1/$file does not match $2" >&2
      exit 1
    }
  done
}
check_dataset secret-vs-not tools/datasets/gen_secret_vs_not.py
check_dataset moderation tools/datasets/gen_moderation.py
check_dataset decisions-example tools/datasets/gen_decisions_example.py
check_dataset shell-alert-example tools/datasets/gen_shell_alert_example.py

cargo run --quiet --locked -p tot --example extract_features -- --features tot-string-features-v2 datasets/secret-vs-not >"$tmp/features.jsonl"
python3 -I tools/train/secret/train.py "$tmp/features.jsonl" "$tmp/secret.json" >/dev/null
cmp -s apps/tot/tests/models/secret-1.1.0.json "$tmp/secret.json" || {
  echo "apps/tot/tests/models/secret-1.1.0.json does not match tools/train/secret/train.py on datasets/secret-vs-not" >&2
  exit 1
}

echo "generated artifacts: ok"
