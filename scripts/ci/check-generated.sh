#!/usr/bin/env bash
# Regenerates the committed generated artifacts into a scratch directory and fails on any byte
# difference:
#   - datasets/secret-vs-not by tools/datasets/gen_secret_vs_not.py
#   - datasets/moderation by tools/datasets/gen_moderation.py
#   - models/secret.json by tools/train/secret/train.py from extract_features rows
# It also trains a text model with tools/train/text/train.py, of which none is committed yet, and
# fails if Rust gives its file other vectors or other answers than the trainer had.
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

cargo run --quiet --locked -p tot --example extract_features -- datasets/secret-vs-not >"$tmp/features.jsonl"
python3 -I tools/train/secret/train.py "$tmp/features.jsonl" "$tmp/secret.json" >/dev/null
cmp -s models/secret.json "$tmp/secret.json" || {
  echo "models/secret.json does not match tools/train/secret/train.py on datasets/secret-vs-not" >&2
  exit 1
}

# The moderation set is for evals, not training (its datasheet): this model is only for the check.
extract_text() { cargo run --quiet --locked -p tot --example extract_text_features -- "$@"; }
extract_text terms datasets/moderation >"$tmp/terms.jsonl"
python3 -I tools/train/text/train.py vocabulary "$tmp/terms.jsonl" "$tmp/untrained.json" --max-terms 2000 >/dev/null
extract_text vectors "$tmp/untrained.json" datasets/moderation >"$tmp/vectors.jsonl"
python3 -I tools/train/text/train.py weights "$tmp/vectors.jsonl" "$tmp/untrained.json" "$tmp/text.json" --positive unwanted >"$tmp/said"
extract_text vectors "$tmp/text.json" datasets/moderation >"$tmp/trained-vectors.jsonl"
cargo run --quiet --locked -p tot -- eval "$tmp/text.json" datasets/moderation --positive unwanted --format json >"$tmp/eval.json"
python3 -I - "$tmp" <<'E'
import json, re, sys
from pathlib import Path

tmp = Path(sys.argv[1])
said = (tmp / "said").read_text()


def vectors(name):
    rows = [json.loads(line) for line in (tmp / name).read_text().splitlines()]
    return {row.pop("model") for row in rows}, rows


(_, before), (ids, after) = vectors("vectors.jsonl"), vectors("trained-vectors.jsonl")
if before != after:
    sys.exit("tools/train/text/train.py: the trained model's vectors are not the ones it was fitted on")
if re.findall(r"sha256:[0-9a-f]{64}", said) != list(ids):
    sys.exit(f"tools/train/text/train.py: printed another model id than Rust's {ids}: {said}")
counts = json.loads((tmp / "eval.json").read_text())["all"]["confusion"]
right = counts["true_positives"] + counts["true_negatives"]
if f" {right} right of the {len(after)} texts" not in said:
    sys.exit(f"tools/train/text/train.py: tot eval finds {right} right of {len(after)}, the trainer: {said}")
E

echo "generated artifacts: ok"
