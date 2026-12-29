#!/usr/bin/env bash
# Fails when the secret classifier misses the owner's targets (#126) on erk's held-out set: keep at
# least 99% of the secrets and clear at least 30% of the harmless strings, at erk's default threshold.
#
#   scripts/ci/heldout.sh [tot]     tot: a built CLI (default: target/ci/tot)
#
# The set is erk's, at the commit below; tot never trains on it (docs/evals.md, "erk's held-out set").
# Most of it is text of public repositories that no repository may hold: this script fetches it into a
# directory of its own outside the work tree and removes it at the end. It prints counts, never an
# example. HELDOUT_WORK: keep that directory here instead, so that a second run fetches nothing.
#
# Exit 1: a target is missed, or the set shares something with tot's training data. Exit 2: not measured.
set -euo pipefail
cd "$(dirname "$0")/../.."

# To move to a newer set, change this line; the numbers it gives go in the pull request.
erk_commit=e53c9ab8611b3db7d55db777b29645b24c19411d
erk_url=${HELDOUT_ERK_URL:-https://github.com/tinkworks/erk}
threshold=-2.1972 # erk's default: score 0.10
min_recall=0.99
max_fp_rate=0.70 # 30% cleared
# Repositories that may be gone from GitHub before the set counts as another one.
max_gone=10

root=$PWD
tot=${1:-target/ci/tot}
tot=$(cd "$(dirname "$tot")" && pwd)/$(basename "$tot")
[[ -x $tot ]] || { echo "heldout: no tot at $tot: cargo build --profile ci -p tot" >&2; exit 2; }

work=${HELDOUT_WORK:-}
if [[ -z $work ]]; then
  work=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/tot-heldout.XXXXXX")
  trap 'rm -rf "${work:?}"' EXIT
fi
mkdir -p "$work/text"
work=$(cd "$work" && pwd) # a step below runs in erk's directory
erk=$work/erk
cannot() { echo "heldout: not measured: $*" >&2; exit 2; }
# A command that needs the network, three times.
tries() {
  local n
  for n in 1 2 3; do
    if "$@"; then return 0; fi
    [[ $n == 3 ]] || sleep "${HELDOUT_WAIT:-15}"
  done
  return 1
}

[[ -d $erk/.git ]] || git init -q "$erk"
tries git -C "$erk" fetch -q --depth 1 "$erk_url" "$erk_commit" || cannot "could not fetch erk"
git -C "$erk" checkout -q --force --detach "$erk_commit"

# A set that tot has trained on measures nothing.
python3 "$erk/scripts/heldout.py" disjoint "$root" || exit 1

generate() { python3 "$erk/scripts/heldout.py" generate --work "$work/text" "$work/documents.jsonl"; }
if ! tries generate; then
  # A repository that was deleted or made private can't stop every later change: leave its slices out.
  # erk plants a secret in every fourth slice, so the made-up secrets of the slices after it move too.
  pins=$erk/corpus/heldout-real.tsv
  # shellcheck disable=SC2016 # expanded by the inner shell
  tail -n +2 "$pins" | cut -f1 | sort -u | xargs -P 8 -I{} sh -c '
    err=$(GIT_TERMINAL_PROMPT=0 git -c credential.helper= ls-remote -q "${HELDOUT_GITHUB:-https://github.com}/$1" HEAD 2>&1 >/dev/null) && exit 0
    case $err in *"ould not read Username"* | *"not found"* | *"not appear to be a git repository"*) echo "$1" ;; esac' - {} >"$work/gone"
  gone=$(wc -l <"$work/gone" | tr -d ' ')
  ((gone > 0)) || cannot "the set could not be built, and no repository is gone"
  ((gone <= max_gone)) || cannot "$gone repositories are gone (at most $max_gone may be): erk has to choose slices again"
  echo "heldout: left out $gone repositories that are gone: $(sort "$work/gone" | paste -sd ' ' -)"
  awk -F'\t' 'NR == FNR {gone[$1]; next} !($1 in gone)' "$work/gone" "$pins" >"$work/pins"
  cp "$work/pins" "$pins"
  tries generate || cannot "the set could not be built without them either"
fi

# erk itself says which strings of those documents it flags: what a classifier is asked about.
rm -rf "$work/set"
(
  cd "$erk"
  rustup show active-toolchain >/dev/null 2>&1 || rustup toolchain install
  CARGO_TARGET_DIR=$work/build cargo run --quiet --release --locked -p erk-eval -- \
    candidates --corpus "$work/documents.jsonl" --out "$work/set"
) || cannot "erk could not list its candidates"

"$tot" eval models/secret.json "$work/set" --positive secret --threshold "$threshold" --allow-real \
  --min-recall "$min_recall" --max-fp-rate "$max_fp_rate"
echo "heldout: both targets are met"
