#!/usr/bin/env bash
# Puts a deliberate bug from ci/props-bugs.txt in the code, runs the property and model tests and
# puts the code back: how many cases the tests need to find it, and whether the nightly run still
# finds it with its per-test caps (ci/props-runs.txt).
#
#   scripts/ci/props-bugs.sh cases <id|all> [seeds]   cases each test needs, per seed (default 1 2 3 4 5)
#   scripts/ci/props-bugs.sh nightly <id|all> [seed]  run scripts/ci/props.sh with the bug in
#
# `cases` tries 3, 10, 30, 100, ... 10000 cases (PBT_LADDER changes the steps) with each seed and
# prints the first step at which each test named for the bug fails an assertion. A run that ends in
# a coverage shortfall isn't a find: `.cover()` needs a few hundred cases to decide, and it is
# reported apart. `nightly` passes when the run fails and every named test is among the failures.
# The file must have no uncommitted change; it is restored on exit, on a signal too.
set -euo pipefail
cd "$(dirname "$0")/../.."

mode=${1:-} want=${2:-}
[[ $mode == cases || $mode == nightly ]] && [[ -n $want ]] || { sed -n '5,7p' "$0" | sed 's/^#   //' >&2; exit 2; }
shift 2
table=${PROPS_BUGS:-ci/props-bugs.txt}
profile=${PROPS_PROFILE:-props}
ladder=${PBT_LADDER:-3 10 30 100 300 1000 3000 10000}
cargo=(cargo test --locked --workspace --lib --profile "$profile")

backup=$(mktemp) file=
# shellcheck disable=SC2329 # run by the trap
restore() {
  [[ -z $file ]] || cp "$backup" "$file"
  rm -f "$backup"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Replaces the first occurrence of $2 in the file $1 with $3, and fails when there is none.
replace_first() {
  awk -v from="$2" -v to="$3" '
    !done && (at = index($0, from)) { $0 = substr($0, 1, at - 1) to substr($0, at + length(from)); done = 1 }
    { print }
    END { exit done ? 0 : 3 }' "$1" >"$1.new" || { rm -f "$1.new"; echo "props-bugs.sh: '$2' isn't in $1; update $table" >&2; return 1; }
  mv "$1.new" "$1"
}

found=0 status=0
while IFS=$'\t' read -r -u 3 id path tests before after; do
  [[ -z $id || $id == '#'* ]] && continue
  [[ $want == all || $want == "$id" ]] || continue
  found=1
  git diff --quiet -- "$path" || { echo "props-bugs.sh: $path has uncommitted changes" >&2; exit 2; }
  file=$path
  cp "$path" "$backup"
  replace_first "$path" "$before" "$after"
  IFS=, read -r -a names <<<"$tests"
  "${cargo[@]}" --no-run 2>/dev/null || { echo "props-bugs.sh: $id doesn't compile" >&2; exit 2; }
  if [[ $mode == cases ]]; then
    for name in "${names[@]}"; do
      for seed in ${1:-1 2 3 4 5}; do
        result="not found in $(awk '{print $NF}' <<<"$ladder") cases"
        for cases in $ladder; do
          out=$(PBT_SEED=$seed PBT_MAX_RUNS=$cases PBT_FAILURE_DIR=none "${cargo[@]}" -- "$name" 2>&1) && continue
          if grep -q 'Verdict: InsufficientCoverage' <<<"$out"; then
            echo "$id $name seed $seed: $cases cases is too few for .cover() to decide"
          elif grep -q 'Verdict: ' <<<"$out"; then
            result="found at $cases cases"
            break
          else
            echo "$out" >&2
            echo "props-bugs.sh: $id: the run failed without a verdict" >&2
            exit 2
          fi
        done
        echo "$id $name seed $seed: $result"
        [[ $result == found* ]] || status=1
      done
    done
  else
    seed=${1:-$(od -An -N4 -tu4 /dev/urandom | tr -d ' ')}
    if out=$(PBT_SEED=$seed PBT_FAILURE_DIR=none scripts/ci/props.sh 2>&1); then
      echo "$id: not found by the nightly run (seed $seed)"
      status=1
    else
      missed=0
      for name in "${names[@]}"; do
        grep -qE "^test .*${name}.* \.\.\. FAILED" <<<"$out" || { echo "$id: $name didn't fail (seed $seed)"; missed=1; }
      done
      [[ $missed == 1 ]] && status=1 || echo "$id: found by $tests (seed $seed)"
    fi
  fi
  cp "$backup" "$path"
  file=
done 3<"$table"
[[ $found == 1 ]] || { echo "props-bugs.sh: no bug '$want' in $table" >&2; exit 2; }
exit "$status"
