#!/usr/bin/env bash
# The property and model tests at their per-test budgets: what the nightly `Properties` workflow and
# `make props` run (docs/development.md#property-and-model-tests).
#
#   scripts/ci/props.sh           run them
#   scripts/ci/props.sh --check   only check that every table row names a test (CI's `test` job)
#
# Every test runs PBT_MAX_RUNS cases (default 50000), or fewer where ci/props-runs.txt caps it: a test
# whose case costs milliseconds, or whose deliberate bugs are found in tens of cases, doesn't need
# the full budget. One build, then one test run per capped row and one for the rest, in the `props`
# profile (Cargo.toml: the test engine optimized, the rest as in `ci`).
#
# PBT_SEED is random unless set. It is printed before anything runs, and again with the exact
# command when a run fails, so the failure repeats: the same seed and budget draw the same cases.
# A failing property also prints its shrunk counterexample and a PBT_REPLAY line (tear).
#
# PROPS_PROFILE (default props) and PROPS_TABLE (default ci/props-runs.txt) change the cargo profile
# and the table. A table row naming no test fails the run and the check, so a rename can't leave a
# stale cap.
set -euo pipefail
cd "$(dirname "$0")/../.."

check=false
case "${1:-}" in
  '') ;;
  --check) check=true ;;
  *) echo "usage: props.sh [--check]" >&2; exit 2 ;;
esac

budget=${PBT_MAX_RUNS:-50000}
profile=${PROPS_PROFILE:-props}
table=${PROPS_TABLE:-ci/props-runs.txt}
seed=${PBT_SEED:-$(od -An -N8 -tu8 /dev/urandom | tr -d ' ')}
export PBT_SEED=$seed
[[ $budget =~ ^[1-9][0-9]*$ ]] || { echo "props.sh: PBT_MAX_RUNS must be a positive integer, not '$budget'" >&2; exit 2; }

note() {
  echo "$1"
  if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then echo "$1" >>"$GITHUB_STEP_SUMMARY"; fi
}
repeat="PBT_SEED=$seed PBT_MAX_RUNS=$budget scripts/ci/props.sh"
# shellcheck disable=SC2329 # run by the trap
failed() {
  note "Failed. Repeat it with \`$repeat\`, or replay one counterexample with its \`PBT_REPLAY=tpbt2_...\` line."
}
if ! $check; then
  trap 'failed' ERR
  note "Seed: \`PBT_SEED=$seed\`, up to $budget cases a test (\`$repeat\`)"
fi

cargo=(cargo test --locked --workspace --lib --profile "$profile")
"${cargo[@]}" --no-run
tests=$("${cargo[@]}" -- --list 2>/dev/null | sed -n 's/: test$//p')

rows=() skips=()
while read -r cap filter _; do
  [[ -z $cap || $cap == '#'* ]] && continue
  [[ $cap =~ ^[1-9][0-9]*$ && -n $filter ]] || { echo "props.sh: $table: bad row '$cap $filter'" >&2; exit 2; }
  grep -qF -- "$filter" <<<"$tests" || { echo "props.sh: $table: no test matches '$filter'; fix or delete the row" >&2; exit 2; }
  rows+=("$((cap < budget ? cap : budget)) $filter")
  skips+=(--skip "$filter")
done <"$table"
if $check; then
  echo "props.sh: every row of $table names a test (${#rows[@]} rows)"
  exit 0
fi

# One run per distinct number of cases (a run's tests share the cores), and all the runs at once.
checks=()
run_with() { # <cases> <test filters...>
  local cases=$1 args command
  shift
  printf -v args '%q ' "$@"
  printf -v command 'PBT_MAX_RUNS=%s %s -- %s' "$cases" "${cargo[*]}" "$args"
  checks+=("$cases cases: $*" "$command")
}
cases='' filters=()
while read -r next filter; do
  if [[ -n $cases && $next != "$cases" ]]; then
    run_with "$cases" "${filters[@]}"
    filters=()
  fi
  cases=$next
  filters+=("$filter")
done < <(printf '%s\n' "${rows[@]+"${rows[@]}"}" | sort -n)
[[ -z $cases ]] || run_with "$cases" "${filters[@]}"
run_with "$budget" props model "${skips[@]}"
scripts/ci/together.sh "${checks[@]}"
