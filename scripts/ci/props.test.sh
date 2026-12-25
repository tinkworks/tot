#!/usr/bin/env bash
# Tests for props.sh, with a stand-in cargo that records what it was asked to run.
set -euo pipefail
props=$(cd "$(dirname "$0")" && pwd)/props.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir -p bin scripts/ci ci
# props.sh runs from the repository root two directories above itself: give it a copy here.
cp "$props" scripts/ci/props.sh
cp "$(dirname "$props")/together.sh" scripts/ci/together.sh

cat >bin/cargo <<'EOF'
#!/usr/bin/env bash
# `--list` names the tests; every other run is logged with its budget, seed and arguments.
if [[ " $* " == *" --list "* ]]; then
  printf '%s: test\n' a::props::cheap b::props::costly c::model::walk sockets::streams
  exit 0
fi
echo "runs=${PBT_MAX_RUNS:-unset} seed=${PBT_SEED:-unset} $*" >>"$CARGO_LOG"
[[ -z ${CARGO_FAIL:-} || " $* " != *" $CARGO_FAIL "* ]]
EOF
chmod +x bin/cargo
export PATH="$tmp/bin:$PATH" CARGO_LOG="$tmp/log"

fail() { echo "props.test: $*" >&2; cat out >&2; echo "-- cargo log" >&2; cat log >&2 || true; exit 1; }
run() {
  local want=$1 got=0
  shift
  : >log
  "$@" >out 2>&1 || got=$?
  [[ $got == "$want" ]] || fail "exit $got, want $want: $*"
}
table() { printf '%s\n' "$@" >ci/props-runs.txt; }

# Capped rows run at the smaller of their cap and the budget, rows with one cap in one run; the rest
# at the budget, past the rows.
table '# a comment' '' '500 b::props::costly   # why' '1000 sockets' '500 a::props::cheap'
run 0 env PBT_SEED=42 PBT_MAX_RUNS=2000 scripts/ci/props.sh
grep -q 'runs=500 seed=42 .* -- a::props::cheap b::props::costly$' log || fail "the two 500s aren't one run"
grep -q 'runs=1000 seed=42 .* -- sockets$' log || fail "sockets isn't capped at 1000"
grep -q 'runs=2000 seed=42 .* -- props model --skip b::props::costly --skip sockets --skip a::props::cheap$' log || fail "the rest doesn't skip the capped rows"
[[ $(grep -c ' -- ' log) -eq 3 ]] || fail "not three runs"
grep -q -- '--profile props' log || fail "not the props profile"
grep -q -- '--locked' log || fail "not locked"
grep -qx 'Seed: `PBT_SEED=42`, up to 2000 cases a test (`PBT_SEED=42 PBT_MAX_RUNS=2000 scripts/ci/props.sh`)' out || fail "the seed isn't printed"

# A budget under a cap wins: a short run stays short.
run 0 env PBT_SEED=1 PBT_MAX_RUNS=100 scripts/ci/props.sh
grep -q 'runs=100 seed=1 .* -- a::props::cheap b::props::costly sockets$' log || fail "the cap raised a small budget"

# Without a seed one is drawn and printed, in the summary file too.
run 0 env -u PBT_SEED GITHUB_STEP_SUMMARY="$tmp/summary" scripts/ci/props.sh
grep -Eq '^Seed: `PBT_SEED=[0-9]+`' out || fail "no seed printed"
grep -Eq '^Seed: `PBT_SEED=[0-9]+`' summary || fail "no seed in the step summary"

# A failing run says how to repeat it, and still fails.
run 1 env PBT_SEED=7 PBT_MAX_RUNS=50 CARGO_FAIL=sockets scripts/ci/props.sh
grep -q 'Failed. Repeat it with `PBT_SEED=7 PBT_MAX_RUNS=50 scripts/ci/props.sh`' out || fail "no repeat line"

# --check runs no test, whatever the table says, and passes when every row names one.
run 0 scripts/ci/props.sh --check
grep -q 'every row of ci/props-runs.txt names a test (3 rows)' out || fail "the check doesn't say what it checked"
! grep -q ' -- ' log || fail "the check ran tests"
! grep -q 'Seed:' out || fail "the check prints a seed"
run 2 scripts/ci/props.sh --nightly

# A row that names no test, a bad row and a bad budget are refused before anything runs.
table '500 b::props::renamed'
run 2 env PBT_SEED=1 scripts/ci/props.sh
grep -q "no test matches 'b::props::renamed'" out || fail "a stale row isn't named"
! grep -q "^runs=[0-9]" log || fail "tests ran with a stale table"
run 2 scripts/ci/props.sh --check
grep -q "no test matches 'b::props::renamed'" out || fail "the check misses a stale row"
table 'many b::props::costly'
run 2 env PBT_SEED=1 scripts/ci/props.sh
grep -q "bad row" out || fail "a bad row isn't refused"
table '500 b::props::costly'
run 2 env PBT_SEED=1 PBT_MAX_RUNS=lots scripts/ci/props.sh
grep -q "PBT_MAX_RUNS must be a positive integer" out || fail "a bad budget isn't refused"

echo "props.test: ok"
