#!/usr/bin/env bash
# Tests for props-bugs.sh, in a throwaway git repository with a stand-in cargo and props.sh.
set -euo pipefail
script=$(cd "$(dirname "$0")" && pwd)/props-bugs.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir -p bin scripts/ci ci src
cp "$script" scripts/ci/props-bugs.sh
printf 'fn main() { let x = 1; }\n' >src/lib.rs
printf 'B1\tsrc/lib.rs\tmod::props::finds_it,mod::props::too\tlet x = 1;\tlet x = 2;\n' >ci/props-bugs.txt
export PROPS_BUGS="$tmp/ci/props-bugs.txt"

# The stand-in cargo fails the named test once the bug is in and PBT_MAX_RUNS reaches NEEDED; with
# COVERAGE set it ends in a coverage shortfall below COVERAGE cases first.
cat >bin/cargo <<'EOS'
#!/usr/bin/env bash
[[ " $* " == *" --no-run "* ]] && exit 0
grep -q 'let x = 2;' src/lib.rs || exit 0
if [[ -n ${COVERAGE:-} ]] && ((PBT_MAX_RUNS < COVERAGE)); then echo "Verdict: InsufficientCoverage (seed = $PBT_SEED)"; exit 101; fi
((PBT_MAX_RUNS >= NEEDED)) || exit 0
echo "Verdict: AssertionFailed (seed = $PBT_SEED)"
exit 101
EOS
cat >scripts/ci/props.sh <<'EOS'
#!/usr/bin/env bash
if grep -q 'let x = 2;' src/lib.rs; then
  echo "test mod::props::finds_it ... FAILED"
  [[ -n ${ONLY_ONE:-} ]] || echo "test mod::props::too ... FAILED"
  exit 1
fi
EOS
chmod +x bin/cargo scripts/ci/props.sh scripts/ci/props-bugs.sh
export PATH="$tmp/bin:$PATH" NEEDED=100
git init -q . && git add -A && git -c user.name=t -c user.email=t@t commit -qm init

fail() { echo "props-bugs.test: $*" >&2; cat out >&2; exit 1; }
run() {
  local want=$1 got=0
  shift
  "$@" >out 2>&1 || got=$?
  [[ $got == "$want" ]] || fail "exit $got, want $want: $*"
}
clean() { git diff --quiet -- src/lib.rs || fail "the bug stayed in the code"; }

# The first ladder step at which the tests fail is reported for each test and seed, and the code is restored.
run 0 scripts/ci/props-bugs.sh cases B1 "1 2"
grep -qx 'B1 mod::props::finds_it seed 1: found at 100 cases' out || fail "no result for the first test"
grep -qx 'B1 mod::props::too seed 2: found at 100 cases' out || fail "no result for the second test, seed 2"
clean

# A bug the ladder never reaches is not found, and the run says so.
NEEDED=100000 run 1 scripts/ci/props-bugs.sh cases B1 1
grep -q 'not found in 10000 cases' out || fail "an unfound bug isn't reported"
clean

# A coverage shortfall isn't a find, and doesn't stop the ladder.
COVERAGE=300 run 0 scripts/ci/props-bugs.sh cases B1 1
grep -q 'finds_it seed 1: 3 cases is too few for .cover() to decide' out || fail "no coverage note"
grep -qx 'B1 mod::props::finds_it seed 1: found at 300 cases' out || fail "not found after the coverage steps"
NEEDED=1000 COVERAGE=300 run 0 scripts/ci/props-bugs.sh cases B1 1
grep -qx 'B1 mod::props::finds_it seed 1: found at 1000 cases' out || fail "a coverage step was taken for a find"
clean

# The nightly run must fail on the bug and name every test.
run 0 scripts/ci/props-bugs.sh nightly B1 5
grep -qx 'B1: found by mod::props::finds_it,mod::props::too (seed 5)' out || fail "the nightly run didn't find it"
ONLY_ONE=1 run 1 scripts/ci/props-bugs.sh nightly B1 5
grep -qx "B1: mod::props::too didn't fail (seed 5)" out || fail "a test that didn't fail isn't named"
clean

# Refused: a bug that no longer applies, an unknown id, a file with uncommitted changes.
printf 'B1\tsrc/lib.rs\tmod::props::finds_it\tlet y = 1;\tlet y = 2;\n' >ci/props-bugs.txt
run 1 scripts/ci/props-bugs.sh cases B1 1
grep -q "isn't in src/lib.rs" out || fail "a stale bug isn't named"
clean
run 2 scripts/ci/props-bugs.sh cases B9 1
grep -q "no bug 'B9'" out || fail "an unknown id isn't refused"
echo '// edit' >>src/lib.rs
run 2 scripts/ci/props-bugs.sh cases B1 1
grep -q "has uncommitted changes" out || fail "an edited file isn't refused"
echo "props-bugs.test: ok"
