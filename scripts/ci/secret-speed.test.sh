#!/usr/bin/env bash
# secret-speed.sh with a fake `cargo`, whose builds are a fake bench_secret and perf-report: each side
# is built and run from its own tree, as often as asked; a slower change exits 0; a base without
# --report is said, not compared; a broken comparison fails. No network, no build.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "${tmp:?}"' EXIT
no() { echo "FAIL: $*" >&2; exit 1; }
unset GITHUB_ACTIONS GITHUB_STEP_SUMMARY SPEED_RUNS CARGO_TARGET_DIR

mkdir -p "$tmp/repo/scripts/ci" "$tmp/repo/ci" "$tmp/bin"
cp "$here/secret-speed.sh" "$here/tools.sh" "$tmp/repo/scripts/ci/"
export LOG="$tmp/log"
cat >"$tmp/bin/cargo" <<'SH'
#!/usr/bin/env bash
set -e
echo "cargo $*" >>"$LOG"
if [[ $1 == install ]]; then
  while [[ $1 != --root ]]; do shift; done
  mkdir -p "$2/bin"
  cp "$FAKES/perf-report" "$2/bin/"
else
  mkdir -p "$CARGO_TARGET_DIR/release/examples"
  cp bench "$CARGO_TARGET_DIR/release/examples/bench_secret"
fi
SH
cat >"$tmp/perf-report" <<'SH'
#!/usr/bin/env bash
[[ -z ${FAKE_BROKEN:-} ]] || exit 2
main=0 change=0
for f in "$@"; do
  case $f in
  *main-*.json) grep -qx old "$f" || exit 9; main=$((main + 1)) ;;
  *change-*.json) grep -qx new "$f" || exit 9; change=$((change + 1)) ;;
  esac
done
echo "compared $main and $change"
echo "decision p50: SLOWER (ns)"
SH
chmod +x "$tmp/bin/cargo" "$tmp/perf-report"
export PATH="$tmp/bin:$PATH" FAKES="$tmp"

cd "$tmp/repo"
git init -q .
commit() { git add -A; git -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -qm "$1"; }
# The fake benchmark reports the tree it runs in.
bench() { printf '#!/usr/bin/env bash\n%s\n' "$1" >bench; chmod +x bench; }
echo target >.gitignore
echo "perf-report abc123 -" >ci/tools.txt
mkdir models
echo 1 >models/secret.json
echo none >side
bench 'exit 0'
commit "before --report"
# shellcheck disable=SC2016 # expanded by the fake
bench '[[ $3 == --report ]] && cp side "$4"'
echo old >side
commit main
echo new >side
commit change

out=$(scripts/ci/secret-speed.sh) || no "a slower change must exit 0: $out"
grep -qx 'compared 8 and 8' <<<"$out" || no "8 runs of each tree: $out"
grep -q "^$(date -u +%Y)-.*main at $(git rev-parse --short=12 HEAD^1)" <<<"$out" || no "no date or base: $out"
! grep -q '::notice' <<<"$out" || no "an annotation outside CI: $out"
! grep -q 'dataset changed' <<<"$out" || no "the dataset is the same: $out"
grep -q -- '--rev abc123 ' "$LOG" || no "not the pinned commit: $(cat "$LOG")"
[[ $(git worktree list | wc -l) -eq 1 ]] || no "left a worktree"

echo 2 >models/secret.json
commit model
out=$(SPEED_RUNS=5 GITHUB_ACTIONS=true GITHUB_STEP_SUMMARY="$tmp/summary" scripts/ci/secret-speed.sh HEAD~2) || no "in CI: $out"
grep -q 'compared 5 and 5' "$tmp/summary" || no "no summary: $out"
grep -q '^::notice .*::decision p50: SLOWER' <<<"$out" || no "no annotation: $out"
grep -q 'the model or the dataset changed too' <<<"$out" || no "a changed model wasn't said: $out"
[[ $(grep -c '^cargo install' "$LOG") -eq 1 ]] || no "installed perf-report again"

out=$(scripts/ci/secret-speed.sh HEAD~3) || no "a base without --report: $out"
grep -q '^not compared: ' <<<"$out" || no "compared with no report: $out"

! out=$(FAKE_BROKEN=1 scripts/ci/secret-speed.sh HEAD~2 2>&1) || no "a broken comparison must fail: $out"
! out=$(scripts/ci/secret-speed.sh nonesuch 2>&1) || no "an unknown base must fail: $out"
echo "secret-speed.sh: ok"
