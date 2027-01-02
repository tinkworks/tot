#!/usr/bin/env bash
# Compares the secret classifier's speed in this tree with a base commit's: the release
# `bench_secret` example of both, run in turn on this machine, then `perf-report compare` (pinned to a
# commit in ci/tools.txt, built with cargo). A slower change is reported and still exits 0
# (docs/benchmarks.md, "What catches a slowdown").
#
#   scripts/ci/secret-speed.sh [base]     base: the commit to compare with (default: HEAD^1)
#
# The default suits CI (fetch-depth: 2): a pull request's merge commit against main. Everything it
# writes is in target/secret-speed; the reports of the last comparison stay in its runs/.
# SPEED_RUNS: runs of each side (default 8, at most 20; perf-report can't decide four metrics with
# fewer than 5).
set -euo pipefail
cd "$(dirname "$0")/../.."

base=$(git rev-parse --verify "${1:-HEAD^1}^{commit}")
runs=${SPEED_RUNS:-8}
root=$PWD
work=$root/target/secret-speed
dataset=datasets/secret-vs-not

rev=$(scripts/ci/tools.sh version perf-report)
tool=$work/perf-report-$rev
if [[ ! -x $tool/bin/perf-report ]]; then
  # Its rust-version may be newer than our toolchain, which builds it all the same.
  cargo install --quiet --locked --ignore-rust-version --root "$tool" \
    --git https://github.com/tinkworks/perf-report --rev "$rev" perf-report
fi

tree=$work/main
# --force twice: also a tree that an interrupted run left locked.
cleanup() { [[ ! -e $tree ]] || git worktree remove --force --force "$tree"; }
trap cleanup EXIT
cleanup
git worktree prune
git worktree add --quiet --detach "$tree" "$base"

# A target directory each: in one, cargo can take the second side for built already.
build() {
  (cd "$2" && CARGO_INCREMENTAL=0 CARGO_TARGET_DIR="$work/build-$1" \
    cargo build --quiet --release --locked -p tot --example bench_secret)
}
build main "$tree"
build change "$root"

rm -rf "${work:?}/runs"
mkdir -p "$work/runs"
# One run of a side, in its own tree: its own model and dataset.
run() {
  local dir=$root
  [[ $1 == change ]] || dir=$tree
  (cd "$dir" && "$work/build-$1/release/examples/bench_secret" models/secret.json "$dataset" --report "$work/runs/$2" >/dev/null)
}

out=$work/compare.txt
{
  echo "$(date -u +%Y-%m-%d), main at ${base:0:12}, the change at $(git rev-parse --short=12 HEAD)"
  git diff --quiet "$base" -- "$dataset" models/secret.json ||
    echo "the model or the dataset changed too: each side ran its own, so a difference may be theirs"
} >"$out"
# Warm the caches; these two runs don't count.
run main warm-main.json
run change warm-change.json
if [[ -f $work/runs/warm-main.json ]]; then
  for ((i = 1; i <= runs; i++)); do
    # Chance decides who goes first, so noise with a rhythm doesn't fall on one side.
    order=(main change)
    if ((RANDOM % 2)); then order=(change main); fi
    for side in "${order[@]}"; do run "$side" "$side-$i.json"; done
  done
  # --within: when the noise could hide more than 5%, the answer is CAN'T TELL.
  "$tool/bin/perf-report" compare --within 5 --main "$work"/runs/main-*.json --change "$work"/runs/change-*.json >>"$out"
else
  echo "not compared: bench_secret at the base has no --report (it is from before #129)" >>"$out"
fi

cat "$out"
if [[ -n ${GITHUB_STEP_SUMMARY:-} ]]; then
  { echo "### Secret classifier: speed against main (report only)"; echo '```text'; cat "$out"; echo '```'; } >>"$GITHUB_STEP_SUMMARY"
fi
if [[ -n ${GITHUB_ACTIONS:-} ]]; then
  sed -n 's/^\(.*: SLOWER .*\)$/::notice title=Slower than main (report only)::\1/p' "$out"
fi
