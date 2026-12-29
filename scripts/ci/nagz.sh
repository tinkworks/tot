#!/usr/bin/env bash
# Advisory: what the change adds under clippy's lints, by the pinned nagz binary (scripts/ci/pinned-binary.sh).
# Compiles nothing. The clippy step decides: nagz also reads code that clippy's build leaves out.
#
#   scripts/ci/nagz.sh [base]     base: the commit to compare with (default: HEAD^1)
#
# Always exits 0, also when nagz can't be downloaded: what it finds, or couldn't check, is a warning.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 0

code=0
nagz=$(scripts/ci/pinned-binary.sh tinkworks/nagz) || code=$?
if [[ $code != 0 ]]; then
  echo "::warning title=nagz::nothing was checked: the pinned binary wasn't fetched (exit $code; 3: the download failed)"
  exit 0
fi

# From the root, nagz skips what the root Cargo.toml excludes, and doesn't say so: fuzz/ needs its own run.
for dir in . fuzz; do
  code=0
  # The output has file names and code of the pull request: none of it is a command to the runner.
  token=$(od -An -N16 -tx1 /dev/urandom | tr -d " \n")
  echo "::stop-commands::$token"
  echo "nagz $dir (paths are relative to it)"
  "$nagz" "$dir" -D warnings --base "${1:-HEAD^1}" 2>&1 || code=$?
  printf '\n::%s::\n' "$token"
  case $code in
    0) ;;
    1) echo "::warning title=nagz $dir::it found something in this change; this step's log has it, and names any file it couldn't check" ;;
    *) echo "::warning title=nagz $dir::exit $code: it couldn't check everything; this step's log says what" ;;
  esac
done
exit 0
