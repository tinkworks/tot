#!/usr/bin/env bash
# nagz.sh against a fake `curl` and a fake binary: it runs for the root and for every directory the root
# Cargo.toml excludes, each reports by itself, and nothing fails the step. No network.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

mkdir -p "$tmp/repo/scripts/ci" "$tmp/repo/ci" "$tmp/bin"
cp "$here/nagz.sh" "$here/pinned-binary.sh" "$here/tools.sh" "$tmp/repo/scripts/ci/"
# Says what it was asked, and exits FAKE_CODE for the directory FAKE_DIR.
cat >"$tmp/nagz" <<'FAKE'
#!/bin/sh
echo "ran $*"
[ "$1" != "${FAKE_DIR:-}" ] || exit "$FAKE_CODE"
FAKE
chmod +x "$tmp/nagz"
tar -czf "$tmp/archive.tar.gz" -C "$tmp" nagz
cat >"$tmp/bin/curl" <<'FAKE'
#!/usr/bin/env bash
[[ -z "${FAKE_CURL_FAILS:-}" ]] || exit 22
while [[ $# -gt 0 ]]; do [[ "$1" != -o ]] || { cp "$ARCHIVE" "$2"; exit 0; }; shift; done
FAKE
chmod +x "$tmp/bin/curl"
export PATH="$tmp/bin:$PATH" ARCHIVE="$tmp/archive.tar.gz"

cd "$tmp/repo"
echo "nagz 1.2.3" >ci/tools.txt
hash=$(if command -v sha256sum >/dev/null; then sha256sum "$ARCHIVE"; else shasum -a 256 "$ARCHIVE"; fi)
for t in x86_64-unknown-linux-musl aarch64-unknown-linux-musl aarch64-apple-darwin; do
  echo "${hash%% *}  nagz-$t-v1.2.3.tar.gz"
done >ci/tools.sha256
check() { scripts/ci/nagz.sh "$@" 2>&1; }

out=$(FAKE_CURL_FAILS=1 check) || fail "a failed download must not fail the step: $out"
grep -q '^::warning title=nagz::nothing was checked' <<<"$out" || fail "a failed download gave no warning: $out"

out=$(check) || fail "a clean change: $out"
! grep -q '^::warning' <<<"$out" || fail "a clean change warned: $out"
[[ $(grep -cE '^::stop-commands::[0-9a-f]{32}$' <<<"$out") == 2 ]] || fail "the output isn't kept from the runner: $out"
excluded=$(awk '/^exclude = \[/ { on = 1; next } on && /^\]/ { exit } on && /^ *"/' "$here/../../Cargo.toml" | tr -d '", ')
[[ -n "$excluded" ]] || fail "no excluded directory was read from the root Cargo.toml"
for dir in . $excluded; do
  grep -qxF "ran $dir -D warnings --base HEAD^1" <<<"$out" || fail "$dir wasn't checked: $out"
done
out=$(check origin/main) || fail "an explicit base: $out"
grep -qx 'ran fuzz -D warnings --base origin/main' <<<"$out" || fail "the base was ignored: $out"

for dir in . fuzz; do
  out=$(FAKE_DIR=$dir FAKE_CODE=1 check) || fail "a finding in $dir must not fail the step: $out"
  grep -qF "::warning title=nagz $dir::it found something" <<<"$out" || fail "a finding in $dir gave no warning: $out"
  [[ $(grep -c '^::warning' <<<"$out") == 1 ]] || fail "only $dir has a finding: $out"
  grep -q '^ran fuzz ' <<<"$out" || fail "a finding in $dir stopped the run: $out"
done
out=$(FAKE_DIR=fuzz FAKE_CODE=4 check) || fail "an incomplete check must not fail the step: $out"
grep -qF '::warning title=nagz fuzz::exit 4' <<<"$out" || fail "an incomplete check gave no warning: $out"

echo "nagz.test.sh: ok"
