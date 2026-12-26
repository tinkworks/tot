#!/usr/bin/env bash
# image-sources.sh gives both architectures or nothing, and release.yml uses it, builds the same
# architectures and keeps their digests long enough to rerun the tagging job.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
workflow=$here/../../.github/workflows/release.yml
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

amd=sha256:$(printf 'a%.0s' {1..64})
arm=sha256:$(printf 'b%.0s' {1..64})
dir=$tmp/digests
both() {
  rm -rf "$dir"
  mkdir "$dir"
  echo "$amd" >"$dir/amd64"
  echo "$arm" >"$dir/arm64"
}
run() { bash "$here/image-sources.sh" ghcr.io/o/n "$dir" 2>"$tmp/err"; }
refused() {
  if out=$(run); then fail "$1: passed"; fi
  [[ -z "$out" ]] || fail "$1: printed $out"
  grep -qF -- "$1" "$tmp/err" || fail "no '$1' in: $(cat "$tmp/err")"
}

both
out=$(run) || fail "both: $(cat "$tmp/err")"
[[ "$out" == "ghcr.io/o/n@$amd"$'\n'"ghcr.io/o/n@$arm" ]] || fail "both: printed $out"

rm "$dir/arm64"
refused "no arm64 digest"
both
rm "$dir/amd64"
refused "no amd64 digest"
rm "$dir/arm64"
refused "no amd64 digest; no arm64 digest"
rm -r "$dir"
refused "no amd64 digest; no arm64 digest"
both
: >"$dir/arm64"
refused "the arm64 digest is ''"
both
echo "$amd" >"$dir/riscv64"
refused "unexpected digest riscv64"

# job NAME: that job's lines in release.yml.
job() { awk -v start="  $1:" '$0 == start { on = 1; next } on && /^  [a-z]/ { exit } on' "$workflow"; }
docker=$(job docker)
[[ "$(sed -nE 's/.*\{ arch: ([a-z0-9]+),.*/\1/p' <<<"$docker" | xargs)" == "amd64 arm64" ]] ||
  fail "release.yml's docker job doesn't build exactly amd64 and arm64"
upload=$(sed -n '/actions\/upload-artifact@/,$p' <<<"$docker")
grep -qE '^ +retention-days: 30( |$)' <<<"$upload" || fail "release.yml doesn't keep the digests 30 days"
grep -qE '^ +overwrite: true( |$)' <<<"$upload" || fail "a rerun can't replace its digest"
# shellcheck disable=SC2016 # the workflow's text
grep -qF 'sources=$(scripts/release/image-sources.sh "$IMAGE" digests)' <<<"$(job ghcr)" ||
  fail "release.yml tags without image-sources.sh"
echo "image-sources.test.sh: ok"
