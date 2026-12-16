#!/usr/bin/env bash
# smoke-cli.sh <dist> <label> <version> <target>: verify, extract and exercise one tot archive.
# Runs under bash on Linux, macOS, Windows (Git Bash) and Alpine. tot ships no sidecar files: an
# archive that gains one must add it to package-cli.sh and exercise it here.
set -euo pipefail
dist="$1" label="$2" version="$3" target="$4"
name="tot-${label}-${target}"
case "$target" in
  *windows*) archive="$name.zip" exe=tot.exe ;;
  *) archive="$name.tar.gz" exe=tot ;;
esac
sum() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
(cd "$dist" && grep "  ${archive}\$" SHA256SUMS | sum -c -)

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
case "$archive" in
  *.zip) 7z x -bso0 -o"$work" "$dist/$archive" ;;
  *) tar -xzf "$dist/$archive" -C "$work" ;;
esac
cli="$work/$name/$exe"
# Run from the unpacked archive, as a user would: nothing resolves against the source checkout.
cd "$work"

got="$("$cli" --version | tr -d '\r')"
[[ "$got" == "tot $version" ]] || { echo "tot --version printed '$got', expected 'tot $version'" >&2; exit 1; }
"$cli" eval --help >/dev/null
"$cli" gate --help >/dev/null
mkdir -p "$work/empty"
out="$("$cli" gate "$work/empty")"
[[ "$out" == *"0 models with a baseline, 0 failed, 0 without a baseline"* ]] || { echo "tot gate on an empty dir: $out" >&2; exit 1; }
echo "smoke OK: $archive"
