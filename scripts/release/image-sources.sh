#!/usr/bin/env bash
# image-sources.sh IMAGE DIR: the per-arch images a release tags as one, as IMAGE@DIGEST lines.
# DIR holds one file per architecture, named for it, with the digest release.yml's `docker` job
# pushed. Prints nothing and fails unless exactly amd64 and arm64 are there: an expired or missing
# digest would otherwise tag an image that lacks an architecture.
set -euo pipefail
image=$1 dir=$2
arches=(amd64 arm64) # the matrix of release.yml's `docker` job

bad=()
sources=()
for arch in "${arches[@]}"; do
  if [[ ! -f "$dir/$arch" ]]; then
    bad+=("no $arch digest")
    continue
  fi
  digest=$(cat "$dir/$arch")
  if [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    sources+=("$image@$digest")
  else
    bad+=("the $arch digest is '$digest'")
  fi
done
for file in "$dir"/*; do
  [[ -e "$file" ]] || continue
  name=${file##*/}
  [[ " ${arches[*]} " == *" $name "* ]] || bad+=("unexpected digest $name")
done
if ((${#bad[@]})); then
  reasons=$(printf '%s; ' "${bad[@]}")
  echo "::error::nothing is tagged: ${reasons%; }. Rerun that image job: this one runs again after it" >&2
  exit 1
fi
printf '%s\n' "${sources[@]}"
