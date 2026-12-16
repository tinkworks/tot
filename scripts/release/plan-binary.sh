#!/usr/bin/env bash
# Prints the release-plan binary the release helpers run: $RELEASE_PLAN when set (the tests use a
# stand-in), else the pinned release (ci/tools.txt, ci/tools.sha256) through
# scripts/ci/pinned-binary.sh, which downloads it once into target/tools.
set -euo pipefail
if [[ -n "${RELEASE_PLAN:-}" ]]; then
  echo "$RELEASE_PLAN"
  exit 0
fi
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/../ci" && pwd)/pinned-binary.sh" tinkworks/release-plan
