#!/usr/bin/env bash
# heldout.sh with a fake erk, `cargo` and tot: the targets reach `tot eval`, whose failure is the
# script's; a set that overlaps with tot's data fails before it is built; a repository that is gone is
# left out and named, but not too many, nor when GitHub just can't be reached; a relative HELDOUT_WORK
# is taken from the repository's root. No network, no build.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "${tmp:?}"' EXIT
no() { echo "FAIL: $*" >&2; exit 1; }
unset HELDOUT_WORK GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE
export GIT_CONFIG_GLOBAL=/dev/null HELDOUT_WAIT=0 FAKES="$tmp" TMPDIR="$tmp/tmp" RUNNER_TEMP="$tmp/tmp"
mkdir -p "$tmp/tmp" "$tmp/bin" "$tmp/repo/scripts/ci" "$tmp/github/o" "$tmp/erk/scripts" "$tmp/erk/corpus"
commit() { git -C "$1" add -A; git -C "$1" -c user.name=t -c user.email=t@example.invalid -c commit.gpgsign=false commit -qm x; }

# erk: three repositories pinned; the generator fails while the pins name one that isn't there.
git init -q "$tmp/erk"
printf 'repo\tcommit\n' >"$tmp/erk/corpus/heldout-real.tsv"
for r in one two three; do
  git init -q --bare "$tmp/github/o/$r"
  printf 'o/%s\tc\no/%s\td\n' "$r" "$r" >>"$tmp/erk/corpus/heldout-real.tsv"
done
cat >"$tmp/erk/scripts/heldout.py" <<'PY'
import os, pathlib, sys
fakes = pathlib.Path(os.environ["FAKES"])
if sys.argv[1] == "disjoint":
    sys.exit((fakes / "overlap").exists())
pins = pathlib.Path(__file__).parents[1] / "corpus" / "heldout-real.tsv"
repos = [line.split("\t")[0] for line in pins.read_text().splitlines()[1:]]
if (fakes / "offline").exists() or not all((fakes / "github" / r).exists() for r in repos):
    sys.exit("generate failed")
pathlib.Path(sys.argv[-1]).write_text(" ".join(repos))
PY
commit "$tmp/erk"
git -C "$tmp/erk" config uploadpack.allowAnySHA1InWant true

sed "s/^erk_commit=.*/erk_commit=$(git -C "$tmp/erk" rev-parse HEAD)/; s/^max_gone=.*/max_gone=1/" \
  "$here/heldout.sh" >"$tmp/repo/scripts/ci/heldout.sh"
chmod +x "$tmp/repo/scripts/ci/heldout.sh"
cat >"$tmp/bin/cargo" <<'SH'
#!/usr/bin/env bash
while [[ $1 != --corpus ]]; do shift; done
mkdir "$4" && cp "$2" "$4/documents"
SH
printf '#!/bin/sh\n' >"$tmp/bin/rustup"
cat >"$tmp/tot" <<'SH'
#!/usr/bin/env bash
echo "$*"
echo "documents: $(cat "$3/documents")"
[[ ! -e $FAKES/missed ]] || { echo "target missed" >&2; exit 1; }
SH
chmod +x "$tmp/bin/cargo" "$tmp/bin/rustup" "$tmp/tot"
export PATH="$tmp/bin:$PATH" HELDOUT_ERK_URL="$tmp/erk" HELDOUT_GITHUB="$tmp/github"

run() {
  local got=0
  out=$("$tmp/repo/scripts/ci/heldout.sh" "$tmp/tot" 2>&1) || got=$?
  [[ $got -eq $1 ]] || no "$2: exit $got, not $1: $out"
  [[ -z $(ls -A "$tmp/tmp") ]] || no "$2: left files behind"
}

run 0 "both met"
grep -q '^eval models/secret.json .* --threshold -2.1972 --allow-real --min-recall 0.99 --max-fp-rate 0.70$' <<<"$out" || no "the targets: $out"
grep -q '^documents: o/one o/one o/two o/two o/three o/three$' <<<"$out" || no "the whole set: $out"

HELDOUT_WORK=../kept run 0 "a relative HELDOUT_WORK"
grep -q '^documents: o/one o/one o/two o/two o/three o/three$' <<<"$out" || no "the whole set, kept: $out"
[[ -e $tmp/kept/set/documents ]] || no "not kept in the directory named"

touch "$tmp/missed"; run 1 "a missed target"; rm "$tmp/missed"
touch "$tmp/overlap"; run 1 "a set that overlaps"; rm "$tmp/overlap"
! grep -q '^eval' <<<"$out" || no "measured on a set that overlaps: $out"
touch "$tmp/offline"; run 2 "GitHub fails, nothing is gone"; rm "$tmp/offline"

mv "$tmp/github/o/two" "$tmp/two"
run 0 "one repository gone"
grep -q '^heldout: left out 1 repositories that are gone: o/two$' <<<"$out" || no "not named: $out"
grep -q '^documents: o/one o/one o/three o/three$' <<<"$out" || no "its slices: $out"
rm -rf "$tmp/github/o/one"
run 2 "more gone than allowed"
HELDOUT_ERK_URL="$tmp/nowhere" run 2 "erk can't be fetched"
echo "heldout.sh: ok"
