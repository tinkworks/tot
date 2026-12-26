#!/usr/bin/env bash
# mek/pull-request.js can import nothing, so it holds copies of what this repository says elsewhere.
# Fails when a copy is out of date: `plan`'s config (ci-verdict.toml), the coverage floor (Makefile)
# and the names of the tests it leaves out (a renamed one would run on mek, and fail there).
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 -I - <<'PY'
import pathlib
import re
import sys
import tomllib

pipeline = pathlib.Path("mek/pull-request.js").read_text()
config = tomllib.loads(pathlib.Path("ci-verdict.toml").read_text())
wrong = []


def copied(key):
    """The strings of the pipeline's one `key: [...]` list."""
    lists = re.findall(rf"^ *{key}: \[\n(.*?)^ *\],$", pipeline, re.M | re.S)
    if len(lists) != 1:
        sys.exit(f"mek-pipeline.test: {len(lists)} `{key}` lists in mek/pull-request.js, want 1")
    return set(re.findall(r'"([^"]+)"', lists[0]))


for key, want in (("nothing", config["nothing"]), ("paths", config["check"]["rust"]["paths"])):
    have = copied(key)
    wrong += [f"`{key}` lacks {p}, which ci-verdict.toml has" for p in sorted(set(want) - have)]
    wrong += [f"`{key}` has {p}, which ci-verdict.toml lacks" for p in sorted(have - set(want))]

floor = re.search(r"^COVERAGE_FLOOR := (\d+)$", pathlib.Path("Makefile").read_text(), re.M)
floors = re.findall(r"\bfloor: (\d+)", pipeline)
if not floor or floors != [floor[1]]:
    wrong.append(f"`floor` is {floors}, the Makefile's COVERAGE_FLOOR {floor and floor[1]}")

rust = "\n".join(p.read_text() for top in ("apps", "crates") for p in sorted(pathlib.Path(top).rglob("*.rs")))
names = re.findall(r"\btest\(=([\w:]+)\)", pipeline)
if not names:
    wrong.append("no `test(=...)` found: does the pipeline still leave tests out?")
wrong += [f"no test {n} to leave out" for n in names if not re.search(rf"\bfn {n.split('::')[-1]}\(\)", rust)]

if wrong:
    sys.exit("mek/pull-request.js:\n  " + "\n  ".join(wrong))
PY
echo "mek-pipeline.test: ok"
