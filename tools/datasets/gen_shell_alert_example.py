#!/usr/bin/env python3
"""Generates datasets/shell-alert-example: made-up questions of a hook that checks an agent's shell
commands, and whether the owner said no (`real`) or yes (`false_alarm`).

Every record, time and answer is invented here; no real command or answer is in it. The answers follow
a rule that this file plants (`chance`), so that an eval has something to find: what a model scores here
says nothing about a real owner.

The same bytes on every run and platform: every choice comes from SHA-256 of a fixed seed.

    python3 -I tools/datasets/gen_shell_alert_example.py [OUT]
"""

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path

DOMAIN = "tot-dataset-v1"
SEED = "tot-shell-alert-example-v1"
COUNT = 600
OUT_DEFAULT = Path(__file__).resolve().parents[2] / "datasets" / "shell-alert-example"

# waaagh's schema (crates/waaagh-alerts/src/features.rs there), word for word: the tag is the same.
RULES = ["ls-backgrounded", "ls-cmd-expansion", "ls-delete-outside", "ls-gradle-stop", "ls-rm-lane-root", "ls-rm-var",
         "ls-silenced", "ls-write-outside", "other"]
TOOLS = ["cp", "find", "git", "gradle", "kill", "ln", "mv", "redirect", "rm", "rsync", "sed", "shell", "tee", "touch",
         "xargs", "other"]
PLACES = ["none", "temp", "worktree", "cache", "plain", "outside", "other_checkout", "own_repo", "claude", "hidden",
          "library", "system"]


def category(name, values, default):
    return {"name": name, "type": "category", "values": values, "encoding": "one_hot", "default": default}


SCHEMA = {
    "name": "shell_alert",
    "version": 1,
    "fields": [
        category("rule", RULES, "other"),
        category("tool", TOOLS, "other"),
        category("place", PLACES, "none"),
        *({"name": n, "type": "number", "default": 0.0}
          for n in ("findings", "commands", "log_bytes", "approved_before", "refused_before")),
        *({"name": n, "type": "bool", "default": False} for n in ("recursive", "glob", "unread", "exists", "in_worktree")),
    ],
}
HEADER = {
    "format": 1,
    "name": "shell-alert-example",
    "version": "1.0.0",
    "description": "Synthetic questions of a hook that checks an agent's shell commands: did the owner say no? An "
                   "example of the schema for docs, tests and evals; the answers follow a planted rule.",
    "labels": ["false_alarm", "real"],
    "provenance": {
        "source": "tools/datasets/gen_shell_alert_example.py (no real command or answer)",
        "synthetic": True,
        "license": "CC0-1.0",
        "labeled_by": "generator",
        "created": "2026-12-27",
    },
    "schema": SCHEMA,
}
# What each rule is usually about: the tools, and the places in the order they are most common.
KINDS = {
    "ls-write-outside": (["redirect", "cp", "tee", "sed"], ["plain", "plain", "claude", "hidden", "own_repo"]),
    "ls-delete-outside": (["rm", "rm", "mv", "find"], ["plain", "outside", "other_checkout", "hidden", "library"]),
    "ls-rm-var": (["rm", "find"], ["none"]),
    "ls-silenced": (["rm", "kill"], ["none", "worktree"]),
    "ls-rm-lane-root": (["rm"], ["worktree"]),
}


def number(*parts):
    return int.from_bytes(hashlib.sha256("/".join([SEED, *map(str, parts)]).encode()).digest()[:8], "big")


def pick(values, *parts):
    return values[number(*parts) % len(values)]


def chance(place, recursive, exists):
    """The planted rule, in 100: the owner says no to deletions of what is there, in places that matter."""
    return {"plain": 2, "none": 6, "claude": 10, "outside": 12, "worktree": 25, "own_repo": 30, "other_checkout": 35,
            "hidden": 45, "library": 60}[place] + (25 if recursive and exists else 0)


def build():
    examples, before = [], {}
    start = datetime.datetime(2026, 1, 5, 8, 0)
    for n in range(COUNT):
        time = start + datetime.timedelta(hours=3 * n, minutes=number(n, "minutes") % 170)
        rule = pick(["ls-write-outside"] * 4 + list(KINDS), n, "rule")
        tool, place = pick(KINDS[rule][0], n, "tool"), pick(KINDS[rule][1], n, "place")
        recursive = tool in ("rm", "find") and number(n, "recursive") % 100 < 60
        exists = place != "none" and number(n, "exists") % 100 < 60
        kind = f"{rule} {tool} {place}"
        yes, no = before.get(kind, (0, 0))
        real = number(n, "answer") % 100 < chance(place, recursive, exists)
        record = {
            "rule": rule, "tool": tool, "place": place, "findings": float(1 + number(n, "findings") % 3),
            "commands": round(math.log1p(1 + number(n, "commands") % 30), 3),
            "log_bytes": round(math.log1p(20 + number(n, "bytes") % 3000), 3),
            "approved_before": round(math.log1p(yes), 3), "refused_before": round(math.log1p(no), 3),
            "recursive": recursive, "exists": exists, "in_worktree": number(n, "worktree") % 10 < 9,
            "glob": number(n, "glob") % 10 == 0, "unread": rule == "ls-rm-var" and number(n, "unread") % 2 == 0,
        }
        before[kind] = (yes, no + 1) if real else (yes + 1, no)
        examples.append({
            "id": f"a{n:03}",
            "record": dict(sorted(record.items())),
            "label": "real" if real else "false_alarm",
            "meta": answer(n, kind, rule, real, time),
        })
    return examples


def answer(n, kind, rule, real, time):
    """What is known of the answer itself: the same keys as waaagh's export, for sorting, never for a model."""
    chars = 40 + number(n, "chars") % 90
    return {
        "answer_ms": str(500 + 20 * chars + number(n, "answer_ms") % 60000), "answer_ms_kind": "exact" if real else "at_most",
        "chance": "1", "chars": str(chars), "form": "sentence-1", "kind": kind,
        "read": "likely" if real else "unknown", "recent": str(number(n, "recent") % 4), "rule": rule, "source": "answered",
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Generate datasets/shell-alert-example.")
    parser.add_argument("out", nargs="?", type=Path, default=OUT_DEFAULT)
    out = parser.parse_args().out
    examples = build()
    body = "".join(map(compact, examples)).encode()
    dataset_id = "sha256:" + hashlib.sha256((DOMAIN + "\n" + compact(HEADER)).encode() + body).hexdigest()
    manifest = {**HEADER, "examples": {"file": "examples.jsonl", "count": len(examples), "id": dataset_id}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
    (out / "examples.jsonl").write_bytes(body)
    print(f"{out}: {len(examples)} examples, {sum(e['label'] == 'real' for e in examples)} real, {dataset_id}")


if __name__ == "__main__":
    main()
