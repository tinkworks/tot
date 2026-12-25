#!/usr/bin/env python3
"""Generates datasets/decisions-example: made-up questions a coding assistant asks its owner, each with
the options, what was recommended, and whether the owner took it (issue #144).

Every question, repository, time and answer is invented here. The answers follow a rule that this
file plants (`chance`), so that a model can beat "always take the recommended option" and an eval has
something to find: what a model scores here says nothing about a real owner.

The same bytes on every run and platform: every choice comes from SHA-256 of a fixed seed.

    python3 -I tools/datasets/gen_decisions_example.py [OUT]
"""

import argparse
import datetime
import hashlib
import json
from pathlib import Path

DOMAIN = "tot-dataset-v1"
SEED = "tot-decisions-example-v1"
COUNT = 400
OUT_DEFAULT = Path(__file__).resolve().parents[2] / "datasets" / "decisions-example"

# Each kind: the questions, the options (in the order they are offered), whether it is one of the
# kinds that stay with the owner, and the chance in 100 that the recommendation is taken.
KINDS = {
    "merge": (["Merge {thing} now?", "Close {thing} as done?"],
              ["Yes, now", "After another review", "Split it first", "Not at all"], False, 90),
    "design": (["How should {part} store its state?", "Where should {part} keep its data?"],
               ["In one file", "In a table", "In memory only", "In a crate of its own"], False, 70),
    "release": (["Release {part} today?", "Is {part} ready for a version?"],
                ["Release a patch", "Release a minor version", "Wait a week", "Skip this release"], True, 60),
    "order": (["What comes after {thing}?", "Do {thing} before {part}?"],
              ["That first", "The other one first", "Both at once", "Neither for now"], False, 75),
    "tests": (["How should {part} be tested?", "Which test does {thing} need?"],
              ["Unit tests", "A property test", "Against a real server", "By hand once"], False, 90),
    "scope": (["Is {part} part of {thing}?", "Fix {part} here as well?"],
              ["Only what was asked", "Both together", "A follow-up issue", "Drop it"], False, 40),
    "process": (["How many agents work on {part}?", "How many should review {thing}?"],
                ["One", "Two", "Three", "None yet"], False, 70),
    "privacy": (["May {part} log file names?", "Can {thing} be public?"],
                ["No", "Yes, with names left out", "Only locally", "Ask again later"], True, 80),
    "money": (["Raise the monthly limit of {part}?", "Pay for a faster runner for {thing}?"],
              ["Keep it as it is", "A little more", "Twice as much", "Turn it off"], True, 60),
    "naming": (["What should {part} be called?", "Which name fits {thing}?"],
               ["The plain name", "The short name", "The old name", "Another name"], False, 30),
    "other": (["Anything else for {thing}?", "Go on with {part}?"],
              ["Go on", "Stop here", "Show me first", "Later"], False, 70),
}
THINGS = ["the retry change", "the parser fix", "the docs cleanup", "the cache change", "the login page",
          "the import job", "the error messages", "the flaky test fix"]
PARTS = ["the queue", "the scheduler", "the report page", "the config loader", "the command line tool",
         "the search index", "the upload path", "the settings page"]
REPOSITORIES = ["garden", "harbor", "lantern"]
OUTCOMES = ["clean", "clean", "clean", "rough", "bad", None]

SCHEMA = {
    "name": "decision",
    "version": 1,
    "fields": [
        {"name": "kind", "type": "category", "values": list(KINDS), "encoding": "one_hot", "default": "other"},
        {"name": "options", "type": "number", "default": 2.0},
        {"name": "recommended", "type": "category", "values": ["none", "first", "later"], "encoding": "one_hot",
         "default": "none"},
        {"name": "position", "type": "number", "default": 0.0},
        {"name": "text_bytes", "type": "number", "default": 0.0},
        {"name": "hour", "type": "number", "default": 12.0},
        {"name": "owner_only", "type": "bool", "default": True},
        {"name": "taken_rate", "type": "number", "default": 0.5},
    ],
}
HEADER = {
    "format": 1,
    "name": "decisions-example",
    "version": "1.0.0",
    "description": "Synthetic questions from a coding assistant to its owner: did the owner take the recommended "
                   "option? An example of the schema for docs, tests and evals; the answers follow a planted rule.",
    "labels": ["other", "recommended"],
    "provenance": {
        "source": "tools/datasets/gen_decisions_example.py (no real question, repository or answer)",
        "synthetic": True,
        "license": "CC0-1.0",
        "labeled_by": "generator",
        "created": "2026-12-25",
    },
    "schema": SCHEMA,
}


def number(*parts):
    return int.from_bytes(hashlib.sha256("/".join([SEED, *map(str, parts)]).encode()).digest()[:8], "big")


def pick(values, *parts):
    return values[number(*parts) % len(values)]


def chance(kind, options, position):
    """The planted rule, in 100: some kinds are taken as recommended more than others, and a long list
    of options or a question late in a call lowers it."""
    return KINDS[kind][3] - (15 if options == 4 else 0) - (10 if position >= 2 else 0)


def build():
    examples = []
    asked = taken = 0
    start = datetime.datetime(2026, 1, 5, 8, 0)
    for n in range(COUNT):
        # In the order they were asked, a few hours apart.
        time = start + datetime.timedelta(hours=5 * n, minutes=number(n, "minutes") % 240)
        kind = pick(list(KINDS), n, "kind")
        questions, choices, owner_only, _ = KINDS[kind]
        options = choices[:2 + number(n, "options") % 3]
        at = pick([0, 0, 0, 0, 0, 0, 1, 1, None], n, "recommended")
        position = pick([0, 0, 0, 1, 1, 2, 3], n, "position")
        question = pick(questions, n, "question").format(thing=pick(THINGS, n, "thing"), part=pick(PARTS, n, "part"))
        lines = [question] + [f"- {o}" + (" (recommended)" if i == at else "") for i, o in enumerate(options)]
        text = "\n".join(lines)
        took = at is not None and number(n, "answer") % 100 < chance(kind, len(options), position)
        record = {
            "hour": float(time.hour),
            "kind": kind,
            "options": float(len(options)),
            "owner_only": owner_only,
            "position": float(position),
            "recommended": "none" if at is None else "first" if at == 0 else "later",
            "text_bytes": float(len(text.encode())),
        }
        meta = {
            "kind": kind,
            "owner_only": "yes" if owner_only else "no",
            "repository": pick(REPOSITORIES, n, "repository"),
            "time": time.strftime("%Y-%m-%dT%H:%MZ"),
        }
        # Only what was known when the question was asked: the first question has no rate.
        if asked:
            record["taken_rate"] = round(taken / asked, 3)
        outcome = pick(OUTCOMES, n, "outcome")
        if outcome:
            meta["outcome"] = outcome
        examples.append({
            "id": f"d{n:03}",
            "input": text,
            "record": dict(sorted(record.items())),
            "label": "recommended" if took else "other",
            "meta": dict(sorted(meta.items())),
        })
        if at is not None:
            asked, taken = asked + 1, taken + took
    return examples


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Generate datasets/decisions-example (issue #144).")
    parser.add_argument("out", nargs="?", type=Path, default=OUT_DEFAULT)
    out = parser.parse_args().out
    examples = build()
    body = "".join(map(compact, examples)).encode()
    dataset_id = "sha256:" + hashlib.sha256((DOMAIN + "\n" + compact(HEADER)).encode() + body).hexdigest()
    manifest = {**HEADER, "examples": {"file": "examples.jsonl", "count": len(examples), "id": dataset_id}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_bytes((json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
    (out / "examples.jsonl").write_bytes(body)
    print(f"{out}: {len(examples)} examples, {dataset_id}")


if __name__ == "__main__":
    main()
